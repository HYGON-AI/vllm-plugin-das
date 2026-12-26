"""8-rank eager/Graph checks against a separate PyTorch mathematical reference.

Use torchrun --standalone --nproc-per-node=8 deepgemm_megamoe_replay.py
on one node. Running this file with Python starts the same torchrun launcher.
This tests the compiled EP8/H4096/I1536 decode instance without calling
DeepEP dispatch/combine or the previous custom G2 library.
"""
import json
import os
from pathlib import Path
import statistics
from datetime import timedelta

import torch
import torch.distributed as dist

ROOT = Path(os.environ.get('DG_MEGA_TEST_OUTPUT_DIR', 'deepgemm-megamoe-results')).resolve()
H, I, E, K, CAP = 4096, 1536, 352, 8, 64


def gather_cpu(value, group=None):
    result = [None] * dist.get_world_size(group)
    dist.all_gather_object(result, value, group=group)
    return result


def quantize(x, *, floor=1e-4):
    scale = x.float().abs().amax(-1, keepdim=True).clamp_min(floor) / 448.
    return (x.float() / scale).to(torch.float8_e4m3fn), scale.squeeze(-1)


if torch.version.hip:
    import triton
    import triton.language as tl

    @triton.jit
    def _rcp_f32(src, dst, n):
        i = tl.program_id(0) * 128 + tl.arange(0, 128)
        x = tl.load(src + i, mask=i < n, other=1.)
        y = tl.inline_asm_elementwise("v_rcp_f32 $0, $1", constraints="=v,v",
                                      args=[x], dtype=tl.float32, is_pure=True, pack=1)
        tl.store(dst + i, y, mask=i < n)


def reference_input(x):
    """Model the FP8 dispatch conversion independently of the tested buffer."""
    x = x.float()
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    # DTK's __frcp_rn uses the hardware reciprocal. Rounding an FP64
    # reciprocal to FP32 can change which way an FP8 tie rounds.
    if x.is_cuda and torch.version.hip and amax.numel():
        inv = torch.empty_like(amax)
        _rcp_f32[(triton.cdiv(amax.numel(), 128),)](amax, inv, amax.numel(), num_warps=1)
    else:
        inv = amax.double().reciprocal().float()
    inv_scale = 448. * inv
    encoded = (x * inv_scale).clamp(-448., 448.).to(torch.float8_e4m3fn)
    return encoded.float() * (amax * (1. / 448.))


def activation_references(gate, up):
    """Return native Step5 and legacy pre-SiLU-clamp BF16 activations."""
    gate, up = gate.float(), up.float().clamp(-7., 7.)
    native = torch.nn.functional.silu(gate).clamp(max=7.) * up
    backend = torch.nn.functional.silu(gate.clamp(max=7.)) * up
    return native.bfloat16(), backend.bfloat16()


def clamp_boundary(device):
    gate = torch.zeros((1, I), device=device)
    up = torch.zeros_like(gate)
    gate[0, :2] = gate.new_tensor([8., 4.])
    up[0, :2] = up.new_tensor([.640625, 3.03125])
    result = {}
    for name, act in zip(("swiglustep", "swiglu_nv"), activation_references(gate, up)):
        q, scale = quantize(act, floor=1e-10)
        result[name] = dict(bf16=act[0, 0].item(), fp8=q.float()[0, 0].item(),
                            scale=scale.item())
    return result


def error_report(actual, expected, *, enforce=True):
    if actual.shape != expected.shape:
        raise AssertionError((actual.shape, expected.shape))
    if actual.numel() == 0:
        return dict(finite=True, max_abs=0., relative_rms=0., tolerance_failures=0)
    actual, expected = actual.float(), expected.float()
    error = (actual - expected).abs()
    # A high-amplitude token must not hide a missing low-amplitude row.
    amax = expected.abs().amax(dim=-1, keepdim=True)
    # Require native SWIGLUSTEP. Keep pre-SiLU clamping as a diagnostic.
    tolerance = .00355 + .03 * amax + .02 * expected.abs()
    result = dict(finite=bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()),
                  max_abs=error.max().item(),
                  relative_rms=(error.square().mean().sqrt() / expected.square().mean().sqrt().clamp_min(1e-12)).item(),
                  tolerance_failures=int((error > tolerance).sum()))
    if not result['finite'] or (enforce and result['tolerance_failures']):
        raise AssertionError(result)
    return result


def compare_references(output, expected):
    native, backend = expected
    return dict(swiglustep=error_report(output, native),
                swiglu_nv=error_report(output, backend, enforce=False))


def replay_variants(inputs):
    x, ids, weights = inputs
    # Keep A immutable even though capture buffers are overwritten on each replay.
    a = tuple(t.clone() for t in inputs)
    # Shift by one rank to preserve skew for the concentrated route.
    # Rolling uniform TP scores alone is a no-op. Move a quarter of each
    # row's total to its first slot so stale score reads are observable.
    shifted = weights.roll(1, dims=1) * .75
    shifted[:, 0] += weights.sum(dim=1) * .25
    b = (-x, (ids + E // 8) % E, shifted)
    return a, b


def check_replays(graph, output, inputs, variants, references, repeats=10):
    """Exercise the captured addresses with alternating data outside timing."""
    checks = []
    for step in range(repeats):
        index = step % 2
        for dest, src in zip(inputs, variants[index]):
            dest.copy_(src)
        output.fill_(float("nan"))
        graph.replay()
        # The comparison reads back scalars on the current stream. Empty ranks
        # still replay the collective and synchronize before the next input.
        if output.is_cuda:
            torch.cuda.synchronize(output.device)
        checks.append(dict(case="AB"[index], **compare_references(output, references[index])))
    for dest, src in zip(inputs, variants[0]):
        dest.copy_(src)
    return checks


def worker_rank():
    try:
        rank, local, world, local_world = (
            int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
        )
    except (KeyError, ValueError) as exc:
        raise RuntimeError("Use torchrun --standalone --nproc-per-node=8") from exc
    if world != 8 or local_world != 8 or rank != local or not 0 <= rank < 8:
        raise RuntimeError("MegaMoE replay requires eight ranks on one node")
    return rank


def main():
    rank = worker_rank()
    from deepgemm import mega

    torch.cuda.set_device(rank)
    torch.set_grad_enabled(False)
    dist.init_process_group('gloo', timeout=timedelta(minutes=15))
    torch.manual_seed(7723 + rank)
    device = torch.device('cuda', rank)
    w1, s1 = quantize(torch.randn(44, 2 * I, H, device=device, dtype=torch.bfloat16) * .03)
    w2, s2 = quantize(torch.randn(44, H, I, device=device, dtype=torch.bfloat16) * .03)
    set_capacity = getattr(mega, "set_megamoe_w8a8_decode_opt_max_tokens", None)
    if callable(set_capacity):
        set_capacity(CAP)
    packed = mega.transform_weights_for_mega_moe((w1, s1), (w2, s2))
    buffer = mega.get_symm_buffer_for_mega_moe(dist.group.WORLD, E, CAP, K, H, I,
        use_fp8_dispatch=True, activation='swiglu', peer_memory_mode='ipc')
    if not getattr(buffer, "decode", False) or not all(p[0].ndim == 7 for p in packed):
        raise AssertionError("Expected the packed FP8 MegaMoE decode path")
    if os.getenv("MEGAMOE_W8A8_DECODE_INTERLEAVE") == "1":
        if not all(p[0].shape[3:] == (4, 2, 16, 16) for p in packed):
            raise AssertionError("Expected full-byte interleaved FP8 decode weights")
    ROOT.mkdir(parents=True, exist_ok=True)
    records, retained = [], []
    boundary = clamp_boundary(device)

    def reference(x, ids, weights):
        decoded = reference_input(x)
        objects = gather_cpu((decoded.cpu(), ids.cpu(), weights.cpu()))
        sizes = [len(v[0]) for v in objects]
        inputs = torch.cat([v[0] for v in objects]).to(device)
        routes = torch.cat([v[1] for v in objects]).to(device)
        scores = torch.cat([v[2] for v in objects]).to(device)
        totals = torch.zeros((2, *inputs.shape), device=device, dtype=torch.float32)
        for expert in range(44):
            tokens, slots = torch.where(routes == rank * 44 + expert)
            if tokens.numel() == 0:
                continue
            gate_up = (inputs[tokens] @ (w1[expert].float() * s1[expert, :, None]).t()).bfloat16()
            gate, up = gate_up.float().chunk(2, -1)
            down = (w2[expert].float() * s2[expert, :, None]).t()
            for total, act in zip(totals, activation_references(gate, up)):
                # Match the decode activation quantizer's minimum row amax.
                act_q, act_sf = quantize(act, floor=1e-10)
                result = ((act_q.float() * act_sf[:, None]) @ down).bfloat16()
                total.index_add_(0, tokens, result.float() * scores[tokens, slots, None])
        cpu_totals = totals.cpu()
        dist.all_reduce(cpu_totals)
        start = sum(sizes[:rank])
        return cpu_totals[:, start:start + sizes[rank]].to(device).bfloat16()

    for count, route in [(0, 'spread'), (4, 'spread'), (16, 'spread'),
                         (32, 'spread'), (64, 'spread'), (16, 'concentrated'),
                         (64, 'concentrated'), (16, 'empty-rank'), (4, 'clamp')]:
        actual_count = 0 if route == 'empty-rank' and rank == 0 else count
        x = torch.randn(actual_count, H, device=device, dtype=torch.bfloat16) * (3.6 if route == 'clamp' else .6)
        starts = torch.arange(actual_count, device=device)[:, None] * K + rank * 17
        ids = ((starts + torch.arange(K, device=device)) % E).long()
        if route == 'concentrated':
            ids[:] = torch.arange(K, device=device)
        weights = torch.rand(actual_count, K, device=device)
        weights = weights / weights.sum(-1, keepdim=True)
        inputs = (x, ids, weights)
        variants = replay_variants(inputs)
        references = [reference(*variant) for variant in variants]
        output = torch.full_like(x, float("nan"))
        def run():
            mega.mega_moe_preprocess(x, ids, weights, buffer, actual_count)
            mega.fp8_mega_moe(output, *packed, buffer, activation_clamp=7., fast_math=True, clamp_after_silu=True)
        run()
        torch.cuda.synchronize()
        eager = compare_references(output, references[0])
        for _ in range(3):
            run()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        retained.append(graph)
        checks = check_replays(graph, output, inputs, variants, references)
        samples = []
        for _ in range(30):
            dist.barrier()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            b.synchronize()
            samples.append(a.elapsed_time(b) * 1000.)
        ranks = gather_cpu(samples)
        worst_rank_median = statistics.median(max(row) for row in zip(*ranks))
        records.append(dict(tokens=actual_count, route=route, eager=eager, graph=checks,
                            slowest_rank_median_us=worst_rank_median))
        (ROOT / f'rank-{rank}.json').write_text(json.dumps(dict(rank=rank, records=records), indent=2))

    # Exercise the actual framework adapter and graph-capturable TP4 gather.
    import vllm_hcu.hcu_ops
    from types import SimpleNamespace
    from vllm_hcu.distributed.device_communicators.ipc_all_gather import IpcAllGather
    from vllm_hcu.model_executor.layers.fused_moe.deepgemm_megamoe import DeepGemmMegaMoEMethod
    groups = [dist.new_group(list(range(first, first + 4)), backend='gloo') for first in (0, 4)]
    tp_group = groups[rank // 4]
    gather = IpcAllGather(tp_group, device, CAP * H * 2)
    method = DeepGemmMegaMoEMethod.__new__(DeepGemmMegaMoEMethod)
    method.moe = SimpleNamespace(
        experts_per_token=K, hidden_dim=H, activation='swiglustep', swiglu_limit=None,
    )
    method._buffer, method._gather = buffer, gather
    layer = SimpleNamespace(
        w13_weight=packed[0][0], w13_weight_scale=packed[0][1],
        w2_weight=packed[1][0], w2_weight_scale=packed[1][1], swiglu_limit=None,
    )
    method._capacity, method._tp_size, method._tp_rank = CAP, 4, rank % 4
    for rows in (0, 5, 64):
        generator = torch.Generator(device=device).manual_seed(9000 + rank // 4)
        x = torch.randn(rows, H, generator=generator, device=device, dtype=torch.bfloat16) * (3.6 if rows == 64 else .6)
        ids = ((torch.arange(rows, device=device)[:, None] * K + torch.arange(K, device=device) +
                (rank // 4) * 19) % E).long()
        weights = torch.full((rows, K), 1. / K, device=device)
        chunk = (rows + 3) // 4
        start, stop = min((rank % 4) * chunk, rows), min((rank % 4 + 1) * chunk, rows)
        inputs = (x, ids, weights)
        variants = replay_variants(inputs)
        references = []
        for variant in variants:
            local = reference(*(t[start:stop] for t in variant))
            references.append(torch.cat(gather_cpu(local.cpu(), tp_group), dim=1).to(device))
        def run_adapter():
            return method.apply(layer, x, weights, ids)
        output = run_adapter()
        torch.cuda.synchronize()
        eager = compare_references(output, references[0])
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_output = run_adapter()
        retained.append(graph)
        checks = check_replays(graph, graph_output, inputs, variants, references)
        records.append(dict(tp4_rows=rows, eager=eager, graph=checks, graph_replays=len(checks)))

    # Probe the actual fused kernel at the clipping boundary. One unit input
    # and four channel scales produce the specified gate/up values. A one-hot
    # down projection exposes the first dequantized FP8 channel after combine.
    # Populate FP8 storage through bytes, including on builds without FP8 fill_.
    unit = torch.ones(1, device=device).to(w1.dtype).view(torch.uint8)
    raw1, raw2 = w1.view(torch.uint8), w2.view(torch.uint8)
    raw1.zero_()
    raw2.zero_()
    raw1[0, :2, 0].copy_(unit)
    raw1[0, I:I + 2, 0].copy_(unit)
    raw2[0, :1, 0].copy_(unit)
    s1.fill_(1.)
    s2.fill_(1.)
    s1[0, :2] = s1.new_tensor([8., 2.])
    s1[0, I:I + 2] = s1.new_tensor([.640625, 6.78125])
    # The second output channel changes sign with the clamp order.
    down = s2.new_tensor([1., -.375, 1.75])
    down_q, down_sf = quantize(down[None, :])
    raw2[0, 1, :3].copy_(down_q[0].view(torch.uint8))
    s2[0, 1] = down_sf[0]
    probe_weights = mega.transform_weights_for_mega_moe((w1, s1), (w2, s2))
    x = torch.zeros((1, H), dtype=torch.bfloat16, device=device)
    x[0, 0] = 1.
    ids = (torch.arange(K, device=device) + rank * 44).reshape(1, K)
    weights = torch.zeros((1, K), device=device)
    weights[0, 0] = 1.
    expected = reference(x, ids, weights)
    # A bad scale or route must not make the reference and probe both zero.
    probe_reference = torch.zeros_like(expected)
    probe_reference[:, 0, 0] = expected.new_tensor([4.6875, 4.25])
    probe_reference[:, 0, 1] = expected.new_tensor([.212890625, -.212890625])
    torch.testing.assert_close(expected, probe_reference, atol=0, rtol=0)
    output = torch.full_like(x, float("nan"))
    mega.mega_moe_preprocess(x, ids, weights, buffer, 1)
    mega.fp8_mega_moe(output, *probe_weights, buffer, activation_clamp=7., fast_math=True, clamp_after_silu=True)
    torch.testing.assert_close(output[:, :2], expected[0, :, :2], atol=0, rtol=0)
    boundary["output"] = dict(actual=output[0, 0].item(), signed_channel=output[0, 1].item(),
                              native=expected[0, 0, 0].item(),
                              backend=expected[1, 0, 0].item(),
                              errors=compare_references(output, expected))
    report = dict(rank=rank, passed=True, pass_reference="swiglustep",
                  clamp_boundary=boundary, records=records)
    torch.cuda.synchronize()
    dist.barrier()
    gather.close()
    buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()
    (ROOT / f'rank-{rank}.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    if 'RANK' in os.environ:
        main()
    else:
        from torch.distributed.run import main as torchrun
        # Single-node rendezvous must also work without a resolvable hostname.
        torchrun(["--standalone", "--local-addr=127.0.0.1", "--nproc-per-node=8",
                  str(Path(__file__).resolve())])
