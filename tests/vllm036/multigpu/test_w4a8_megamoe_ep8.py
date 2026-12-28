# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed W4A8 MegaMoE path on eight dedicated peer-connected HCUs.

Use the w4a8-megamoe-ep8 tier. CPU control barriers precede peer launches.
This checks cross-rank eager execution and workspace reuse with synthetic CT
weights. Check model loading and captured generation separately.
"""
from datetime import timedelta
import json
import os
import socket

import pytest
import torch
import torch.distributed as dist

H, I, K, LOCAL = 5120, 2304, 6, 48
CLAMP = 10.0
ZERO_CT_WORD = -2004318072  # 0x88888888, offset-binary INT4 +0
TIMEOUT = timedelta(seconds=240)


def publish(**fields):
    if dist.get_rank() == 0:
        print(json.dumps(fields, allow_nan=False), flush=True)


def gather(value):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)  # CPU control plane
    return values


def agree(label, value):
    values = gather(value)
    if any(item != values[0] for item in values):
        raise RuntimeError(f"{label} mismatch across ranks: {values}")
    return value


def preflight(rank, size, tokens):
    if not torch.version.hip or torch.cuda.device_count() != size:
        raise RuntimeError("requires the selected HCU devices on one host")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    props = torch.cuda.get_device_properties(device)
    arch = props.gcnArchName.split(":")[0]
    if arch not in {"gfx936", "gfx938"}:
        raise RuntimeError(f"unexpected HCU architecture {arch}")
    if any(not torch.cuda.can_device_access_peer(rank, peer)
           for peer in range(size) if peer != rank):
        raise RuntimeError(f"rank {rank} lacks full local P2P reachability")

    # Load installed owners before binding production code. No monkeypatching.
    from vllm.plugins import load_general_plugins
    load_general_plugins()
    from hcu_vllm_das.moe import dsv41_w4a8_megamoe as w4
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
    )

    parallel = FusedMoEParallelConfig(
        tp_size=1, pcp_size=size, dp_size=1, ep_size=size, sp_size=1,
        tp_rank=0, pcp_rank=rank, dp_rank=0, ep_rank=rank, use_ep=True,
        all2all_backend="deepep_high_throughput", enable_eplb=False,
    )
    moe = FusedMoEConfig(
        num_experts=size * LOCAL, num_logical_experts=size * LOCAL,
        num_local_experts=LOCAL, hidden_dim=H, intermediate_size=I,
        experts_per_token=K, activation=MoEActivation.SILU, device=device,
        in_dtype=torch.bfloat16, routing_method=RoutingMethodType.DeepseekV4,
        moe_parallel_config=parallel, moe_backend="deep_gemm_mega_moe",
        swiglu_limit=CLAMP, max_num_tokens=tokens,
    )
    paired = w4._use_hang_fix(moe)
    if not paired:
        raise RuntimeError("production policy did not select paired preprocessing. "
                           "Refusing to run the legacy unguarded IPC path.")
    mega = w4.native_w4a8_provider(hang_fix=paired)
    mls = mega.w4a8_mls_enabled_for_config(
        num_experts=moe.num_experts, num_max_tokens_per_rank=tokens,
        num_topk=K, hidden=H, intermediate_hidden=I, num_ranks=size,
    )
    flags = {key: val for key, val in os.environ.items()
             if key.startswith(("W4A8_", "DG_W4A8_", "DG_MEGA_"))}
    if flags.get("W4A8_L1_LAYOUT", "tile256") not in ("tile256", ""):
        raise ValueError("the Plugin packs tile256 gate/up")
    if any(os.environ.get(key, "ipc").lower() not in ("", "ipc")
           for key in ("DG_MEGA_PEER_MEMORY", "MEGAMOE_HCU_PEER_MEMORY")):
        raise ValueError("only single-host HIP IPC is admitted")
    # Only report control names. Compare values across ranks without persisting them.
    agree("IPC setup", (socket.gethostname(), arch, tokens, mls, flags,
                        os.getenv("HIP_VISIBLE_DEVICES"), os.getenv("CUDA_VISIBLE_DEVICES")))
    publish(phase="preflight", host=socket.gethostname(), arch=arch, ranks=size,
            local_experts=LOCAL, experts=moe.num_experts, tokens_per_rank=tokens,
            hidden=H, intermediate=I, topk=K, mls=mls, flags=sorted(flags),
            plugin=w4.__file__, provider=mega.__file__)
    return device, moe, w4, mega, mls


def packed_weights(w4, mega, rank, size, device):
    # Each [gate | up] row reads x[0]. All I outputs within one expert are
    # identical, so the input and post-SiLU per-token INT8 roundtrips are exact
    # up to scale arithmetic. CT words are consumed in place by pack_ct_hipc.
    p1 = torch.empty(LOCAL, 2 * I, H // 2, dtype=torch.int8, device=device)
    p2 = torch.empty(LOCAL, H, I // 2, dtype=torch.int8, device=device)
    s1 = torch.ones(LOCAL, 2 * I, dtype=torch.float32, device=device)
    s2 = torch.ones(LOCAL, H, dtype=torch.float32, device=device)
    s1[:, I:] = 0.5
    s2.mul_((2 + rank % 3) / 4)
    channels = torch.arange(H, device=device)
    for local in range(LOCAL):
        first = torch.full((1, 2 * I, H // 8), ZERO_CT_WORD,
                           dtype=torch.int32, device=device)
        first[0, :I, 0] += 1 + rank % 3
        first[0, I:, 0] += 1 + local % 3
        p1[local:local + 1].copy_(w4.pack_ct_hipc(mega.tile256_gate_up(first)))

        # Separate expert lanes expose swaps even if two experts have equal
        # values. The final channel forces a sum across all six routes.
        gid = rank * LOCAL + local
        second = torch.full((1, H, I // 8), ZERO_CT_WORD,
                            dtype=torch.int32, device=device)
        rows = channels[gid:H - 1:LOCAL * size]
        cols = ((rows // (LOCAL * size)) % (I // 256)) * (256 // 8)
        second[0, rows, cols] += (1 + local % 5) * (-1 if rank % 2 else 1)
        second[0, -1, 0] += 1 + rank % 2
        p2[local:local + 1].copy_(w4.pack_ct_hipc(second))
    gate_up, down = w4._native_w4a8_scales(mega, s1, s2)
    quant = w4.FusedMoEQuantConfig.make(
        torch.int8, weight_dtype="int4", per_act_token_quant=True,
        per_out_ch_quant=True, w1_scale=s1.unsqueeze(-1), w2_scale=s2.unsqueeze(-1),
        gemm1_clamp_limit=CLAMP,
    )
    return quant, (p1, gate_up), (p2, down)


def fixture(rank, size, tokens, step, device):
    # Independent CPU oracle. For every slot and local expert, varying source
    # rank covers each owner. A token always needs multiple remote experts.
    row = torch.arange(tokens)[:, None]
    slot = torch.arange(K)[None, :]
    owner = (row + rank + slot + step) % size
    local = (row + 7 * slot + 11 * step) % LOCAL
    ids = owner * LOCAL + local
    mix = torch.tensor([1., 2., 3., 4., 5., 1.], dtype=torch.float32)
    weights = mix[(row + slot + step) % K] / 16
    value = (1 + (row + 3 * rank + 5 * step) % 8).float()
    x = torch.zeros((tokens, H), dtype=torch.bfloat16)
    x[:, :1] = value
    gate = (value * (1 + owner % 3)).clamp(max=CLAMP)
    up = (0.5 * value * (1 + local % 3)).clamp(-CLAMP, CLAMP)
    term = torch.nn.functional.silu(gate) * up * weights * ((2 + owner % 3) / 4)
    lane = term * (1 + local % 5) * (1 - 2 * (owner % 2))
    expected = torch.zeros(tokens, LOCAL * size, dtype=torch.float32)
    expected.scatter_(1, ids, lane)
    expected = expected[:, torch.arange(H) % (LOCAL * size)]
    expected[:, -1] = (term * (1 + owner % 2)).sum(dim=1)
    if (ids.sort(dim=1).values.diff(dim=1) == 0).any() or not (owner != rank).any(dim=1).all():
        raise ValueError("invalid synthetic routing")
    return (x.to(device), ids.to(device), weights.to(device)), expected


def compare(output, expected):
    actual = output.float().cpu()
    # Require exact zeros in unrouted channels. A relative bound absorbs
    # BF16 arithmetic in projection and the final six-way accumulation.
    err = (actual - expected).abs()
    bad = ~torch.isfinite(actual) | (err > 0.025 * expected.abs() + 1e-4)
    bad |= (expected == 0) & (actual != 0)
    info = dict(rank=dist.get_rank(), wrong=int(bad.sum()),
                max_abs=float(torch.nan_to_num(err).max()))
    if info["wrong"]:
        row, col = bad.nonzero()[0].tolist()
        info.update(row=row, col=col, expected=float(expected[row, col]),
                    actual=str(float(actual[row, col])))
    return info


def run(rank, size, tokens):
    device, moe, w4, mega, mls = preflight(rank, size, tokens)
    quant, l1, l2 = packed_weights(w4, mega, rank, size, device)
    # Three calls force an actual two-slot reuse. Prepare all inputs and CPU
    # references before opening peer handles. No independent rank early exit.
    cases = [fixture(rank, size, tokens, step, device) for step in range(3)]
    outputs = [torch.full_like(inputs[0], float("nan")) for inputs, _ in cases]
    torch.cuda.synchronize()
    dist.monitored_barrier(timeout=TIMEOUT)
    group = dist.new_group(backend="nccl", timeout=TIMEOUT)
    publish(phase="open_ipc")
    buf = mega.get_symm_buffer_for_mega_moe(
        group, moe.num_experts, tokens, K, H, I, quant_mode="w4a8",
        peer_memory_mode="ipc",
    )
    failed = False
    try:
        selection = agree("buffer", (buf.handle.peer_memory_mode,
                                     buf.num_max_tokens_per_rank,
                                     getattr(buf, "_w4a8_mls", None) is not None,
                                     getattr(buf, "_w4a8_hang_fix", None) is not None))
        if selection != ("ipc", tokens, mls, not mls):
            raise RuntimeError(f"unexpected symmetric workspace: {selection}")
        experts = w4.W4A8MegaExperts(moe, quant, buf, l1, l2, mega, hang_fix=True)
        publish(phase="ready", scheduler="mls" if mls else "hang_fix",
                path=type(experts).__name__)
        for step, (inputs, reference) in enumerate(cases):
            dist.monitored_barrier(timeout=TIMEOUT)
            publish(phase="launch", step=step)
            experts.run(outputs[step], *inputs)
            torch.cuda.synchronize()
            # No rank can enter the next launch while a peer is checking.
            results = gather(compare(outputs[step], reference))
            publish(phase="compare", step=step, results=results)
            if any(record["wrong"] for record in results):
                failed = True
                break
    finally:
        # Both the MLS and the hang-fix destructor involve the peer group.
        torch.cuda.synchronize()
        dist.monitored_barrier(timeout=TIMEOUT)
        buf.destroy()
        dist.destroy_process_group(group)
    if failed:
        raise RuntimeError("MegaMoE output disagrees with the CPU reference")
    dist.monitored_barrier(timeout=TIMEOUT)
    publish(status="PASS", ranks=size, launches_per_rank=len(cases),
            checked_values=size * tokens * H * len(cases),
            remote_and_local_routes=size * tokens * K * len(cases))


@pytest.mark.hcu
@pytest.mark.multi_hcu
@pytest.mark.hcu_count(8)
def test_w4a8_megamoe_ep8():
    rank, size, local, count = (int(os.getenv(key, "-1")) for key in
                                ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"))
    if size != 8 or count != size or local != rank or not 0 <= rank < size:
        pytest.skip("use the dedicated eight-rank w4a8-megamoe-ep8 tier")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=TIMEOUT)
    try:
        run(rank, size, tokens=64)
    finally:
        dist.destroy_process_group()
