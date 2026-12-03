#!/usr/bin/env python3
"""Qualify HY4 TP4 native W4A8 on one assigned gfx936/80CU device.

Run inside the target image with HIP_VISIBLE_DEVICES set before Python starts.
This loads only the candidate MoE module, leaving installed packages unchanged.
Synthetic operator checks do not establish full-model accuracy.
"""

import argparse
import importlib.util
import json
import math
from pathlib import Path
import traceback
from types import SimpleNamespace

import torch


def error(actual, expected):
    a, b = actual.float(), expected.float()
    return {
        'finite': bool(torch.isfinite(a).all() & torch.isfinite(b).all()),
        'nrmse': float((a - b).norm() / b.norm().clamp_min(1e-10)),
        'max_abs': float((a - b).abs().max()),
        'cosine': float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)),
    }


def checked(actual, expected):
    result = error(actual, expected)
    if (
        not result['finite']
        or not all(math.isfinite(result[key]) for key in ('nrmse', 'max_abs', 'cosine'))
        or result['nrmse'] > 0.03
    ):
        raise AssertionError(result)
    return result


def latency(fn):
    for _ in range(5):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(20):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 20


def torch_reference(x, weights, ids, ct1, ct2, s1, s2, limit=10.0):
    # Quantization follows the installed activation ABI; packing, GEMMs,
    # clipping, route weighting and reduction are independently expressed.
    from aiter.fused_moe_c import moe_kernel_prepare_input

    def quant(value):
        q, scale = moe_kernel_prepare_input(
            A=value.contiguous(), B=ct1, A_scale=None, B_scale=s1,
            use_fp8_w8a8=False, use_int8_w8a8=True,
            use_int8_w8a16=False, use_int4_w4a16=False,
            per_channel_quant=True, block_shape=None,
        )
        return q.float() * scale.float()

    def decode(value):
        b = value.view(torch.uint8)
        return (torch.stack((b & 15, b >> 4), -1).flatten(-2).float() - 8)

    qx = quant(x)
    slots = torch.zeros(x.shape[0], ids.shape[1], x.shape[1], device=x.device)
    clipped = total = 0
    for expert in ids.unique().tolist():
        tokens, routes = torch.where(ids == expert)
        stage1 = (qx[tokens] @ (decode(ct1[expert]) * s1[expert].float()).T).bfloat16().float()
        gate, up = stage1.chunk(2, -1)
        clipped += int(((gate > limit) | (up.abs() > limit)).sum())
        total += gate.numel()
        activated = (torch.nn.functional.silu(gate.clamp_max(limit)) * up.clamp(-limit, limit)).bfloat16()
        stage2 = quant(activated) @ (decode(ct2[expert]) * s2[expert].float()).T
        slots[tokens, routes] = (stage2 * weights[tokens, routes, None]).bfloat16().float()
    return slots.sum(1).bfloat16(), clipped / total


def run(args, report):
    assert torch.cuda.device_count() == 1, 'Assign one device with HIP_VISIBLE_DEVICES'
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    assert props.gcnArchName.split(':')[0] == 'gfx936'
    assert props.multi_processor_count == 80
    assert torch.cuda.mem_get_info()[0] > 8 * 1024**3
    report['device'] = str(props)
    report['torch'] = torch.__version__
    report['shape'] = dict(E=512, N=384, K=1536, topk=16, clamp=10)

    name = 'hcu_vllm_das.models.hy_v4_flash._native_w4a8_qualification'
    spec = importlib.util.spec_from_file_location(name, args.module)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from aiter import QuantType
    from aiter.fused_moe import fused_moe
    from aiter.fused_moe_layout import fused_moe_prepare_weights

    torch.manual_seed(20261202)
    layer = torch.nn.Module()
    for name, shape in [('w13_weight_packed', (512, 768, 768)),
                        ('w2_weight_packed', (512, 1536, 192))]:
        value = torch.randint(0, 256, shape, dtype=torch.uint8, device='cuda').view(torch.int32)
        layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    for name, shape in [('w13_weight_scale', (512, 768, 1)),
                        ('w2_weight_scale', (512, 1536, 1))]:
        value = (torch.rand(shape, device='cuda') * 0.05 + 0.03).bfloat16()
        layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    layer.w13_weight_shape = torch.tensor([[1536, 1536]] * 512, device='cuda')
    layer.w2_weight_shape = torch.tensor([[1536, 1536]] * 512, device='cuda')
    layer.swiglu_limit = 10.0
    layer.apply_router_weight_on_input = False
    ct1, ct2 = layer.w13_weight_packed.detach(), layer.w2_weight_packed.detach()
    s1, s2 = layer.w13_weight_scale.detach(), layer.w2_weight_scale.detach()
    raw1, raw2, prepared = fused_moe_prepare_weights(
        module.ct_to_aiter_packed(module.packed_byte_view(ct1)),
        module.ct_to_aiter_packed(module.packed_byte_view(ct2)),
        quant_type=QuantType.per_Token, w1_scale=s1, w2_scale=s2,
        dtype=torch.bfloat16, topk=16, activation='silu',
        quant_dtype_a=torch.int8, backend='auto', max_num_tokens=max(args.tokens),
    )
    assert prepared.layout == 'raw'
    method = module.HYV4FlashAiterW4A8Method.__new__(module.HYV4FlashAiterW4A8Method)
    method.moe = SimpleNamespace(tp_size=4, moe_backend='aiter',
                                max_num_tokens=max(args.tokens), experts_per_token=16)
    method.hidden, method.intermediate = 1536, 384
    method._weights_processed = False
    method._graph_admitted = True
    method.process_weights_after_loading(layer)
    report['cases'] = []
    for m in args.tokens:
        x = (torch.randn(m, 1536, device='cuda') * 2).bfloat16()
        weights = torch.softmax(torch.randn(m, 16, device='cuda'), -1)
        ids = torch.rand(m, 512, device='cuda').argsort(1)[:, :16].int().contiguous()
        def native():
            return method.apply(layer, x, weights, ids, None, None)
        def baseline():
            return fused_moe(x, raw1, raw2, weights, ids,
                             quant_type=QuantType.per_Token, quant_dtype_a=torch.int8,
                             gemm1_limit=10.0, prepared=prepared)
        expected, actual = baseline(), native()
        torch.cuda.synchronize()
        row = dict(M=m, versus_triton=error(actual, expected))
        report['cases'].append(row)
        print(json.dumps(row), flush=True)
        checked(actual, expected)
        if m == args.tokens[0]:
            reference, clamp_fraction = torch_reference(x, weights, ids, ct1, ct2, s1, s2)
            row['versus_torch'] = checked(actual, reference)
            row['triton_versus_torch'] = checked(expected, reference)
            row['clamp_fraction'] = clamp_fraction
            assert clamp_fraction > 0.05, 'Test must exercise clamp10'
        native()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = native()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, actual, rtol=0, atol=0)
        x.copy_((torch.randn_like(x.float()) * 2).bfloat16())
        ids.copy_(torch.rand(m, 512, device='cuda').argsort(1)[:, :16].int())
        expected = native()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)
        row['graph_changed_input_exact'] = True
        row['native_eager_us'] = latency(native)
        row['triton_eager_us'] = latency(baseline)
        row['native_graph_us'] = latency(graph.replay)
        if m == 16:
            with torch.profiler.profile(activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]) as profile:
                native()
                torch.cuda.synchronize()
            names = sorted({event.name for event in profile.events()
                            if 'moe' in event.name.lower() or 'marlin' in event.name.lower()})
            row['native_profile_events'] = names
            assert any('moe_c_fused_experts' in name for name in names), names
            assert any('w4a8' in name.lower() for name in names), names
            args.output.parent.mkdir(parents=True, exist_ok=True)
            profile.export_chrome_trace(str(args.output.with_suffix('.trace.json')))
        print(json.dumps(row), flush=True)
        del graph, captured
    report['status'] = 'operator_passed_model_unverified'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module', type=Path, default=Path(__file__).resolve().parents[3] /
                        'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/aiter_w4a8_moe.py')
    parser.add_argument('--tokens', nargs='+', type=int, default=[1, 16, 64, 1024, 8192])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = dict(status='running', module=str(args.module))
    try:
        with torch.inference_mode():
            run(args, report)
    except Exception:
        report['status'] = 'failed'
        report['error'] = traceback.format_exc()
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
