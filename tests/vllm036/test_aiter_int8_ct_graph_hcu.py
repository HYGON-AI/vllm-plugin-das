"""Real public CT loader, postprocessing and complete forward/Graph contract.

A fresh process activates the real Adapter owner and registered INT8 expert.
These are single-GPU TP1 or TP8 rank-local tests; model/router/padded-serving/reload
acceptance and performance require their own gates.
"""
import json
import os
import signal
import subprocess
import sys

import pytest

pytestmark = pytest.mark.hcu
TAG = 'HCU_CT_INT8_FORWARD='


@pytest.mark.parametrize('dtype', ['bfloat16', 'float16'])
@pytest.mark.parametrize('tokens', [1, 16, 128])
def test_public_ct_raw_loading_full_forward_and_changed_graph(dtype, tokens):
    _run_component(dtype, tokens, False)


def test_public_ct_small_config_miss_full_forward_and_changed_graph():
    _run_component('bfloat16', 3, True, force_miss=True)


def test_public_ct_small_automatic_plan_full_forward_and_changed_graph():
    _run_component('bfloat16', 3, True)


@pytest.mark.parametrize('id_dtype', ['int32', 'int64'])
def test_public_ct_w8a8_tp8_rank1_moe_c_and_changed_graph(id_dtype):
    _run_component('bfloat16', 16, False, tp_w8a8=8, id_dtype=id_dtype)


def test_public_ct_w8a8_tp1_local_plan_and_changed_graph():
    _run_component('bfloat16', 16, False, tp_w8a8=1, id_dtype='int64')


def test_public_ct_w8a8_tp1_unsampled_prefill_and_changed_graph():
    _run_component('bfloat16', 17, False, tp_w8a8=1, id_dtype='int64', force_miss=True)


def _run_component(dtype, tokens, small, *, tp_w8a8=None, id_dtype='int32', force_miss=False):
    if os.environ.get('HCU_VLLM036_AITER_INT8_LIVE') != '1':
        pytest.skip('set HCU_VLLM036_AITER_INT8_LIVE=1 for public CT forward')
    env = dict(os.environ)
    env.pop('HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES', None)
    env.pop('HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS', None)
    command = [sys.executable, '-P', '-B', __file__, '--component',
        '--dtype', dtype, '--tokens', str(tokens)] + (['--small'] if small else [])
    if tp_w8a8:
        command.extend(['--tp-w8a8', str(tp_w8a8), '--id-dtype', id_dtype])
    if force_miss:
        command.append('--force-miss')
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        stdout, _ = process.communicate(timeout=600)
    finally:
        if process.returncode is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
    assert process.returncode == 0, stdout
    rows = [json.loads(line[len(TAG):]) for line in stdout.splitlines() if line.startswith(TAG)]
    assert len(rows) == 1 and rows[0]['graph_replays'] == 6, stdout
    assert rows[0]['raw_generations'] == 2
    if small and not force_miss:
        assert rows[0]['route'] in ('aiter-triton', 'official-triton')
    else:
        assert rows[0]['route'] == ('moe_c' if tp_w8a8 else 'official-triton' if small else 'asm')
    if tp_w8a8:
        assert rows[0]['id_dtype'] == id_dtype


def _metrics(actual, reference, *, relative_peak=False):
    import torch
    assert actual.shape == reference.shape and actual.dtype == reference.dtype
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
    a, b = actual.float(), reference.float()
    assert torch.count_nonzero(b), 'nondegenerate reference must not be all zero'
    delta = a - b
    rms = b.square().mean().sqrt().item()
    nmae = (delta.abs().mean() / b.abs().mean()).item()
    nrmse = (delta.square().mean().sqrt() / rms).item()
    error = delta.abs().max().item()
    assert rms >= 1e-3, rms
    result = dict(reference_rms=rms, nmae=nmae, nrmse=nrmse, max_abs_error=error)
    assert nmae <= .03 and nrmse <= .03, result
    if relative_peak:
        # Independent BF16 W8A8 implementations round differently. Apply the same
        # relative budget to the infinity norm, without dividing by tiny logits.
        import math
        assert reference.dtype == torch.bfloat16
        peak = b.abs().max().item()
        peak_ulp = math.ldexp(torch.finfo(reference.dtype).eps, math.floor(math.log2(peak)))
        result.update(reference_peak=peak, relative_peak_error=error / peak,
                      peak_ulp=peak_ulp, error_in_peak_ulps=error / peak_ulp)
        assert error <= .03 * peak, result
    else:
        assert error <= .001, result
    return result


def _cpu_w8a8(inputs, raw):
    """Independent CT arithmetic using only selected raw experts on CPU."""
    import torch
    x, weights, ids = (t.cpu() for t in inputs)
    w13, w2, s13, s2 = raw

    def project(a, w, scale):
        # Core int8_utils: symmetric per-token, libdevice.round (ties away).
        peak = a.abs().amax(-1, keepdim=True).clamp_min(1e-10)
        v = a * (127 / peak)
        q = v.sign() * (v.abs() + .5).floor()
        # Integer dots are exact in FP32 for this fixture (6144*127*16 < 2**24).
        return (q @ w.float().T) * (peak / 127) * scale.T

    routed = torch.empty((*ids.shape, x.shape[1]), dtype=x.dtype)
    for expert in ids.unique().tolist():
        rows, slots = torch.where(ids == expert)
        gate, up = project(x[rows].float(), w13[expert], s13[expert]).to(x.dtype).float().chunk(2, -1)
        hidden = (torch.nn.functional.silu(gate) * up).to(x.dtype)
        down = project(hidden.float(), w2[expert], s2[expert])
        routed[rows, slots] = (down * weights[rows, slots, None]).to(x.dtype)
    return routed.float().sum(1).to(x.dtype)


def _layer(config, dtype, backend, experts, hidden, width, topk, *, tp_w8a8=None):
    import copy
    import torch
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType, MoEActivation
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
    parallel = FusedMoEParallelConfig.make_no_parallel()
    if tp_w8a8 == 8:
        parallel.tp_size, parallel.tp_rank = 8, 1
    moe = FusedMoEConfig(num_experts=experts, num_local_experts=experts,
        num_logical_experts=experts, experts_per_token=topk, hidden_dim=hidden,
        intermediate_size=width * parallel.tp_size, activation=MoEActivation.SILU, device='cuda',
        routing_method=RoutingMethodType.Default, moe_parallel_config=parallel,
        in_dtype=dtype, moe_backend=backend)
    maps = ExpertMapManager(hidden, topk, experts, 0, None, parallel, 'linear', False)
    quant = CompressedTensorsConfig.from_config(copy.deepcopy(config))
    with torch.device('cuda'):
        layer = RoutedExperts('model.layers.0.mlp.experts', dtype, moe, quant, maps)
    assert type(layer.quant_method).__name__ == 'CompressedTensorsW8A8Int8MoEMethod'
    return layer


def _load(layer, raw, *, packed=False):
    import torch
    w13, w2, s1, s2 = raw
    width = w13.shape[1] // 2
    def weights():
        for expert in range(w13.shape[0]):
            yield f'{expert}.gate_proj.weight', w13[expert, :width]
            yield f'{expert}.up_proj.weight', w13[expert, width:]
            yield f'{expert}.down_proj.weight', w2[expert]
            yield f'{expert}.gate_proj.weight_scale', s1[expert, :width]
            yield f'{expert}.up_proj.weight_scale', s1[expert, width:]
            yield f'{expert}.down_proj.weight_scale', s2[expert]
    def checkpoint():
        for name, value in weights():
            if layer.moe_config.tp_size == 8 and not name.endswith('down_proj.weight_scale'):
                # Supply the full CT shape, but only rank 1 has the reference values.
                axis = 1 if name.endswith('down_proj.weight') else 0
                shape = list(value.shape)
                shape[axis] *= 8
                full = value.new_zeros(shape)
                full.chunk(8, dim=axis)[1].copy_(value)
                value = full
            yield name, value
    assert len(list(layer.load_weights(checkpoint()))) == 6 * w13.shape[0]
    if packed:
        for name, source in zip(['w13_weight', 'w2_weight'], raw):
            assert torch.equal(getattr(layer, name).cpu(), source)
    layer.quant_method.process_weights_after_loading(layer)
    for name, source in zip(['w13_weight', 'w2_weight', 'w13_weight_scale', 'w2_weight_scale'], raw):
        expected_equal = not packed or name.endswith('_scale')
        assert torch.equal(getattr(layer, name).cpu(), source) == expected_equal


def _component(dtype_name, tokens, small, *, tp_w8a8=None, id_dtype='int32', force_miss=False):
    import ctypes
    import hashlib
    import importlib.metadata
    from pathlib import Path
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    architecture = props.gcnArchName.split(':')[0]
    assert architecture in {'gfx936', 'gfx938'}
    budget = int(os.environ.get('HCU_INT8_TEST_ALLOCATOR_MIB', '6144'))
    torch.cuda.set_per_process_memory_fraction(budget * 1024**2 / props.total_memory)
    hip = ctypes.CDLL('/opt/dtk/hip/lib/libamdhip64.so')
    pci = ctypes.create_string_buffer(64)
    assert hip.hipDeviceGetPCIBusId(pci, 64, 0) == 0
    if os.environ.get('HCU_AITER_EXPECTED_PCI'):
        assert pci.value.decode() == os.environ['HCU_AITER_EXPECTED_PCI']
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin, extension_reports
    hcu_runtime_plugin()
    from hcu_adapter.extensions import ExtensionStatus
    reports = extension_reports()
    assert any('hcu-aiter-int8-moe' in report.capabilities and report.status is ExtensionStatus.ACTIVE
        for report in reports)
    from hcu_vllm_das import int8_activation
    from hcu_vllm_das.moe import int8_asm
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.kernel import KernelConfig
    from vllm.v1.worker.workspace import init_workspace_manager
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl
    from vllm.platforms import current_platform
    import vllm
    import aiter.moe as vendor
    from aiter.jit.utils.chip_info import get_gfx
    init_workspace_manager(torch.device('cuda:0'))
    config = VllmConfig(kernel_config=KernelConfig(moe_backend='aiter'))
    dtype = getattr(torch, dtype_name)
    experts, hidden, width, topk = (8, 256, 128, 2) if small else (256, 2048, 512, 8)
    if tp_w8a8 == 8:
        experts, hidden, width, topk = 256, 6144, 256, 8
    elif tp_w8a8 == 1:
        experts, hidden, width, topk = 128, 2048, 768, 8
    scheme = dict(quant_method='compressed-tensors', format='int-quantized', ignore=[],
        config_groups={'group_0':dict(targets=['Linear'],
            weights=dict(num_bits=8, type='int', strategy='channel', symmetric=True),
            input_activations=dict(num_bits=8, type='int', strategy='token', symmetric=True, dynamic=True))})
    states, plans = [], []
    vendor_outputs = []
    counts = dict(asm=0, official_triton=0)
    if tp_w8a8:
        counts.update(shuffle=0, moe_c=0)
    def observe(frame, event, result):
        if small and event == 'return' and frame.f_code is vendor.aiter_moe.__code__:
            plan = frame.f_locals['moe_config']
            assert plan.solution_type == vendor.MoeSolutionType.TRITON
            vendor_outputs.append(result.clone())
        if tp_w8a8 and event == 'call':
            if frame.f_code is vendor.aiter_moe_shfl_weight.__code__:
                counts['shuffle'] += 1
            if frame.f_code is vendor.aiter_moe.__code__:
                plan = frame.f_locals['moe_config']
                assert plan.solution_type == vendor.MoeSolutionType.MOE_C
                assert plan.quant_type == vendor.MoeQuantType.W8A8
                assert frame.f_locals['use_weight_shuffle']
                native_ids = frame.f_locals['topk_ids']
                assert native_ids.dtype == torch.int32 and native_ids.is_contiguous()
                counts['moe_c'] += 1
        if event == 'call' and frame.f_code is int8_asm.execute.__code__: counts['asm'] += 1
        if event == 'call' and frame.f_code is fused_experts_impl.__code__: counts['official_triton'] += 1
        if (event == 'return' and frame.f_code is vendor.get_aiter_moe_config.__code__
                and isinstance(result, tuple) and len(result) == 2):
            found, selected = result
            plans.append(dict(found=found, solution=str(getattr(selected,'solution_type',None)), config=getattr(selected,'config',None)))
    with set_current_vllm_config(config), torch.inference_mode():
        layer = _layer(scheme, dtype, 'aiter', experts, hidden, width, topk, tp_w8a8=tp_w8a8)
        twin = _layer(scheme, dtype, 'triton', experts, hidden, width, topk)
        assert layer.quant_method.int8_backend.value == 'aiter'
        x = torch.empty((tokens, hidden), device='cuda', dtype=dtype)
        weights = torch.empty((tokens, topk), device='cuda', dtype=torch.float32)
        ids = torch.empty((tokens, topk), device='cuda', dtype=getattr(torch, id_dtype))
        def change(generation, state):
            rng = torch.Generator().manual_seed(8303 + generation * 10 + state)
            x.copy_(torch.randn((tokens, hidden), generator=rng, dtype=dtype) * (.5 if small else .1))
            weights.copy_(torch.softmax(torch.randn((tokens, topk), generator=rng), -1))
            ids.copy_((torch.arange(tokens)[:, None] + torch.arange(topk)[None, :] + state) % experts)
            if state == 2: weights[0].zero_()
        def forward(): return layer.forward_modular(x, weights, ids)
        graph = None
        pointers = None
        for generation in (0, 1):
            rng = torch.Generator().manual_seed(20261029 + generation)
            raw = (torch.randint(-16, 17, (experts, 2 * width, hidden), dtype=torch.int8, generator=rng),
                torch.randint(-16, 17, (experts, hidden, width), dtype=torch.int8, generator=rng),
                torch.rand((experts, 2 * width, 1), generator=rng) * .006 + .0015,
                torch.rand((experts, hidden, 1), generator=rng) * .006 + .0015)
            if tp_w8a8:
                sys.setprofile(observe)
                try: _load(layer, raw, packed=True)
                finally: sys.setprofile(None)
                assert counts['shuffle'] == generation + 1, counts
            else:
                _load(layer, raw)
            _load(twin, raw)
            if not (tp_w8a8 or small):
                del raw
            current = {name:p.data_ptr() for name,p in layer.named_parameters()}
            if pointers is None: pointers = current
            else: assert current == pointers
            assert type(layer.quant_method.moe_kernel.fused_experts).__name__ == 'HcuAiterInt8Experts'
            change(generation, 0)
            if graph is None:
                inputs = tuple(t.clone() for t in (x, weights, ids))
                sys.setprofile(observe)
                try: initial = forward().clone()
                finally: sys.setprofile(None)
                if small:
                    # Identify the call actually executed. A missing tuned CSV
                    # can still produce a valid AITER Triton plan.
                    assert len(vendor_outputs) + counts['official_triton'] == 1
                    layout = layer.quant_method.moe_kernel.fused_experts._tp_layout
                    found, plan = layout.raw(tokens)
                    assert bool(vendor_outputs) == found
                    if vendor_outputs:
                        assert plan.solution_type == vendor.MoeSolutionType.TRITON
                        torch.testing.assert_close(initial, vendor_outputs[0], atol=0, rtol=0)
                compare_cpu = tp_w8a8 or bool(vendor_outputs)
                _metrics(initial, twin.forward_modular(*inputs), relative_peak=compare_cpu)
                del initial
                for _ in range(2): forward()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                if tp_w8a8: sys.setprofile(observe)
                try:
                    with torch.cuda.graph(graph): output = forward()
                finally:
                    if tp_w8a8: sys.setprofile(None)
            for state in (0, 1, 2):
                change(generation, state)
                inputs = tuple(t.clone() for t in (x, weights, ids))
                if compare_cpu:
                    oracle = _cpu_w8a8(inputs, raw)
                eager = forward().clone()
                reference = twin.forward_modular(*inputs).clone()
                if compare_cpu:
                    change(generation, state)
                graph.replay(); torch.cuda.synchronize()
                saved = output.clone()
                if state == 2 and tokens == 1:
                    assert not torch.count_nonzero(reference)
                    assert not torch.count_nonzero(eager)
                    assert not torch.count_nonzero(saved)
                    states.append(dict(generation=generation,state=state,
                        deliberate_zero_route=True))
                elif compare_cpu:
                    torch.testing.assert_close(saved, eager, atol=0, rtol=0)
                    states.append(dict(generation=generation,state=state,
                        official_triton=_metrics(saved, reference, relative_peak=True),
                        eager_exact=True, cpu=_metrics(saved.cpu(), oracle, relative_peak=True),
                        triton_cpu=_metrics(reference.cpu(), oracle, relative_peak=True)))
                else:
                    states.append(dict(generation=generation,state=state,
                        official_triton=_metrics(saved,reference),eager=_metrics(saved,eager)))
                if state == 2: assert not torch.count_nonzero(saved[0])
                del eager, reference, saved
            if tp_w8a8 or small:
                del raw
    route = 'moe_c' if tp_w8a8 else 'official-triton' if small else 'asm'
    if vendor_outputs:
        route = 'aiter-triton'
    assert counts['asm'] == int(route == 'asm') and counts['official_triton'] == int(route == 'official-triton'), counts
    if tp_w8a8:
        # The profiler counts one eager call and one capture. A simulated
        # unsampled miss executes the local 16- and 1-row plans in each.
        assert counts['moe_c'] == (4 if force_miss else 2) and counts['shuffle'] == 2, counts
        assert any(plan['found'] and plan['solution'] == 'moe_c' for plan in plans), plans
    report = dict(architecture=architecture,provider_architecture=get_gfx(),pci=pci.value.decode(),
        core=importlib.metadata.version('vllm'),core_origin=vllm.__file__,
        platform=type(current_platform).__module__+'.'+type(current_platform).__name__,
        actual_extension_reports=[dict(status=report.status.value,capabilities=sorted(report.capabilities)) for report in reports],
        plugin_origin=int8_activation.__file__,plugin_sha256=hashlib.sha256(Path(int8_activation.__file__).read_bytes()).hexdigest(),
        dtype=dtype_name,shape=[tokens,experts,hidden,width,topk],raw_generations=2,
        graph_replays=6,route=route,observed_initial_eager_calls=counts,plans=plans,states=states,
        factor=int8_activation.compile_factor(),padding_policy=os.environ.get('VLLM_MOE_SKIP_PADDING'),
        scope='Actual public host activation, CT raw loader/postprocess, complete official kernel forward and6changed Graph replays including2raw loader generations. No physicalTP/router/padded-serving/public engine reload/model/performance/clean claim.')
    if tp_w8a8:
        report.update(id_dtype=id_dtype,
                      scope=f'TP{tp_w8a8} local W8A8, two loads, six changed graph replays. No all-reduce.')
    print(TAG + json.dumps(report,default=str),flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--component', action='store_true', required=True)
    parser.add_argument('--dtype', choices=['bfloat16','float16'], required=True)
    parser.add_argument('--tokens', type=int, required=True)
    parser.add_argument('--small', action='store_true')
    parser.add_argument('--force-miss', action='store_true')
    parser.add_argument('--tp-w8a8', type=int, nargs='?', const=8, choices=(1, 8))
    parser.add_argument('--id-dtype', choices=['int32', 'int64'], default='int32')
    args = parser.parse_args()
    if args.force_miss:
        from unittest.mock import patch
        from hcu_vllm_das.moe import int8_moec

        assert args.small or (args.tp_w8a8 == 1 and args.tokens == 17)
        # With packed weights only the unsampled size misses. The split
        # plans, CT weight loader, eager calls and graph use the real vendor.
        lookup = int8_moec._automatic
        missing = []

        def query(pid, device, provider, tokens, *rest):
            if args.small or tokens == args.tokens:
                missing.append(tokens)
                return False, None
            return lookup(pid, device, provider, tokens, *rest)

        with patch.object(int8_moec, '_automatic', query):
            _component(args.dtype, args.tokens, args.small, tp_w8a8=args.tp_w8a8,
                       id_dtype=args.id_dtype, force_miss=True)
        assert args.tokens in missing
    else:
        _component(args.dtype,args.tokens,args.small,tp_w8a8=args.tp_w8a8,id_dtype=args.id_dtype)
