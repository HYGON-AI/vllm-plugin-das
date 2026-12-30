"""CPU admission contracts for the public INT8 owner; no hardware acceptance."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adapter_extension/src"))

from hcu_adapter.extensions import ExtensionContext
from hcu_vllm_das import int8_activation
from hcu_vllm_das.moe.int8_experts import config_rejection
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
)


def config(**changes):
    values = dict(
        num_experts=8, experts_per_token=2, hidden_dim=256,
        intermediate_size=128, num_local_experts=8, num_logical_experts=8,
        activation=MoEActivation.SILU, device="cuda", in_dtype=torch.bfloat16,
        routing_method=RoutingMethodType.Default, moe_backend="aiter",
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
    )
    result = FusedMoEConfig(**(values | changes))
    # Core resolves this derived field in __post_init__; emulate the actual
    # resolved config contract, rather than a discarded constructor argument.
    if "aiter_fmoe_shared_expert_enabled" in changes:
        result.aiter_fmoe_shared_expert_enabled = changes["aiter_fmoe_shared_expert_enabled"]
    return result


def test_int8_uses_hcu_admission_without_private_requirements(monkeypatch):
    from hcu_adapter.bridges import vllm as host
    calls = []
    def detect():
        calls.append('detect')
        return host.HcuDetection(False, None, 'CPU contract')
    monkeypatch.setattr(host, 'detect_hcu', detect)
    spec = int8_activation.extension_spec()
    assert spec.capabilities == frozenset({"hcu-aiter-int8-moe"})
    assert spec.check_health is int8_activation.check_health
    with pytest.raises(RuntimeError, match="real gfx936 or gfx938"):
        spec.activate(ExtensionContext(adapter_version="0.5.22", vllm_version="0.33.0"))
    assert calls == ['detect']
    with pytest.raises(RuntimeError, match="not active"):
        spec.check_health()


def test_extension_discovery_does_not_import_framework_or_vendor():
    # Portable tier supplies Adapter. Source-only packaging deliberately does
    # not import an extension that depends on that separately installed host.
    source = Path(__file__).resolve().parents[2] / "adapter_extension/src"
    code = f"""
import sys
sys.path[:] = {[str(source), *sys.path]!r}
blocked = ('torch', 'vllm', 'lightop', 'aiter', 'vllm_hcu')
assert not any(n.split('.')[0] in blocked for n in sys.modules)
from hcu_vllm_das.int8_activation import extension_spec
assert extension_spec().capabilities == frozenset({{'hcu-aiter-int8-moe'}})
assert not any(n.split('.')[0] in blocked for n in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", code],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("changes", [
    dict(has_bias=True), dict(is_lora_enabled=True),
    dict(apply_router_weight_on_input=True), dict(in_dtype=torch.float32),
    dict(activation=MoEActivation.GELU), dict(swiglu_alpha=1.2),
    dict(swiglu_limit=1.0), dict(hidden_dim_unpadded=255),
    dict(intermediate_size_per_partition_unpadded=127),
    dict(tp_shard_with_padding=True), dict(aiter_fmoe_shared_expert_enabled=True),
])
def test_unsupported_config_rejects_before_provider(changes):
    assert config_rejection(config()) is None
    assert config_rejection(config(**changes)) is not None


def test_production_dispatch_requests_asm_and_uses_whole_call_fallback(monkeypatch):
    from types import SimpleNamespace
    from hcu_vllm_das.moe import fused_moe_aiter as provider
    seen = {}
    result = torch.ones((2, 8), dtype=torch.bfloat16)

    def get_config(*args, **kwargs):
        seen.update(kwargs)
        return False, SimpleNamespace(solution_type=None, config=None)

    monkeypatch.setattr(provider, '_load_aiter_api', lambda: SimpleNamespace(
        quant_type_w8a8='int8_w8a8', get_config=get_config,
        aiter_moe=lambda **kwargs: pytest.fail('no native launch on config miss'),
    ))

    def fallback(**kwargs):
        # The complete raw-input call reaches Core, which owns scratch and quant.
        assert kwargs['hidden_states'].dtype is torch.bfloat16
        assert kwargs['use_int8_w8a8'] and kwargs['per_channel_quant']
        assert 'workspace13' not in kwargs and 'workspace2' not in kwargs
        return result

    monkeypatch.setattr(provider, '_load_triton_fallback', lambda: fallback)
    quant = SimpleNamespace(use_int8_w8a8=True)
    actual = provider.apply_aiter_int8_moe(
        hidden_states=torch.zeros((2, 8), dtype=torch.bfloat16),
        w1=torch.zeros((4, 12, 8), dtype=torch.int8),
        w2=torch.zeros((4, 8, 6), dtype=torch.int8),
        topk_weights=torch.ones((2, 2), dtype=torch.float32),
        topk_ids=torch.zeros((2, 2), dtype=torch.int32),
        moe_config=SimpleNamespace(num_experts=4), quant_config=quant,
        activation='silu', expert_map=None, output_dtype=torch.bfloat16,
        asm_only=True,
    )
    assert seen['spec_sol_type'] == 'asm'
    assert actual is result


def test_frozen_identity_hashes_content_and_refuses_drift(tmp_path):
    from hcu_vllm_das.moe.int8_identity import FrozenFiles
    a = tmp_path / 'source_a'
    b = tmp_path / 'source_b'
    a.write_bytes(b'first implementation')
    b.write_bytes(a.read_bytes())
    first = FrozenFiles.capture({'provider': a})
    equivalent = FrozenFiles.capture({'provider': b})
    assert first.digest == equivalent.digest
    first.validate()
    a.write_bytes(b'other implementation')
    with pytest.raises(RuntimeError, match='changed'):
        first.validate()
    second = FrozenFiles.capture({'provider': a})
    assert first.digest != second.digest


@pytest.mark.parametrize('directory_alias', [True, False])
def test_frozen_identity_reopens_the_path_used_by_the_loader(tmp_path, directory_alias):
    from hcu_vllm_das.moe.int8_identity import FrozenFiles
    original, replacement = tmp_path / 'original', tmp_path / 'replacement'
    for directory, data in ((original, b'first object'), (replacement, b'other object')):
        directory.mkdir()
        (directory / 'kernel.co').write_bytes(data)
    alias = tmp_path / 'alias'
    if directory_alias:
        alias.symlink_to(original, target_is_directory=True)
        filename, new_target = alias / 'kernel.co', replacement
    else:
        alias.symlink_to(original / 'kernel.co')
        filename, new_target = alias, replacement / 'kernel.co'
    identity = FrozenFiles.capture({'asm/kernel.co': filename})
    identity.validate()
    alias.unlink()
    alias.symlink_to(new_target, target_is_directory=directory_alias)
    with pytest.raises(RuntimeError, match='path changed'):
        identity.validate_paths()
    with pytest.raises(RuntimeError, match='changed'):
        identity.validate()


def test_late_activation_refuses_vendor_config_cache_before_device_work(monkeypatch):
    from types import ModuleType
    from vllm.model_executor.layers.fused_moe.oracle.int8_backend_registry import get_int8_moe_backend
    module = 'aiter.fused_moe_asm_wna16'
    monkeypatch.setitem(sys.modules, module, ModuleType(module))
    before = get_int8_moe_backend('aiter')
    context = ExtensionContext(adapter_version='0.5.22', vllm_version='0.33.0',
                               requested_capabilities={'hcu-aiter-int8-moe'})
    with pytest.raises(RuntimeError, match='before vendor MoE'):
        int8_activation.activate(context)
    assert get_int8_moe_backend('aiter') is before
    assert int8_activation._published is None and not int8_activation._failure


def ep_config(**changes):
    parallel = FusedMoEParallelConfig(
        tp_size=1, pcp_size=1, dp_size=1, ep_size=2,
        tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=0, sp_size=1,
        use_ep=True, all2all_backend='allgather_reducescatter', enable_eplb=False,
    )
    return config(num_experts=256, experts_per_token=8, hidden_dim=2048,
                  intermediate_size=512, num_local_experts=128,
                  num_logical_experts=256, moe_parallel_config=parallel, **changes)


@pytest.fixture(params=['gfx936', 'gfx938'])
def qualified_ep2_device(monkeypatch, request):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _:
        SimpleNamespace(gcnArchName=request.param))
    return request.param


def test_static_ep2_config_is_admitted_for_qualified_bf16_geometry(qualified_ep2_device):
    from hcu_vllm_das.moe.int8_experts import HcuAiterInt8Experts
    actual = ep_config()
    assert config_rejection(actual) is None
    assert HcuAiterInt8Experts._supports_parallel_config(actual.moe_parallel_config)


@pytest.mark.parametrize('arch,size,experts,hidden,width,topk', [
    ('gfx936', 4, 256, 3072, 1024, 8),
    ('gfx936', 4, 128, 4096, 1536, 8),
    ('gfx936', 8, 512, 4096, 1024, 10),
    ('gfx936', 8, 160, 6144, 2560, 8),
    ('gfx938', 2, 256, 3072, 1024, 8),
    ('gfx938', 8, 512, 4096, 1024, 10),
])
def test_qwen_int8_ep_profiles(monkeypatch, arch, size, experts, hidden, width, topk):
    from hcu_vllm_das.moe import int8_experts

    parallel = replace(ep_config().moe_parallel_config, ep_size=size, ep_rank=size - 1)
    actual = config(num_experts=experts, num_logical_experts=experts,
                    num_local_experts=experts // size, experts_per_token=topk,
                    hidden_dim=hidden, intermediate_size=width, moe_parallel_config=parallel)
    monkeypatch.setattr(int8_experts, '_device_architecture', lambda: arch)
    assert config_rejection(actual) is None
    assert int8_experts.HcuAiterInt8Experts._supports_parallel_config(parallel)
    for changes in (dict(in_dtype=torch.float16), dict(num_local_experts=1),
                    dict(moe_backend='auto'), dict(experts_per_token=10 if topk == 8 else 8),
                    dict(intermediate_size=width + 128)):
        assert config_rejection(replace(actual, **changes)) is not None
    for changes in (dict(ep_rank=-1), dict(ep_rank=size), dict(tp_size=2),
                    dict(enable_eplb=True), dict(all2all_backend='passthrough')):
        other = replace(parallel, **changes)
        assert config_rejection(replace(actual, moe_parallel_config=other)) is not None
    if experts != 512:  # Only the 397B EP8 profile is shared across both architectures.
        other_arch = 'gfx936' if arch == 'gfx938' else 'gfx938'
        monkeypatch.setattr(int8_experts, '_device_architecture', lambda: other_arch)
        assert config_rejection(actual) is not None
    monkeypatch.setattr(int8_experts, '_device_architecture', lambda: 'gfx942')
    assert config_rejection(actual) is not None


@pytest.mark.parametrize('size,experts,hidden,width,topk,solution', [
    (1, 256, 2048, 512, 8, 'asm'),
    (2, 256, 3072, 1024, 8, None),
    (8, 512, 4096, 1024, 10, None),
])
def test_qwen35_int8_ipc_experts(monkeypatch, size, experts, hidden, width, topk, solution):
    from hcu_vllm_das.moe import int8_experts
    from hcu_vllm_das.quantization import qwen3_channel_int8 as provider
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_w8a8_int8,
    )
    from vllm.model_executor.model_loader.weight_cache.protocol import check_ipc_quant_support

    quant = dict(type='int', num_bits=8, symmetric=True)
    cfg = provider.Qwen3ChannelInt8Config.from_config({
        'quant_method': 'compressed-tensors',
        'format': 'int-quantized',
        'ignore': [],
        'config_groups': {'group_0': {
            'targets': ['Linear'],
            'weights': dict(quant, dynamic=False, strategy='channel'),
            'input_activations': dict(quant, dynamic=True, strategy='token'),
        }},
    })
    parallel = (replace(ep_config().moe_parallel_config, ep_size=size, ep_rank=size - 1)
                if size > 1 else FusedMoEParallelConfig.make_no_parallel())
    layer = object.__new__(provider.RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = config(
        num_experts=experts, num_logical_experts=experts, num_local_experts=experts // size,
        experts_per_token=topk, hidden_dim=hidden, intermediate_size=width,
        moe_parallel_config=parallel,
    )
    layer.ckpt_gate_proj_name = 'gate_proj'
    layer.ckpt_up_proj_name = 'up_proj'
    layer.ckpt_down_proj_name = 'down_proj'
    monkeypatch.setattr(int8_experts, '_device_architecture', lambda: 'gfx938')
    monkeypatch.setattr(
        compressed_tensors_moe_w8a8_int8, 'select_int8_moe_backend',
        lambda **kw: (None, int8_experts.HcuAiterInt8Experts),
    )
    for prefix in ('model.layers.0.mlp.experts', 'mtp.layers.0.mlp.experts'):
        layer.quant_method = cfg.get_quant_method(layer, prefix)
        assert type(layer.quant_method) is provider.ChannelInt8IpcMoEMethod
        assert layer.quant_method.vendor_solution == solution
        check_ipc_quant_support(layer)
    if size > 1:
        # Public EP8 support on gfx936 does not also grant IPC admission.
        monkeypatch.setattr(int8_experts, '_device_architecture', lambda: 'gfx936')
        with pytest.raises(ValueError, match='BW1100'):
            cfg.get_quant_method(layer, prefix)
        monkeypatch.setattr(int8_experts, '_device_architecture', lambda: 'gfx938')
    cfg.ignore.append(f'{prefix}.{experts - 1}.down_proj')
    with pytest.raises(ValueError, match='uniform'):
        cfg.get_quant_method(layer, prefix)


@pytest.mark.parametrize('assigned_arch', ['gfx936', 'gfx938', 'gfx942'])
def test_ep2_checks_actual_nonzero_worker_arch(monkeypatch, qualified_ep2_device, assigned_arch):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda index: SimpleNamespace(
        gcnArchName='gfx936' if index == 0 else assigned_arch + ':sramecc+',
    ))
    assert (config_rejection(ep_config()) is None) == (assigned_arch in ('gfx936', 'gfx938'))


@pytest.mark.parametrize(('field', 'value'), [
    ('ep_size', 4), ('tp_size', 2), ('dp_size', 2), ('pcp_size', 2),
    ('sp_size', 2), ('enable_eplb', True),
])
def test_unqualified_ep_topologies_refuse_before_conversion(field, value):
    actual = ep_config()
    setattr(actual.moe_parallel_config, field, value)
    assert config_rejection(actual) is not None


@pytest.mark.parametrize(('field', 'value'), [
    ('num_experts', 128), ('num_local_experts', 64), ('hidden_dim', 1024),
    ('intermediate_size_per_partition', 256), ('experts_per_token', 4),
    ('in_dtype', torch.float16), ('elastic_ep_max_dp_size', 2),
])
def test_unqualified_ep_geometry_refuses_before_conversion(field, value):
    actual = ep_config()
    setattr(actual, field, value)
    assert config_rejection(actual) is not None


def test_public_ep_apply_forwards_canonical_map_and_compatibility_optin(monkeypatch,qualified_ep2_device):
    from hcu_vllm_das.moe import int8_experts, fused_moe_aiter
    from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config
    monkeypatch.setattr(int8_experts, '_require_active', lambda: qualified_ep2_device)
    cfg = ep_config()
    s1 = torch.empty((128, 1024, 1), device='meta')
    s2 = torch.empty((128, 2048, 1), device='meta')
    quant = int8_w8a8_moe_quant_config(w1_scale=s1, w2_scale=s2,
                                    a1_scale=None, a2_scale=None, per_act_token_quant=True)
    expert = int8_experts.HcuAiterInt8Experts(cfg, quant)
    x = torch.empty((1, 2048), dtype=torch.bfloat16, device='meta')
    w1 = torch.empty((128, 1024, 2048), dtype=torch.int8, device='meta')
    w2 = torch.empty((128, 2048, 512), dtype=torch.int8, device='meta')
    ids = torch.empty((1, 8), dtype=torch.int32, device='meta')
    weights = torch.empty((1, 8), dtype=torch.float32, device='meta')
    mapping = torch.empty(256, dtype=torch.int32, device='meta')
    empty = torch.empty(0, device='meta')
    seen = []
    monkeypatch.setattr(fused_moe_aiter, 'apply_aiter_int8_moe', lambda **kw: seen.append(kw) or x)
    output = torch.empty_like(x)
    expert.apply(output, x, w1, w2, weights, ids, MoEActivation.SILU,
                 256, mapping, None, None, empty, empty, None, False)
    assert seen[0]['expert_map'] is mapping and seen[0]['allow_ep_global_profile'] is True
    with pytest.raises(ValueError, match='routing'):
        expert.apply(output, x, w1, w2, weights, ids, MoEActivation.SILU,
                     256, None, None, None, empty, empty, None, False)


@pytest.mark.parametrize('ep', [False, True])
def test_passthrough_pf_cannot_claim_local_asm_output_is_globally_reduced(ep):
    from hcu_vllm_das.moe.int8_experts import HcuAiterInt8Experts
    from vllm.model_executor.layers.fused_moe.all2all_utils import maybe_make_prepare_finalize
    actual = ep_config() if ep else config()
    actual.moe_parallel_config.all2all_backend = 'passthrough'
    pf = maybe_make_prepare_finalize(actual, None, allow_new_interface=True)
    assert type(pf).__name__ == 'PassThroughPrepareAndFinalize'
    assert pf.output_is_reduced()
    # ASM computes only local experts and delegates reduction to Core runner.
    assert config_rejection(actual) is not None
    assert not HcuAiterInt8Experts._supports_parallel_config(actual.moe_parallel_config)


def test_static_ep_uses_actual_parallel_config_normalized_dp_capacity(qualified_ep2_device):
    from vllm.config import ParallelConfig
    parallel = ParallelConfig(tensor_parallel_size=2, enable_expert_parallel=True,
                              disable_custom_all_reduce=True)
    assert not parallel.enable_elastic_ep and parallel.elastic_ep_max_dp_size == 1
    actual = ep_config(elastic_ep_max_dp_size=parallel.elastic_ep_max_dp_size)
    assert config_rejection(actual) is None
