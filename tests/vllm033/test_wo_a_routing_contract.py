"""CPU routing regressions without initializing the ROCm attention backend.

Execute the production functions with controlled backend collaborators. GPU
arithmetic and capture remain covered by the separate HCU kernel tests.
"""
import ast
from contextlib import nullcontext
from collections import defaultdict
from functools import lru_cache, partial
from pathlib import Path
from types import MethodType, ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from hcu_vllm_das.adapter_api import optional_adapter_module

SOURCE = Path(__file__).resolve().parents[2] / 'adapter_extension/src/hcu_vllm_das'


def functions(filename, names, **namespace):
    path = SOURCE / filename
    tree = ast.parse(path.read_text())
    body = [node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in body} == set(names)
    namespace.update(__package__='hcu_vllm_das', torch=torch, MethodType=MethodType)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), namespace)
    return NS(**namespace)


def module(monkeypatch, name, **attributes):
    import sys

    value = ModuleType(name)
    value.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, value)
    return value


@pytest.mark.parametrize('dp_size', [1, 2, 4, 8, 16])
@pytest.mark.parametrize('quant_kind', ['ct', 'fp8'])
@pytest.mark.parametrize('blas_overridden', [False, True])
def test_bf16_layout_has_no_dp_count_gate(monkeypatch, dp_size, quant_kind, blas_overridden):
    ct, fp8 = type('CT', (), {}), type('FP8', (), {})
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setenv('HCU_VLLM_WO_A_TOKEN_MAJOR', '1')
    module(monkeypatch, 'hcu_vllm_das.quantization.ct_w4a8', HcuDSV41CTW4A8Config=ct)
    module(monkeypatch, 'hcu_vllm_das.adapter_api',
           adapter_module=lambda _: NS(HcuDSV41ChannelFP8Config=fp8))
    qualify = Mock(return_value=True)
    code = functions('wo_a_layout.py', ['configured'],
                     _BLAS_OVERRIDDEN=blas_overridden, _cache_contract=lambda _: (True, False),
                     native=NS(_get_cached_wo_a_bf16=object()),
                     qualify_wo_a_layout=qualify)
    config = NS(quant_config=(ct if quant_kind == 'ct' else fp8)(),
                model_config=NS(hf_config=NS(model_type='deepseek_v41'),
                                hf_text_config=NS(model_type='deepseek_v41', hidden_size=5120)),
                parallel_config=NS(data_parallel_size=dp_size, enable_expert_parallel=True,
                                   tensor_parallel_size=1, pipeline_parallel_size=1,
                                   prefill_context_parallel_size=1))
    assert code.configured(config, 'cuda:0')
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
    assert not code.configured(config, 'cuda:0')
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    qualify.assert_called_once_with('cuda:0')
    qualify.return_value = False
    assert not code.configured(config, 'cuda:0')
    qualify.return_value = True
    config.parallel_config.tensor_parallel_size = 2
    assert not code.configured(config, 'cuda:0')
    config.parallel_config.tensor_parallel_size = 1
    config.quant_config = object()
    assert not code.configured(config, 'cuda:0')


@pytest.mark.parametrize('qualified', [False, True])
def test_custom_blas_requires_numeric_layout_preflight(qualified):
    qualify = Mock(return_value=qualified)
    cache = object()
    code = functions('wo_a_layout.py', ['qualify_wo_a_layout'],
                     _SOURCE_MATCHES=False, _BLAS_OVERRIDDEN=True,
                     _cache_contract=lambda _: (True, False),
                     native=NS(_get_cached_wo_a_bf16=cache), _qualify_layout=qualify)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: NS(
            gcnArchName='gfx938', multi_processor_count=64))
        assert code.qualify_wo_a_layout('cuda:0') is qualified
    qualify.assert_called_once_with(torch.device('cuda:0'), cache, False)


@pytest.mark.parametrize('transposed', [False, True])
@pytest.mark.parametrize('mismatch', [None, (3, 64), (96, 128)])
def test_numeric_preflight_covers_unsampled_shapes(monkeypatch, transposed, mismatch):
    # Keep arithmetic small while executing the real qualification loop. The
    # collaborator differs only at a formerly untested row/head combination.
    seen = defaultdict(int)
    device = torch.device('cuda:0')

    def random_values(shape, **kwargs):
        if shape == (8192, 4096):
            return torch.zeros((1, 1), dtype=torch.bfloat16)
        rows, heads, _ = shape
        return torch.zeros((rows, heads, 1), dtype=torch.bfloat16)

    def expected(owner, value, positions):
        return torch.zeros((value.shape[0], 1), dtype=torch.bfloat16)

    def actual(cache, weight, value):
        shape = value.shape[:2]
        seen[shape] += 1
        return torch.full((shape[0], 1), float(shape == mismatch), dtype=torch.bfloat16)

    monkeypatch.setattr(torch, 'randn', random_values)
    monkeypatch.setattr(torch, 'Generator', lambda **kw: NS(manual_seed=lambda _: None))
    monkeypatch.setattr(torch.cuda, 'device', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    qualified = set()
    code = functions('wo_a_layout.py', ['_qualify_layout'],
                     lru_cache=lru_cache, SimpleNamespace=NS,
                     _qualified_devices=qualified, _O_PROJ=expected, _project=actual,
                     _LOG=NS(warning=Mock(), info=Mock()))
    assert code._qualify_layout(device, object(), transposed) is (mismatch is None)
    assert (device in qualified) is (mismatch is None)
    if mismatch is None:
        assert set(seen) == {(rows, heads) for rows in range(1, 257) for heads in (64, 128)}
        assert set(seen.values()) == {2 if transposed else 1}
    else:
        assert seen[mismatch] > 0


@pytest.fixture
def routing(monkeypatch):
    # Install the companion kernel as a controlled collaborator. Importing the
    # real one would make every case here unrunnable on an adapter at the
    # declared floor, which is the environment the fallback exists for.
    supported = Mock(return_value=True)
    kernel = module(monkeypatch, 'hcu_adapter.kernels.grouped_int8_wo_a_triton',
                    supported=supported, grouped_int8_wo_a=Mock())
    pages = Mock(return_value=None)
    module(monkeypatch, 'hcu_vllm_das.dsa_prefill_pages', active_prefill_pages=pages)
    warning = Mock()
    # The packaged projection provider is a separate opt-in. Keep it off here
    # and select it explicitly in the case that covers the exclusion.
    packaged = NS(requested=False, projection=Mock(return_value=None))
    code = functions('w4a8_projections.py',
                     ['_project_checkpoint_wo_a', '_project_wo_a', 'bind_wo_a'],
                     _is_dynamic_channel_int8=lambda scheme: scheme == 'int8',
                     optional_adapter_module=optional_adapter_module,
                     install_sglang_triton_scaled_mm=Mock(return_value=False),
                     _hip_requested=lambda: packaged.requested,
                     _try_packaged_wo_a=packaged.projection,
                     _STATS=defaultdict(int), ops=Mock(), partial=partial,
                     logger=NS(info=Mock(), info_once=Mock(), warning_once=warning))
    return NS(code=code, pages=pages, supported=supported, kernel=kernel,
              warning=warning, packaged=packaged)


def test_checkpoint_weights_use_live_transpose_view(routing):
    groups, rank, width, rows = 2, 5, 6, 3
    weight = torch.arange(groups * rank * width, dtype=torch.int8).reshape(groups * rank, width)
    owner = NS(n_local_heads=groups, n_local_groups=groups, o_lora_rank=rank,
               wo_a=NS(weight=weight, weight_scale=torch.ones(groups * rank, 1)),
               _wo_b_after_wo_a=lambda value: value)

    def projection(x, w, scales):
        return torch.stack([x[:, g].float() @ w[g * rank:(g + 1) * rank].float().T
                            * scales[g * rank:(g + 1) * rank].flatten()
                            for g in range(groups)], 1).flatten(1).to(x.dtype)

    def grouped(x, w, scales, g, r):
        assert (g, r) == (groups, rank)
        assert w.data_ptr() == owner.wo_a.weight.data_ptr()
        assert w.stride() == (1, width)
        return projection(x, w.T, scales)

    owner._wo_a_grouped_int8 = Mock(side_effect=grouped)
    owner._wo_a_checkpoint_projection = Mock(side_effect=lambda x, p:
                                             projection(x, owner.wo_a.weight, owner.wo_a.weight_scale))
    project = routing.code._project_checkpoint_wo_a
    for offset in (0, 3):
        x = (torch.arange(rows * groups * width).reshape(rows, groups, width) + offset).to(torch.bfloat16)
        owner.wo_a.weight.add_(1)
        torch.testing.assert_close(project(owner, x, None),
                                   projection(x, weight, owner.wo_a.weight_scale))
    assert owner._wo_a_grouped_int8.call_count == 2
    owner._wo_a_checkpoint_projection.assert_not_called()
    routing.supported.return_value = False
    torch.testing.assert_close(project(owner, x, None), projection(x, weight, owner.wo_a.weight_scale))
    assert owner._wo_a_checkpoint_projection.call_count == 1
    routing.supported.return_value = True
    routing.pages.return_value = NS(transport_only=False)
    project(owner, x, None)
    assert owner._wo_a_checkpoint_projection.call_count == 2
    assert owner._wo_a_grouped_int8.call_count == 2
    routing.pages.return_value = None
    assert project(owner, x[:0], None).shape == (0, groups * rank)
    assert owner._wo_a_checkpoint_projection.call_count == 2


@pytest.mark.parametrize('packaged_requested', [False, True])
def test_checkpoint_decode_graph_does_not_read_eager_prefill_state(
        monkeypatch, routing, packaged_requested):
    from contextvars import ContextVar

    pages = ContextVar('test_wo_a_prefill', default=None)
    module(monkeypatch, 'hcu_vllm_das.dsa_prefill_pages',
           active_prefill_pages=lambda: pages.get())
    monkeypatch.setattr(routing.kernel, 'supported', lambda *args: True)
    fallback = Mock(side_effect=lambda value, positions: value.flatten(1))
    owner = NS(n_local_heads=2, n_local_groups=2, o_lora_rank=6,
               wo_a=NS(weight=torch.ones(12, 6, dtype=torch.int8),
                       weight_scale=torch.ones(12, 1)),
               _wo_b_after_wo_a=lambda value: value,
               _wo_a_grouped_int8=lambda value, *args: value.flatten(1),
               _wo_a_checkpoint_projection=fallback)
    if packaged_requested:
        owner._hcu_grouped_int8_candidate = Mock(return_value=None)
    project = routing.code._project_checkpoint_wo_a
    compiled = torch.compile(lambda value: project(owner, value, None),
                             backend='eager', fullgraph=True, dynamic=True)
    x = torch.randn(3, 2, 6)
    torch.testing.assert_close(compiled(x), x.flatten(1))
    token = pages.set(NS(transport_only=False))
    try:
        y = torch.randn(7, 2, 6)
        torch.testing.assert_close(compiled(y), y.flatten(1))
        fallback.assert_not_called()
        torch.testing.assert_close(project(owner, y, None), y.flatten(1))
        fallback.assert_called_once()
    finally:
        pages.reset(token)


@pytest.mark.parametrize('upstream_binds', [True, False])
def test_binding_preserves_loader_and_rebinding_is_not_recursive(monkeypatch, routing, upstream_binds):
    attention = type('Attention', (), {})
    module(monkeypatch, 'vllm.models.deepseek_v41.amd.rocm',
           DeepseekV41ROCMAiterMLAAttention=attention)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: NS(gcnArchName='gfx938'))
    monkeypatch.setattr(torch.version, 'hip', 'test')
    grouped = Mock()
    monkeypatch.setattr(routing.kernel, 'grouped_int8_wo_a', grouped)
    loader = object()

    def upstream_bind(owner, config, *, try_projection=None):
        if upstream_binds:
            owner.wo_a.quant_method = loader
            owner._o_proj = Mock()
        return upstream_binds

    binder = Mock(side_effect=upstream_bind)
    module(monkeypatch, 'hcu_vllm_das.quantization.v41_int8_projections',
           try_bind_grouped_wo_a=binder)
    owner = attention()
    owner.wo_a = NS(scheme='int8', weight=NS(is_cuda=True, device=torch.device('cuda:0')))
    layer, config = NS(attn=owner), object()
    for _ in range(2):
        routing.code.bind_wo_a([layer], config)
        assert owner._wo_a_grouped_int8 is grouped
        if upstream_binds:
            assert owner.wo_a.quant_method is loader
            assert owner._o_proj.__func__ is routing.code._project_checkpoint_wo_a
            assert isinstance(owner._wo_a_checkpoint_projection, Mock)
        else:
            assert owner._o_proj.__func__ is routing.code._project_wo_a
    assert binder.call_count == 2
    assert all(call.args == (owner, config) and call.kwargs == {'try_projection': None}
               for call in binder.call_args_list)


@pytest.mark.parametrize('upstream_binds', [True, False])
def test_missing_paired_kernel_retains_the_existing_int8_projection(
        monkeypatch, routing, upstream_binds):
    # An adapter build that satisfies the declared hcu-adapter floor can
    # predate the paired kernel. gfx938 construction must keep the existing
    # channel INT8 projection rather than raise ModuleNotFoundError.
    import sys

    attention = type('Attention', (), {})
    module(monkeypatch, 'vllm.models.deepseek_v41.amd.rocm',
           DeepseekV41ROCMAiterMLAAttention=attention)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: NS(gcnArchName='gfx938'))
    monkeypatch.setattr(torch.version, 'hip', 'test')
    monkeypatch.setitem(sys.modules, 'hcu_adapter.kernels.grouped_int8_wo_a_triton', None)
    loader = object()

    def upstream_bind(owner, config, *, try_projection=None):
        if upstream_binds:
            owner.wo_a.quant_method = loader
            owner._o_proj = Mock()
        return upstream_binds

    binder = Mock(side_effect=upstream_bind)
    module(monkeypatch, 'hcu_vllm_das.quantization.v41_int8_projections',
           try_bind_grouped_wo_a=binder)
    owner = attention()
    owner.wo_a = NS(scheme='int8', weight=NS(is_cuda=True, device=torch.device('cuda:0')))
    layer, config = NS(attn=owner), object()
    routing.code.bind_wo_a([layer], config)
    assert owner._wo_a_grouped_int8 is None
    assert not hasattr(owner, '_wo_a_checkpoint_projection')
    if upstream_binds:
        # The upstream loader binding stays in place and is not wrapped.
        assert owner.wo_a.quant_method is loader
        assert isinstance(owner._o_proj, Mock)
    else:
        assert owner._o_proj.__func__ is routing.code._project_wo_a
    routing.warning.assert_called_once()


def test_failure_inside_an_installed_paired_kernel_is_not_swallowed(monkeypatch, routing):
    # An installed kernel whose own dependency is missing must not be mistaken
    # for an absent companion module and silently downgraded.
    import importlib

    attention = type('Attention', (), {})
    module(monkeypatch, 'vllm.models.deepseek_v41.amd.rocm',
           DeepseekV41ROCMAiterMLAAttention=attention)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: NS(gcnArchName='gfx938'))
    monkeypatch.setattr(torch.version, 'hip', 'test')

    def broken(name, *args, **kwargs):
        raise ModuleNotFoundError("No module named 'lightop'", name='lightop')

    monkeypatch.setattr(importlib, 'import_module', broken)
    module(monkeypatch, 'hcu_vllm_das.quantization.v41_int8_projections',
           try_bind_grouped_wo_a=Mock(return_value=True))
    owner = attention()
    owner.wo_a = NS(scheme='int8', weight=NS(is_cuda=True, device=torch.device('cuda:0')))
    with pytest.raises(ModuleNotFoundError, match='lightop'):
        routing.code.bind_wo_a([NS(attn=owner)], object())
    routing.warning.assert_not_called()


@pytest.mark.parametrize('checkpoint_layout', [False, True])
def test_explicit_packaged_provider_precedes_default_grouped_kernel(routing, checkpoint_layout):
    groups, rank, width, rows = 2, 4, 6, 3
    weight = torch.arange(groups * rank * width, dtype=torch.int8).reshape(groups * rank, width)
    owner = NS(n_local_heads=groups, n_local_groups=groups, o_lora_rank=rank,
               head_dim=width, wo_a=NS(weight=weight if checkpoint_layout else weight.T,
                                     weight_scale=torch.ones(groups * rank, 1)),
               _wo_b_after_wo_a=lambda value: value,
               _wo_a_grouped_int8=Mock(return_value=torch.full((rows, groups * rank), 7.)))
    # Spare head capacity leaves a strided view of the actual consumer input.
    attn_out = torch.zeros(rows, groups + 1, width)
    packaged = Mock(return_value=torch.full((rows, groups, rank), 5.))
    baseline = Mock(return_value=torch.full((rows, groups, rank), 9.))
    if checkpoint_layout:
        # Exercise the existing checkpoint owner rather than a stand-in that
        # always reports a hit. Its preflight miss must retain its own fallback.
        upstream = functions('quantization/v41_int8_projections.py', ['_int8_o_proj'],
                             active_prefill_pages=routing.pages)
        owner._hcu_grouped_int8 = NS(grouped_projection=baseline)
        owner._hcu_grouped_int8_candidate = packaged
        owner._wo_a_checkpoint_projection = MethodType(upstream._int8_o_proj, owner)
        project = partial(routing.code._project_checkpoint_wo_a, owner)
    else:
        project = partial(routing.code._project_wo_a, owner, try_projection=packaged)

    assert torch.all(project(attn_out, None) == 5)
    packaged.assert_called_once()
    x, w, scale = packaged.call_args.args
    assert x.shape == (rows, groups, width) and x.data_ptr() == attn_out.data_ptr()
    assert w.shape == weight.shape and w.data_ptr() == weight.data_ptr()
    assert scale is owner.wo_a.weight_scale
    owner._wo_a_grouped_int8.assert_not_called()
    baseline.assert_not_called()

    packaged.return_value = None
    assert torch.all(project(attn_out, None) == (9 if checkpoint_layout else 7))
    assert packaged.call_count == 2
    if checkpoint_layout:
        baseline.assert_called_once()
        owner._wo_a_grouped_int8.assert_not_called()
    else:
        owner._wo_a_grouped_int8.assert_called_once()

    # A selected provider that fails after dispatch must surface the failure.
    packaged.side_effect = RuntimeError('packaged launch failed')
    with pytest.raises(RuntimeError, match='packaged launch failed'):
        project(attn_out, None)


def test_compiled_ct_layout_skips_eager_packaged_provider(monkeypatch, routing):
    # Use the actual opt-in gate: compilation must skip the eager provider
    # before either resolving its module or updating its host-side counters.
    provider = Mock(side_effect=AssertionError('eager provider resolved during compilation'))
    packaged = functions('w4a8_projections.py',
                         ['_try_packaged_projection', '_try_packaged_wo_a'],
                         _hip_provider=provider, _STATS=defaultdict(int), logger=Mock())
    monkeypatch.setattr(routing.kernel, 'supported', lambda *args: True)
    owner = NS(n_local_heads=2, n_local_groups=2, head_dim=6, o_lora_rank=6,
               wo_a=NS(weight=torch.ones(6, 12, dtype=torch.int8),
                       weight_scale=torch.ones(12, 1)),
               _wo_b_after_wo_a=lambda value: value,
               _wo_a_grouped_int8=lambda value, *args: value.flatten(1))
    project = routing.code._project_wo_a
    compiled = torch.compile(
        lambda value: project(owner, value, None, try_projection=packaged._try_packaged_wo_a),
        backend='eager', fullgraph=True, dynamic=True)
    for rows in (3, 7):
        x = torch.randn(rows, 3, 6)
        torch.testing.assert_close(compiled(x), x[:, :2].flatten(1))
    provider.assert_not_called()
    assert not packaged._STATS
