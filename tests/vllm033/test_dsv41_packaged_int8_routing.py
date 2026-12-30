# SPDX-License-Identifier: Apache-2.0
"""CPU routing checks for optional packaged DSV4.1 INT8 projections."""
import sys
from functools import wraps
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das import w4a8_projections as routes
from hcu_vllm_das.quantization import v41_int8_consumer as consumer
from hcu_vllm_das.quantization import v41_int8_projections as grouped


def _isolated_import(module):
    """Exercise first-import behavior without replacing a live module."""
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location(module.__name__ + '_probe', module.__file__)
    probe = module_from_spec(spec)
    spec.loader.exec_module(probe)
    return probe


@pytest.mark.parametrize('requested, available', [(False, False), (True, False), (True, True)])
def test_wo_a_preserves_grouped_loader_and_page_selection(monkeypatch, requested, available):
    from vllm.models.deepseek_v41.amd import rocm

    class Attention:
        pass

    events = []
    monkeypatch.setattr(rocm, 'DeepseekV41ROCMAiterMLAAttention', Attention)
    monkeypatch.setattr(routes, '_is_dynamic_channel_int8', lambda scheme: True)
    monkeypatch.setattr(routes, 'install_sglang_triton_scaled_mm', lambda: False)
    monkeypatch.setattr(routes, '_hip_requested', lambda: requested)
    # This case covers the packaged provider on a device without the gfx938
    # grouped WO-A kernel, so no additional projection owner is installed.
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: NS(gcnArchName='gfx942'))
    monkeypatch.setattr(grouped, '_GroupedInt8Method', lambda cfg: 'grouped loader')
    monkeypatch.setattr(grouped, 'active_prefill_pages',
                        lambda: NS(complete_prompts=True, has_cached_prefix=True))
    w = torch.empty((8, 4), dtype=torch.int8)
    s = torch.empty((8, 1), dtype=torch.float32)
    owner = Attention()
    owner.wo_a = NS(weight=NS(device=torch.device('cuda')), weight_scale=s, scheme=object())
    owner.n_local_heads = owner.n_local_groups = 2
    owner.o_lora_rank = 4
    owner._wo_b_after_wo_a = lambda out: out

    def record(name, value):
        def impl(x, weight, scale):
            assert weight is w and scale is s  # No CT transpose in the grouped route.
            events.append(name)
            return x.new_full((x.shape[0], 2, 4), value)
        return impl

    kernel = NS(supports_grouped_projection=lambda device: True,
                try_grouped_projection=record('cached prefix', 1),
                grouped_projection=record('grouped', 2))
    monkeypatch.setattr(grouped, 'optional_adapter_module', lambda _: kernel)
    monkeypatch.setattr(routes, '_hip_provider', lambda: record('HIP', 3) if available else None)
    routes.bind_wo_a([NS(attn=owner)], quant_config=object())
    assert owner.wo_a.quant_method == 'grouped loader'
    owner.wo_a.weight = w
    assert torch.all(owner._o_proj(torch.empty((3, 2, 4)), None) == (3 if available else 1))
    assert events == (['HIP'] if available else ['cached prefix'])
    events.clear()
    monkeypatch.setattr(grouped, 'active_prefill_pages', lambda: None)
    assert owner._o_proj(torch.empty((0, 2, 4)), None).shape == (0, 8)
    assert events == ['grouped']


@pytest.mark.parametrize('prefix', ['lm_head', 'model.markov_head.markov_w2'])
def test_vocab_heads_hit_and_fallback(monkeypatch, prefix):
    monkeypatch.setattr(routes, '_hip_requested', lambda: True)
    weight = torch.empty((6, 4), dtype=torch.int8)
    layer = NS(weight=weight.t(), weight_scale=torch.ones((6, 1)))
    x = torch.ones((2, 3, 4), dtype=torch.bfloat16)
    bias = torch.full((6,), 2, dtype=x.dtype)
    method = NS(apply=lambda layer, x, bias=None: 'CT')
    routes._bind_hip_vocab_head(method, prefix)
    monkeypatch.setattr(routes, '_hip_provider', lambda: None)
    assert method.apply(layer, x, bias) == 'CT'

    def provider(x3, w, scale):
        assert x3.shape == (6, 1, 4)
        assert w.is_contiguous() and w.data_ptr() == weight.data_ptr()
        assert scale is layer.weight_scale
        return x3.new_ones((6, 1, 6))

    monkeypatch.setattr(routes, '_hip_provider', lambda: provider)
    out = method.apply(layer, x, bias)
    assert out.shape == (2, 3, 6) and torch.all(out == 3)

    def failed_launch(*args):
        raise RuntimeError('launch failed')

    monkeypatch.setattr(routes, '_hip_provider', lambda: failed_launch)
    with pytest.raises(RuntimeError, match='launch failed'):
        method.apply(layer, x)


def test_wo_a_native_layout_can_fall_back_without_copy(monkeypatch):
    w = torch.empty((8, 4), dtype=torch.int8)
    scale = torch.ones((8, 1))
    layer = NS(wo_a=NS(weight=w.t(), weight_scale=scale), n_local_groups=2,
               n_local_heads=2, head_dim=4, o_lora_rank=4,
               _wo_b_after_wo_a=lambda out: out)
    x = torch.ones((3, 2, 4), dtype=torch.bfloat16)
    calls = []

    def candidate(x3, weight, ws):
        assert weight.is_contiguous() and weight.data_ptr() == w.data_ptr()
        assert ws is scale
        calls.append('preflight miss')
        return None

    def quantize(rows, symmetric):
        assert symmetric
        return rows.to(torch.int8), torch.ones((rows.shape[0], 1)), None

    def scaled_mm(codes, weight, xs, ws, dtype, bias):
        calls.append('native GEMM')
        return torch.ones((3, 4), dtype=dtype)

    monkeypatch.setattr(routes.ops, 'scaled_int8_quant', quantize)
    monkeypatch.setattr(torch.ops, 'vllm', NS(int8_scaled_mm_func=scaled_mm))
    assert torch.all(routes._project_wo_a(layer, x, None, try_projection=candidate) == 1)
    assert calls == ['preflight miss', 'native GEMM', 'native GEMM']
    assert layer.wo_a.weight.stride() == (1, 4)


def test_ct_scaled_mm_dtype_gate_still_excludes_fp8(monkeypatch):
    from vllm.model_executor.kernels.linear.scaled_mm import triton

    def vendor(a, b, scale_a, scale_b, out_dtype, bias, best_config):
        return 'vendor'

    monkeypatch.setitem(sys.modules, 'lightop.gemm_ops', NS(triton_scaled_mm=vendor))
    monkeypatch.setattr(triton, 'triton_scaled_mm', lambda *args, **kwargs: 'original')
    monkeypatch.setattr(triton, '_hcu_sglang_triton_scaled_mm', None, raising=False)
    monkeypatch.delenv(routes._SGLANG_TRITON_ENV, raising=False)
    assert routes.install_sglang_triton_scaled_mm() is False
    monkeypatch.setenv(routes._SGLANG_TRITON_ENV, '1')
    assert routes.install_sglang_triton_scaled_mm() is True
    assert routes.install_sglang_triton_scaled_mm() is False
    fp32 = NS(dtype=torch.float32)
    int8 = NS(dtype=torch.int8)
    fp8 = NS(dtype=torch.float8_e4m3fn)
    for a, w, sa, sw, expected in ((int8, int8, fp32, fp32, 'vendor'),
                                    (fp8, fp8, fp32, fp32, 'original'),
                                    (int8, fp8, fp32, fp32, 'original'),
                                    (int8, int8, int8, fp32, 'original')):
        assert triton.triton_scaled_mm(a, w, sa, sw, torch.bfloat16) == expected
    assert triton.triton_scaled_mm(int8, int8, fp32, fp32, torch.bfloat16,
                                  extra='tuning') == 'original'


@torch.inference_mode()
def test_int8_markov_admission_requires_native_quantization(monkeypatch):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead
    from hcu_vllm_das import dspark_greedy_admission as admission

    from vllm.models.deepseek_v41.amd.dspark import DSparkDeepseekV4ForCausalLM as NativeModel
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator as NativeSpec

    monkeypatch.setattr(admission, '_native_contract', lambda: True)
    monkeypatch.setattr(
        admission, '_int8_markov_kernel',
        lambda: NS(fused_int8_markov_greedy=lambda *a, **kw: None),
    )
    monkeypatch.setattr(
        torch.cuda, 'get_device_properties',
        lambda _: NS(gcnArchName='gfx938', multi_processor_count=64),
    )

    class CudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

        @property
        def device(self):
            return torch.device('cuda:0')

        def t(self):
            return torch.Tensor._make_subclass(CudaTensor, super().t())

    def make_cuda(tensor):
        return torch.Tensor._make_subclass(CudaTensor, tensor)

    method = CompressedTensorsLinearMethod.__new__(CompressedTensorsLinearMethod)
    scheme = consumer.CompressedTensorsW8A8Int8.__new__(consumer.CompressedTensorsW8A8Int8)
    scheme.strategy = 'channel'
    scheme.is_static_input_scheme = False
    scheme.input_symmetric = True
    kernel_cls = consumer.TritonInt8ScaledMMLinearKernel
    kernel = kernel_cls.__new__(kernel_cls)
    kernel.layer_param_names = ['weight', 'weight_scale', 'input_scale', 'input_zero_point', 'azp_adj']
    scheme.kernel = kernel
    w1 = make_cuda(torch.empty((129280, 256), dtype=torch.bfloat16))
    w2 = make_cuda(torch.empty((129280, 256), dtype=torch.int8).t())
    w2_s = make_cuda(torch.empty((129280, 1), dtype=torch.float32))
    emb = torch.nn.Embedding(4, 4)
    emb._parameters['weight'] = w1
    head = DSparkMarkovHead.__new__(DSparkMarkovHead)
    torch.nn.Module.__init__(head)
    head.markov_w1 = emb
    head.markov_w2 = NS(
        weight=w2, weight_scale=w2_s, bias=None, tp_size=1,
        scheme=scheme, quant_method=method,
    )

    model = NativeModel.__new__(NativeModel)
    torch.nn.Module.__init__(model)
    model._hcu_markov_pointwise = False
    model._hcu_markov_int8_fused = True
    model.model = NS(markov_head=head)
    processor = LogitsProcessor.__new__(LogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.head_dtype = torch.bfloat16
    processor.scale = 1.0
    processor.soft_cap = None
    processor.logits_as_input = False
    processor.org_vocab_size = 129280
    model.logits_processor = processor
    spec = NativeSpec.__new__(NativeSpec)
    spec.model = model
    spec.num_speculative_steps = 3
    spec.draft_tokens = make_cuda(torch.empty((4, 3), dtype=torch.int64))
    spec.draft_logits = None
    spec.draft_watermarker = None
    spec._d2t_scatter_index = None
    spec._draft_topk = None
    spec.use_confidence_head = False
    spec.acceptance_estimator = None
    hidden = make_cuda(torch.empty((6, 5120), dtype=torch.bfloat16))

    monkeypatch.delenv(routes._SGLANG_WOA_ENV, raising=False)
    assert admission.supported(model, spec, 2, hidden) is True
    assert admission.qualify_markov(model, spec) is True

    # A declared model contract may skip numerical preflight, never method checks.
    def assert_fallback():
        assert not admission.qualify_markov(model, spec)
        assert not admission.supported(model, spec, 2, hidden, require_qualification=False)
        assert not admission.sample_sequential(model, spec, 2, hidden)

    # The CT kernel resolves triton_scaled_mm through the live module, even
    # when a native contract or an earlier numerical preflight is available.
    triton = consumer.scaled_mm_triton
    with monkeypatch.context() as mp:
        def vendor(a, b, scale_a, scale_b, out_dtype, bias, best_config):
            out = torch.zeros((a.shape[0], 16), dtype=out_dtype)
            out[:, 7] = 1
            return out

        mp.setitem(sys.modules, 'lightop.gemm_ops', NS(triton_scaled_mm=vendor))
        mp.setattr(triton, 'triton_scaled_mm', triton.triton_scaled_mm)
        mp.setattr(triton, '_hcu_sglang_triton_scaled_mm', None, raising=False)
        mp.setenv(routes._SGLANG_TRITON_ENV, '1')
        assert routes.install_sglang_triton_scaled_mm()
        mp.delenv(routes._SGLANG_TRITON_ENV)
        q = torch.zeros(2, 256, dtype=torch.int8)
        scale = torch.ones(2, 1)
        logits = triton._int8_scaled_mm_func(q, q.t(), scale, scale, torch.bfloat16)
        assert logits.argmax(-1).tolist() == [7, 7]
        assert _isolated_import(consumer).native_scaled_mm() is None
        spec.draft_tokens.fill_(-1)
        assert_fallback()
        assert not admission.supported(model, spec, 2, hidden)
        assert spec.draft_tokens.eq(-1).all()
    assert admission.supported(model, spec, 2, hidden)
    with monkeypatch.context() as mp:
        mp.setattr(admission, '_native_contract', lambda: False)
        mp.setattr(model, '_hcu_markov_preflight', admission._preflight_key(model, 3), raising=False)
        assert admission.supported(model, spec, 2, hidden)
        mp.setattr(triton, 'triton_scaled_mm', lambda *args: None)
        assert not admission.supported(model, spec, 2, hidden)
        assert not admission.sample_sequential(model, spec, 2, hidden)
        assert spec.draft_tokens.eq(-1).all()
    assert admission.supported(model, spec, 2, hidden)

    with monkeypatch.context() as mp:
        def switch_during_logits(_):
            mp.setattr(triton, 'triton_scaled_mm', lambda *args: None)
            return torch.zeros((6, 129280), dtype=torch.bfloat16)

        mp.setattr(spec, 'sample_indices', torch.arange(6), raising=False)
        mp.setattr(model, 'compute_draft_logits', switch_during_logits)
        assert not admission.sample_sequential(model, spec, 2, hidden)
        assert spec.draft_tokens.eq(-1).all()
    assert admission.supported(model, spec, 2, hidden)

    # An inherited processor or sampling wrapper must not become the
    # trusted reference just because it was installed before first import.
    for cls, name in ((LogitsProcessor, 'forward'), (NativeSpec, '_sample_logits')):
        with monkeypatch.context() as mp:
            original = getattr(cls, name)
            mp.setattr(cls, name, wraps(original)(lambda *a, **kw: None))
            probe = _isolated_import(admission)
            assert not probe.supported(model, spec, 2, hidden, require_qualification=False)

    # Core calls head.bias -> LogitsProcessor(markov_w2, ...) on every step.
    # A local hook may affect only that projection, leaving base logits alone.
    calls = []

    def force_seven(module, args, output):
        if args[0] is head.markov_w2:
            calls.append('bias')
            output[:, 7] = 1
        return output

    from vllm.model_executor.kernels.linear.scaled_mm import triton as scaled_mm_triton
    with monkeypatch.context() as mp:
        mp.setattr(scaled_mm_triton.ops, 'scaled_int8_quant', lambda *a, **kw: None)
        assert_fallback()
    assert admission.supported(model, spec, 2, hidden)

    def quantize(out, x, scales, azp):
        out.copy_(x)
        scales.fill_(1)

    with monkeypatch.context() as mp:
        mp.setattr(torch.ops, 'vllm', NS(int8_scaled_mm_func=lambda *a: torch.zeros((2, 16))))
        mp.setattr(torch.ops._C, 'dynamic_scaled_int8_quant', quantize, raising=False)
        x = torch.zeros((2, 256), dtype=torch.bfloat16)
        with processor.register_forward_hook(force_seven):
            assert_fallback()
            ids = torch.stack([head.bias(x, processor).argmax(-1) for _ in range(3)], dim=1)
            assert calls == ['bias'] * 3 and ids.tolist() == [[7] * 3] * 2
        # This CPU leaf is still an override, even after removing the hook.
        assert not admission.supported(model, spec, 2, hidden)
        assert head.bias(x, processor).argmax(-1).tolist() == [0, 0]
        with processor.register_forward_pre_hook(lambda *_: None):
            assert_fallback()

    assert admission.supported(model, spec, 2, hidden)
    for module in (emb, processor):
        for entry in ('_compiled_call_impl', '_call_impl'):
            with monkeypatch.context() as mp:
                mp.setitem(module.__dict__, entry, lambda *a: None)
                assert_fallback()
        with monkeypatch.context() as mp:
            mp.setattr(type(module), '__call__', lambda *a: None)
            assert_fallback()

    for owner, name in (
        (head, 'embed'), (head, 'bias'), (processor, 'forward'),
        (processor, '_get_logits'), (processor, '_apply_head'),
        (kernel, '_get_layer_params'),
    ):
        with monkeypatch.context() as mp:
            mp.setitem(owner.__dict__, name, lambda *a: None)
            assert_fallback()
        with monkeypatch.context() as mp:
            mp.setattr(type(owner), name, lambda *a: None)
            assert_fallback()

    for index in range(5):
        names = kernel.layer_param_names.copy()
        names[index] = 'alternate'
        with monkeypatch.context() as mp:
            mp.setattr(kernel, 'layer_param_names', names)
            assert_fallback()
    with monkeypatch.context() as mp:
        mp.delattr(kernel, 'layer_param_names')
        assert_fallback()

    for owner in (scheme, kernel):
        with monkeypatch.context() as mp:
            mp.setitem(owner.__dict__, 'apply_weights', lambda *a: None)
            assert_fallback()
        with monkeypatch.context() as mp:
            mp.setattr(type(owner), 'apply_weights', lambda *a: None)
            assert_fallback()
        with monkeypatch.context() as mp:
            other = type(owner).__new__(type(owner))
            mp.setitem(owner.__dict__, 'apply_weights', other.apply_weights)
            assert_fallback()
    with monkeypatch.context() as mp:
        mp.setattr(scheme, 'kernel', NS(apply_weights=lambda *a: None))
        assert_fallback()
    with monkeypatch.context() as mp:
        mp.setattr(head.markov_w2, 'scheme', NS(
            strategy='channel', is_static_input_scheme=False, input_symmetric=True, kernel=kernel))
        assert_fallback()
    with monkeypatch.context() as mp:
        mp.setattr(CompressedTensorsLinearMethod, 'apply', lambda *a: None)
        assert_fallback()
    assert admission.supported(model, spec, 2, hidden)
    assert admission.qualify_markov(model, spec)

    # A mixed deployment may still load a provider that reads raw storage.
    # Refuse lazy negatives before the first write, including a negative out.
    spec.draft_tokens.fill_(-1)
    for obj, name in ((head.markov_w2, 'weight'), (head.markov_w2, 'weight_scale'),
                      (spec, 'draft_tokens')):
        with monkeypatch.context() as mp:
            mp.setattr(obj, name, torch._neg_view(getattr(obj, name)))
            assert not admission.sample_sequential(model, spec, 2, hidden)
    with monkeypatch.context() as mp:
        mp.setitem(emb._parameters, 'weight', torch._neg_view(w1))
        assert not admission.sample_sequential(model, spec, 2, hidden)
    with monkeypatch.context() as mp:
        mp.setattr(spec, 'sample_indices', torch.arange(6), raising=False)
        base = torch.zeros((6, 129280), dtype=torch.bfloat16)
        mp.setattr(model, 'compute_draft_logits', lambda _: torch._neg_view(base), raising=False)
        assert not admission.sample_sequential(model, spec, 2, hidden)
    assert spec.draft_tokens.eq(-1).all()
    assert admission.supported(model, spec, 2, hidden)

    for target, name in (
        (model, 'markov_embed'), (model, 'markov_bias'),
        (model, 'map_draft_to_target'), (spec, '_sample_logits'),
        (spec, '_maybe_predict_acceptance'), (spec, '_sample_sequential'),
    ):
        # Even a previously qualified model can inherit a replacement from
        # the native class. Neither qualification nor sampling may bypass it.
        cls = type(target)
        with monkeypatch.context() as mp:
            mp.setattr(cls, name, lambda *args: None)
            assert not admission.supported(model, spec, 2, hidden)
            assert_fallback()
        with monkeypatch.context() as mp:
            other = cls.__new__(cls)
            mp.setitem(target.__dict__, name, getattr(other, name))
            assert_fallback()
        assert spec.draft_tokens.eq(-1).all()
        assert admission.qualify_markov(model, spec)
        assert admission.supported(model, spec, 2, hidden)

    with monkeypatch.context() as mp:
        mp.setitem(emb.__dict__, 'forward', torch.nn.Embedding(4, 4).forward)
        assert not admission.supported(model, spec, 2, hidden)
    from types import MethodType
    probe = NS(**vars(spec))
    for name in ('_sample_logits', '_maybe_predict_acceptance', '_sample_sequential'):
        setattr(probe, name, MethodType(getattr(NativeSpec, name), probe))
    assert admission.supported(model, probe, 2, hidden, require_qualification=False)
    probe._sample_logits = spec._sample_logits
    assert not admission.supported(model, probe, 2, hidden, require_qualification=False)

    # 1. Explicit env var rejects INT8 Markov fusion.
    monkeypatch.setenv(routes._SGLANG_WOA_ENV, '1')
    assert admission.supported(model, spec, 2, hidden) is False
    assert admission.qualify_markov(model, spec) is False

    # 2. Bound SGLang roundf vocab head rejects even if env var is later cleared.
    routes._bind_hip_vocab_head(method, 'model.markov_head.markov_w2')
    monkeypatch.delenv(routes._SGLANG_WOA_ENV, raising=False)
    assert admission.supported(model, spec, 2, hidden) is False
    assert admission.qualify_markov(model, spec) is False


def test_markov_logs_each_projection_path_once(monkeypatch):
    from hcu_vllm_das import dspark_greedy_admission as admission

    messages = []
    monkeypatch.setattr(admission._LOG, 'info', messages.append)
    admission._log_admission.cache_clear()
    try:
        for enabled in (True, False, False, True):
            admission._log_admission(enabled)
        assert len(messages) == 2
        assert 'INT8' in messages[0] and 'fused bias' in messages[0]
        assert 'BF16' in messages[1] and 'native bias' in messages[1]
    finally:
        admission._log_admission.cache_clear()


@pytest.fixture
def wo_b_case(monkeypatch):
    from vllm.model_executor.kernels.linear.scaled_mm import triton as scaled_mm_triton
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        CompressedTensorsW8A8Int8,
    )
    from vllm.models.deepseek_v41.amd import rocm

    events = []
    monkeypatch.setattr(grouped, 'active_prefill_pages', lambda: None)

    kernel_obj = scaled_mm_triton.TritonInt8ScaledMMLinearKernel.__new__(
        scaled_mm_triton.TritonInt8ScaledMMLinearKernel
    )
    kernel_obj.layer_param_names = (
        'weight', 'weight_scale', 'input_scale', 'input_zero_point', 'azp_adj'
    )
    scheme_obj = CompressedTensorsW8A8Int8.__new__(CompressedTensorsW8A8Int8)
    scheme_obj.strategy = 'channel'
    scheme_obj.is_static_input_scheme = False
    scheme_obj.input_symmetric = True
    scheme_obj.kernel = kernel_obj
    method_obj = CompressedTensorsLinearMethod.__new__(CompressedTensorsLinearMethod)

    wo_b = RowParallelLinear.__new__(RowParallelLinear)
    torch.nn.Module.__init__(wo_b)
    wo_b.bias = None
    wo_b.return_bias = False
    wo_b.skip_bias_add = False
    wo_b.input_is_parallel = True
    wo_b.tp_size = 1
    wo_b.tp_rank = 0
    wo_b.reduce_results = False
    wo_b.input_scale = None
    wo_b.input_zero_point = None
    wo_b.azp_adj = None
    wo_b.quant_method = method_obj
    wo_b.scheme = scheme_obj
    wo_b.weight = torch.zeros((8192, 16), dtype=torch.int8)
    wo_b.weight_scale = torch.ones((16, 1), dtype=torch.float32)

    owner = object.__new__(rocm.DeepseekV41ROCMAiterMLAAttention)
    torch.nn.Module.__init__(owner)
    owner.n_local_heads = 2
    owner.n_local_groups = 2
    owner.wo_a = NS(
        weight=torch.zeros((8192, 4), dtype=torch.int8),
        weight_scale=torch.ones((8192, 1)),
    )
    owner.wo_b = wo_b
    owner._wo_b_scale = None
    owner._hcu_grouped_int8 = NS(
        grouped_projection_quantized=lambda *a: (
            events.append('quantized')
            or (torch.zeros((2, 8192), dtype=torch.int8), torch.ones((2, 1)))
        ),
        grouped_projection=lambda *a: (
            events.append('grouped') or torch.zeros((2, 2, 4096), dtype=torch.bfloat16)
        ),
    )

    # Substitute the CPU test leaf without replacing the Python quantizer.
    def quantize(out, x, scales, azp):
        events.append('consumer_quant')
        out.copy_(x)
        scales.fill_(1)

    monkeypatch.setattr(torch.ops._C, 'dynamic_scaled_int8_quant', quantize, raising=False)
    monkeypatch.setattr(
        torch.ops, 'vllm',
        NS(int8_scaled_mm_func=lambda *a: (events.append('scaled_mm') or torch.zeros((2, 16), dtype=torch.bfloat16))),
    )
    x = torch.zeros((2, 2, 4), dtype=torch.bfloat16)
    return owner, x, events


@pytest.fixture
def humming_wo_b(wo_b_case):
    from hcu_vllm_das.adapter_api import adapter_module
    from hcu_vllm_das.dsv41.humming_projections import _Projection

    owner, x, events = wo_b_case
    layer = owner.wo_b
    hcu = adapter_module('dsv41_int8_linear').HcuDSV41Int8LinearMethod
    method = layer.quant_method = hcu.__new__(hcu)
    op = object.__new__(_Projection)
    op.name, op.layer, op.original = 'wo_b', layer, method.apply
    op.device = x.device
    op.pages = lambda: NS(complete_prompts=True, has_cached_prefix=False, transport_only=False)
    method.apply = op.apply
    return owner, x, events, op


@pytest.mark.parametrize('rows', [1, 48])
def test_humming_wo_b_keeps_decode_handoff(humming_wo_b, monkeypatch, rows):
    owner, x, events, _ = humming_wo_b
    codes = torch.zeros((rows, 8192), dtype=torch.int8)
    scales = torch.ones((rows, 1))

    def fused(*args):
        events.append('quantized')
        return codes, scales

    def scaled_mm(q, weight, sx, *args):
        assert q is codes and sx is scales
        events.append('scaled_mm')
        return torch.zeros((rows, 16), dtype=x.dtype)

    monkeypatch.setattr(owner._hcu_grouped_int8, 'grouped_projection_quantized', fused)
    monkeypatch.setattr(torch.ops.vllm, 'int8_scaled_mm_func', scaled_mm)
    x = x[:1].expand(rows, -1, -1).contiguous()
    assert grouped._int8_o_proj(owner, x, None).shape == (rows, 16)
    assert events == ['quantized', 'scaled_mm']


def test_humming_wo_b_preserves_unfused_fallback(humming_wo_b, monkeypatch):
    owner, x, events, _ = humming_wo_b
    monkeypatch.setattr(owner._hcu_grouped_int8, 'grouped_projection_quantized', lambda *a: None)
    assert grouped._int8_o_proj(owner, x, None).shape == (2, 16)
    assert events == ['grouped', 'consumer_quant', 'scaled_mm']


@pytest.mark.parametrize('rows,native', [(1023, True), (1024, False), (1536, False),
                                         (1537, True), (1792, True), (1793, False)])
def test_humming_wo_b_admission(humming_wo_b, rows, native):
    owner, x, _, op = humming_wo_b
    x = x[:1].expand(rows, -1, -1)
    assert grouped._can_bypass_wo_b(owner, owner.wo_b, x) is native
    op.pages = lambda: None
    assert grouped._can_bypass_wo_b(owner, owner.wo_b, x)


def test_humming_wo_b_rejects_unreviewed_overrides(humming_wo_b, monkeypatch):
    owner, x, _, op = humming_wo_b
    layer = owner.wo_b
    method = layer.quant_method
    assert grouped._can_bypass_wo_b(owner, layer, x)
    assert not consumer.native_channel_int8_consumer(layer, allow_hcu_linear=True)
    for obj, name, value in [
        (method, 'apply', lambda *a: None), (type(method), 'apply', lambda *a: None),
        (op, 'original', type(method).__new__(type(method)).apply),
        (op, 'name', 'gate_up'), (op, 'layer', object()), (type(op), '_run', lambda *a: None),
    ]:
        with monkeypatch.context() as mp:
            mp.setattr(obj, name, value)
            assert not grouped._can_bypass_wo_b(owner, layer, x)
    with monkeypatch.context() as mp:
        mp.setitem(vars(op), '_run', lambda *a: None)
        assert not grouped._can_bypass_wo_b(owner, layer, x)
    assert grouped._can_bypass_wo_b(owner, layer, x)
    layer.register_forward_hook(lambda *a: None)
    assert not grouped._can_bypass_wo_b(owner, layer, x)


@pytest.mark.parametrize('before_import', [False, True])
@pytest.mark.parametrize('decorated', [False, True])
def test_wo_b_preserves_class_override_across_import(wo_b_case, monkeypatch, before_import, decorated):
    owner, x, events = wo_b_case
    cls = type(owner.wo_b)
    forward = cls.forward

    def add_seven(layer, value):
        events.append('wrapper')
        return forward(layer, value) + 7

    assert grouped._can_bypass_wo_b(owner, owner.wo_b, x)
    monkeypatch.setattr(cls, 'forward', wraps(forward)(add_seven) if decorated else add_seven)
    module = grouped
    if before_import:
        module = _isolated_import(grouped)
        monkeypatch.setattr(module, 'active_prefill_pages', lambda: None)
    out = module._int8_o_proj(owner, x, None)
    assert torch.equal(out, torch.full_like(out, 7))
    assert events == ['grouped', 'wrapper', 'consumer_quant', 'scaled_mm']


@pytest.mark.parametrize('site', ['apply', 'scheme', 'kernel', 'params', 'call'])
def test_wo_b_preserves_consumer_override_before_import(wo_b_case, monkeypatch, site):
    owner, x, _ = wo_b_case
    layer = owner.wo_b
    cls, name = {
        'apply': (type(layer.quant_method), 'apply'),
        'scheme': (type(layer.scheme), 'apply_weights'),
        'kernel': (type(layer.scheme.kernel), 'apply_weights'),
        'params': (type(layer.scheme.kernel), '_get_layer_params'),
        'call': (torch.nn.Module, '_call_impl'),
    }[site]
    assert grouped._can_bypass_wo_b(owner, layer, x)
    monkeypatch.setattr(cls, name, lambda *a, **kw: None)
    probe = _isolated_import(consumer)
    monkeypatch.setattr(grouped, 'native_channel_int8_consumer', probe.native_channel_int8_consumer)
    monkeypatch.setattr(grouped, 'native_module_call', probe.native_module_call)
    assert not grouped._can_bypass_wo_b(owner, layer, x)


def test_wo_b_tracks_active_input_quantizer(wo_b_case, monkeypatch):
    from vllm.model_executor.kernels.linear.scaled_mm import triton as scaled_mm_triton

    owner, x, events = wo_b_case
    wo_b = owner.wo_b
    # An unrelated @wraps decorator must not be mistaken for the adapter's
    # registered LightOp wrapper, including after a graph has been compiled.
    def quant_route(value):
        if grouped._can_bypass_wo_b(owner, wo_b, value):
            return value + 1
        return value + 7

    check = torch.compile(quant_route, backend='eager', fullgraph=True)
    assert check(x)[0, 0, 0].item() == 1
    ops = scaled_mm_triton.ops
    native = ops.scaled_int8_quant

    @wraps(native)
    def rescaled(inp, *args, **kwargs):
        events.append('rescaled')
        return inp.to(torch.int8), torch.full((2, 1), 7.), None

    with monkeypatch.context() as mp:
        mp.setattr(ops, 'scaled_int8_quant', rescaled)
        mp.setattr(torch.ops.vllm, 'int8_scaled_mm_func', lambda q, w, sa, *a: sa)
        events.clear()
        assert torch.all(grouped._int8_o_proj(owner, x, None) == 7)
        assert events == ['grouped', 'rescaled']
        assert check(x)[0, 0, 0].item() == 7
    assert check(x)[0, 0, 0].item() == 1

    from hcu_adapter.bridges import vllm_input_quant_int8_lightop as bridge
    with monkeypatch.context() as mp:
        wrapped = bridge._wrap(native)
        mp.setattr(ops, 'scaled_int8_quant', wrapped)
        mp.setattr(bridge, '_BINDING', (ops, wrapped, native))
        assert grouped._can_bypass_wo_b(owner, wo_b, x)
        assert check(x)[0, 0, 0].item() == 1
        mp.setattr(ops, 'scaled_int8_quant', rescaled)
        assert not grouped._can_bypass_wo_b(owner, wo_b, x)
        assert check(x)[0, 0, 0].item() == 7


def test_compiled_wo_b_tracks_hook_registration(wo_b_case):
    owner, x, _ = wo_b_case
    wo_b = owner.wo_b

    def route(value):
        if grouped._can_bypass_wo_b(owner, wo_b, value):
            return value + 1
        return value + 7

    compiled_wo_b = torch.compile(route, backend='eager', fullgraph=True)
    assert compiled_wo_b(x)[0, 0, 0].item() == 1
    # Register hooks after tracing with empty dictionaries, then remove them.
    for register in (wo_b.register_forward_pre_hook, wo_b.register_forward_hook,
                     torch.nn.modules.module.register_module_forward_pre_hook,
                     torch.nn.modules.module.register_module_forward_hook):
        with register(lambda *args: None):
            assert compiled_wo_b(x)[0, 0, 0].item() == 7
        assert compiled_wo_b(x)[0, 0, 0].item() == 1


def test_wo_b_bypass_respects_global_hooks_and_consumer_identity(wo_b_case, monkeypatch):
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        CompressedTensorsW8A8Int8,
    )
    from vllm.models.deepseek_v41.amd import rocm

    owner, x, events = wo_b_case
    wo_b = owner.wo_b
    scheme_obj = wo_b.scheme
    kernel_obj = scheme_obj.kernel
    # 1. Clean state -> bypasses directly to quantized WO-A + int8_scaled_mm_func.
    out = grouped._int8_o_proj(owner, x, None)
    assert out.shape == (2, 16)
    assert events == ['quantized', 'scaled_mm']

    # The native kernel selects parameters by name even with unchanged methods.
    scales = []

    def record_scale(q, weight, sa, sb, *args):
        scales.append(sb[0, 0].item())
        return torch.zeros((2, 16), dtype=torch.bfloat16)

    with monkeypatch.context() as mp:
        mp.setattr(torch.ops.vllm, 'int8_scaled_mm_func', record_scale)
        wo_b.alt_weight_scale = torch.full_like(wo_b.weight_scale, 7.)
        names = list(kernel_obj.layer_param_names)
        mp.setattr(kernel_obj, 'layer_param_names', names)
        def route(value):
            if consumer.native_channel_int8_consumer(wo_b):
                return value + 1
            return value + 7

        compiled = torch.compile(route, backend='eager', fullgraph=True)
        value = torch.zeros(1)
        assert compiled(value).item() == 1
        grouped._int8_o_proj(owner, x, None)
        names[1] = 'alt_weight_scale'
        assert compiled(value).item() == 7
        assert not grouped._can_bypass_wo_b(owner, wo_b, x)
        grouped._int8_o_proj(owner, x, None)
        names[1] = 'weight_scale'
        assert compiled(value).item() == 1
        grouped._int8_o_proj(owner, x, None)
        assert scales == [1, 7, 1]
        assert events[-4:] == ['quantized', 'grouped', 'consumer_quant', 'quantized']
        mp.setitem(kernel_obj.__dict__, '_get_layer_params', lambda *a: None)
        assert not grouped._can_bypass_wo_b(owner, wo_b, x)

    # 2. Global forward hook -> must fall back through _wo_b_after_wo_a -> wo_b(...) so hook fires.
    events.clear()
    handle = torch.nn.modules.module.register_module_forward_hook(
        lambda mod, inp, output: events.append('global_fwd_hook') or (output + 1)
    )
    try:
        out = grouped._int8_o_proj(owner, x, None)
        assert torch.all(out == 1)
        assert events == ['grouped', 'consumer_quant', 'scaled_mm', 'global_fwd_hook']
    finally:
        handle.remove()

    # 3. Global forward pre-hook -> must fall back so pre-hook fires.
    events.clear()
    pre_handle = torch.nn.modules.module.register_module_forward_pre_hook(
        lambda mod, inp: events.append('global_pre_hook') or None
    )
    try:
        out = grouped._int8_o_proj(owner, x, None)
        assert torch.all(out == 0)
        assert events == ['grouped', 'global_pre_hook', 'consumer_quant', 'scaled_mm']
    finally:
        pre_handle.remove()

    # 4. Module hook on wo_b -> must fall back so module hook fires.
    events.clear()
    mod_handle = wo_b.register_forward_hook(
        lambda mod, inp, output: events.append('module_hook') or (output + 2)
    )
    try:
        out = grouped._int8_o_proj(owner, x, None)
        assert torch.all(out == 2)
        assert events == ['grouped', 'consumer_quant', 'scaled_mm', 'module_hook']
    finally:
        mod_handle.remove()

    # 5. Patched instance _wo_b_after_wo_a -> must fall back and execute custom consumer.
    events.clear()
    with monkeypatch.context() as mp:
        mp.setitem(owner.__dict__, '_wo_b_after_wo_a', lambda z: events.append('custom_consumer') or 'custom')
        assert grouped._int8_o_proj(owner, x, None) == 'custom'
        assert events == ['grouped', 'custom_consumer']

    # The native function can be bound to an attention or layer with different weights.
    other = object.__new__(type(owner))
    torch.nn.Module.__init__(other)
    other._wo_b_scale = None
    other.wo_b = RowParallelLinear.__new__(RowParallelLinear)
    torch.nn.Module.__init__(other.wo_b)
    other.wo_b.bias = None
    other.wo_b.return_bias = other.wo_b.skip_bias_add = False
    other.wo_b.input_is_parallel = True
    other.wo_b.tp_size = 1
    other.wo_b.tp_rank = 0
    other.wo_b.reduce_results = False
    other.wo_b.quant_method = NS(apply=lambda *a, **kw: events.append('other_layer') or 'other')
    for target, name, source in (
        (owner, '_wo_b_after_wo_a', other),
        (wo_b, 'forward', other.wo_b),
    ):
        events.clear()
        with monkeypatch.context() as mp:
            mp.setitem(target.__dict__, name, getattr(source, name))
            assert grouped._int8_o_proj(owner, x, None) == 'other'
            assert events == ['grouped', 'other_layer']

    # 6. Patched class DeepseekV41ROCMAiterMLAAttention._wo_b_after_wo_a -> must fall back.
    events.clear()
    with monkeypatch.context() as mp:
        mp.setattr(
            rocm.DeepseekV41ROCMAiterMLAAttention, '_wo_b_after_wo_a',
            lambda self, z: events.append('patched_class_consumer') or 'class_custom',
        )
        assert grouped._int8_o_proj(owner, x, None) == 'class_custom'
        assert events == ['grouped', 'patched_class_consumer']

    # 7. Patched quant_method.apply -> must fall back.
    events.clear()
    with monkeypatch.context() as mp:
        mp.setitem(wo_b.quant_method.__dict__, 'apply', lambda *a: events.append('custom_apply') or 'apply_custom')
        assert grouped._int8_o_proj(owner, x, None) == 'apply_custom'
        assert events == ['grouped', 'custom_apply']

    # An instance override must run even if the scheme has the expected type.
    events.clear()
    with monkeypatch.context() as mp:
        mp.setitem(scheme_obj.__dict__, 'apply_weights',
                   lambda *a, **kw: events.append('custom_scheme') or 'scheme_custom')
        assert grouped._int8_o_proj(owner, x, None) == 'scheme_custom'
        assert events == ['grouped', 'custom_scheme']

    # A bound method can have the expected function but a different receiver.
    with monkeypatch.context() as mp:
        other = CompressedTensorsW8A8Int8.__new__(CompressedTensorsW8A8Int8)
        mp.setitem(scheme_obj.__dict__, 'apply_weights', other.apply_weights)
        assert not grouped._can_bypass_wo_b(owner, wo_b, x)

    events.clear()
    with monkeypatch.context() as mp:
        mp.setattr(CompressedTensorsW8A8Int8, 'apply_weights',
                   lambda *a, **kw: events.append('class_scheme') or 'scheme_class')
        assert grouped._int8_o_proj(owner, x, None) == 'scheme_class'
        assert events == ['grouped', 'class_scheme']

    events.clear()
    with monkeypatch.context() as mp:
        mp.setitem(kernel_obj.__dict__, 'apply_weights',
                   lambda *a, **kw: events.append('custom_kernel') or 'kernel_custom')
        assert grouped._int8_o_proj(owner, x, None) == 'kernel_custom'
        assert events == ['grouped', 'custom_kernel']

    def route_wo_b(value):
        if grouped._can_bypass_wo_b(owner, wo_b, value):
            return value + 1
        return value + 7

    compiled_wo_b = torch.compile(route_wo_b, backend='eager', fullgraph=True)
    assert compiled_wo_b(x)[0, 0, 0].item() == 1

    # PyTorch runs these entry points before forward. Replacing one must
    # preserve its effective output even with a stock RowParallelLinear.forward.
    for attr in ('_call_impl', '_compiled_call_impl'):
        events.clear()
        with monkeypatch.context() as mp:
            mp.setitem(wo_b.__dict__, attr, lambda *args: events.append('wrapped') or 'wrapper')
            assert compiled_wo_b(x)[0, 0, 0].item() == 7
            assert grouped._int8_o_proj(owner, x, None) == 'wrapper'
            assert events == ['grouped', 'wrapped']
        assert compiled_wo_b(x)[0, 0, 0].item() == 1
    events.clear()
    with monkeypatch.context() as mp:
        mp.setattr(RowParallelLinear, '__call__', lambda *args: events.append('wrapped') or 'wrapper')
        assert grouped._int8_o_proj(owner, x, None) == 'wrapper'
        assert events == ['grouped', 'wrapped']

    # The shipped HCU method delegates its nonempty CT projection to the
    # parent class. A replacement of that class method must not be hidden.
    from hcu_vllm_das.adapter_api import adapter_module
    hcu = adapter_module('dsv41_int8_linear').HcuDSV41Int8LinearMethod
    with monkeypatch.context() as mp:
        mp.setattr(wo_b, 'quant_method', hcu.__new__(hcu))
        assert grouped._can_bypass_wo_b(owner, wo_b, x)
        assert compiled_wo_b(x)[0, 0, 0].item() == 1
        events.clear()
        with monkeypatch.context() as method_patch:
            method_patch.setattr(
                CompressedTensorsLinearMethod, 'apply',
                lambda *a, **kw: events.append('parent') or 'parent_output',
            )
            assert compiled_wo_b(x)[0, 0, 0].item() == 7
            assert grouped._int8_o_proj(owner, x, None) == 'parent_output'
            assert events == ['grouped', 'parent']
        assert grouped._can_bypass_wo_b(owner, wo_b, x)

    # Restoring the native methods permits the original fast path again.
    events.clear()
    assert grouped._int8_o_proj(owner, x, None).shape == (2, 16)
    assert events == ['quantized', 'scaled_mm']


@pytest.mark.parametrize('cls', [
    consumer.CompressedTensorsW8A8Int8, consumer.TritonInt8ScaledMMLinearKernel,
])
def test_compiled_wo_b_guard_tracks_instance_overrides(cls, monkeypatch):
    original = cls.apply_weights
    owner = cls.__new__(cls)
    other = cls.__new__(cls)

    def route(x):
        if consumer.original_method(owner, 'apply_weights', original):
            return x + 1
        return x + 2

    compiled = torch.compile(route, backend='eager', fullgraph=True)
    x = torch.zeros(1)
    torch.testing.assert_close(compiled(x), x + 1)
    with monkeypatch.context() as mp:
        mp.setitem(owner.__dict__, 'apply_weights', other.apply_weights)
        torch.testing.assert_close(compiled(x), x + 2)
    torch.testing.assert_close(compiled(x), x + 1)


def test_markov_bridge_requires_its_live_route_query(monkeypatch):
    device = torch.device('cuda:1')
    assert consumer.markov_scales_first(8, device) is False

    def bridge():
        raise AssertionError('querying the route must not launch a GEMM')

    def query(rows, target):
        assert rows == 8 and target == device
        return True

    bridge.__module__ = consumer._HCU_BRIDGE
    triton = consumer.scaled_mm_triton
    monkeypatch.setattr(consumer, '_reviewed_scaled_mm', lambda fn: fn is bridge)
    monkeypatch.setattr(triton, 'triton_scaled_mm', bridge)
    monkeypatch.setattr(triton, '_hcu_lightop_scaled_mm', (bridge, ()), raising=False)
    monkeypatch.setitem(bridge.__globals__, '_markov_uses_lt', query)
    assert consumer.markov_scales_first(8, device) is None  # Older adapter.
    bridge._hcu_markov_uses_lt = query
    assert consumer.markov_scales_first(8, device) is True
    bridge._hcu_markov_uses_lt = lambda *args: False
    assert consumer.markov_scales_first(8, device) is None


@pytest.mark.parametrize('route', [None, False, True])
def test_markov_fusion_follows_stream_route_before_draft_writes(monkeypatch, route):
    from hcu_vllm_das import dspark_greedy_admission as admission

    calls = []

    def select(rows, device):
        assert rows == 2 and device == base.device
        return route

    def fused(*args, out, **kwargs):
        calls.append(kwargs)
        out.fill_(3)

    monkeypatch.setattr(admission, 'markov_scales_first', select)
    monkeypatch.setattr(admission, '_int8_markov_kernel', lambda: NS(fused_int8_markov_greedy=fused))
    head = NS(markov_w1=NS(weight=torch.empty(1)),
              markov_w2=NS(weight=torch.empty(1, 1), weight_scale=torch.ones(1)))
    model = NS(model=NS(markov_head=head), _hcu_markov_int8_fused=True)
    spec = NS(input_buffers=NS(input_ids=torch.arange(2)), _anchor_idx=torch.arange(2),
              num_speculative_steps=1, draft_tokens=torch.full((3, 1), -1))
    base = torch.zeros((2, 129280), dtype=torch.bfloat16)
    assert admission._write_draft_tokens(model, spec, 2, base) is (route is not None)
    if route is None:
        assert not calls and spec.draft_tokens.eq(-1).all()
    else:
        assert calls == ([{'scales_first': True}] if route else [{}])
        assert spec.draft_tokens[:, 0].tolist() == [3, 3, -1]


@pytest.mark.parametrize('route', [None, False, True])
def test_markov_native_loop_projects_once_on_cold_and_warm_streams(monkeypatch, route):
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
    from hcu_vllm_das import dspark_greedy_admission as admission

    calls = []
    fused_calls = []
    base = torch.zeros((6, 129280), dtype=torch.bfloat16)
    base[:, 3] = 1

    def project(hidden):
        calls.append(tuple(hidden.shape))
        return base

    def fused(*args, out, **kwargs):
        fused_calls.append(kwargs)
        out.fill_(3)

    monkeypatch.setattr(admission, 'supported', lambda *args: True)
    monkeypatch.setattr(admission, 'markov_scales_first', lambda rows, device: route)
    monkeypatch.setattr(admission, '_int8_markov_kernel', lambda: NS(fused_int8_markov_greedy=fused))
    head = NS(markov_w1=NS(weight=torch.empty(1)),
              markov_w2=NS(weight=torch.empty(1, 1), weight_scale=torch.ones(1)))
    model = NS(model=NS(markov_head=head), _hcu_markov_int8_fused=True,
               compute_draft_logits=project, markov_embed=lambda ids: ids,
               markov_bias=lambda ids: torch.zeros((len(ids), 1), dtype=torch.bfloat16))
    model.sample_sequential = lambda *args: admission.sample_sequential(model, *args)
    indices = torch.arange(6)
    spec = NS(model=model, _draft_topk=None, num_speculative_steps=3, draft_tokens=torch.full((3, 3), -1),
              sample_indices=indices, sample_idx_mapping=indices // 3, sample_pos=indices % 3,
              input_buffers=NS(input_ids=torch.arange(2)), _anchor_idx=torch.arange(2),
              use_confidence_head=False, _sample_logits=lambda logits, *_: logits.argmax(-1))
    DSparkSpeculator._sample_sequential(spec, 2, torch.zeros((6, 5120), dtype=torch.bfloat16))
    assert calls == [(6, 5120)]
    assert len(fused_calls) == int(route is not None)
    assert spec.draft_tokens[:2].eq(3).all() and spec.draft_tokens[2].eq(-1).all()
