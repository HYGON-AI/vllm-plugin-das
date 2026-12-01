# SPDX-License-Identifier: Apache-2.0
"""CPU routing checks for optional packaged DSV4.1 INT8 projections."""
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das import w4a8_projections as routes
from hcu_vllm_das.quantization import v41_int8_projections as grouped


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
