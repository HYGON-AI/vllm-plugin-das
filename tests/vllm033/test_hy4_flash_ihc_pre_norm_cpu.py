# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the GEMM fused iHC pre+RMSNorm path."""
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash import flash_ihc_backend as backend
from hcu_vllm_das.models.hy_v4_flash import ihc_pre_norm_gfx938 as fused
from hcu_vllm_das.models.hy_v4_flash.model import (
    HYV4FlashDecoderLayer,
    HYV4FlashModel,
)


def test_weight_pack_reconstructs_pre_and_post_with_hi_lo():
    torch.manual_seed(0)
    weight = torch.randn((8, 12288), dtype=torch.float32) * 0.02
    packed = fused.build_gemm_weight(weight)
    assert packed.shape == (12288, 32)
    assert packed.dtype == torch.bfloat16
    assert packed.is_contiguous()
    assert torch.count_nonzero(packed[:, 16:]) == 0
    pre = packed[:, 0:4].float() + packed[:, 8:12].float()
    post = packed[:, 4:8].float() + packed[:, 12:16].float()
    assert (pre - weight[0:4].t()).abs().max() < 1e-3
    assert (post - weight[4:8].t()).abs().max() < 1e-3


def test_weight_pack_rejects_wrong_shape_and_dtype():
    with pytest.raises(ValueError):
        fused.build_gemm_weight(torch.zeros((8, 4096), dtype=torch.float32))
    with pytest.raises(ValueError):
        fused.build_gemm_weight(torch.zeros((8, 12288), dtype=torch.bfloat16))


def test_zero_rows_returns_empty_without_cuda():
    x = torch.empty((0, 4, 3072), dtype=torch.bfloat16)
    weight = torch.zeros((8, 12288), dtype=torch.float32)
    scale = torch.ones((2,), dtype=torch.float32)
    base = torch.zeros((8,), dtype=torch.float32)
    norm_weight = torch.ones((3072,), dtype=torch.bfloat16)
    packed = torch.zeros((12288, 32), dtype=torch.bfloat16)
    out, post = fused.pre_norm(
        x, weight, scale, base, norm_weight, packed, 1.5, 1e-6, 1e-5, 1e-5
    )
    assert out.shape == (0, 3072) and out.dtype == torch.bfloat16
    assert post.shape == (0, 4) and post.dtype == torch.float32


def test_supported_is_false_on_cpu():
    x = torch.empty((4, 4, 3072), dtype=torch.bfloat16)
    weight = torch.zeros((8, 12288), dtype=torch.float32)
    scale = torch.ones((2,), dtype=torch.float32)
    base = torch.zeros((8,), dtype=torch.float32)
    norm_weight = torch.ones((3072,), dtype=torch.bfloat16)
    packed = torch.zeros((12288, 32), dtype=torch.bfloat16)
    assert not fused._supported(
        x, weight, scale, base, norm_weight, packed, 1.5, 1e-6, 1e-5, 1e-5
    )


def test_fake_impl_shapes_and_dtypes():
    x = torch.empty((7, 4, 3072), dtype=torch.bfloat16)
    out, post = backend._pre_norm_fake(
        x, None, None, None, None, None, 1.5, 1e-6, 1e-5, 1e-5
    )
    assert out.shape == (7, 3072) and out.dtype == torch.bfloat16
    assert post.shape == (7, 4) and post.dtype == torch.float32


def test_try_fused_pre_norm_requires_prepared_pre():
    x = torch.empty((4, 4, 3072), dtype=torch.bfloat16)
    norm = NS(weight=torch.ones((3072,), dtype=torch.bfloat16),
              variance_epsilon=1e-5)
    assert backend.try_fused_pre_norm(None, norm, x) is None
    hc_pre = NS(_fused_ok=False, hpc_op=None, hc_fn=NS(weight=torch.zeros((8, 12288))))
    assert backend.try_fused_pre_norm(hc_pre, norm, x) is None
    hc_pre._fused_ok = True
    hc_pre._fused_packed = torch.zeros((12288, 32), dtype=torch.bfloat16)
    assert backend.try_fused_pre_norm(hc_pre, norm, x) is None


def test_prepare_fused_weights_respects_env_and_cpu(monkeypatch):
    obj = backend._FlashHCPre.__new__(backend._FlashHCPre)
    torch.nn.Module.__init__(obj)
    obj.hc_fn = NS(weight=torch.zeros((8, 12288), dtype=torch.float32))
    obj.hpc_op = None
    monkeypatch.delenv("HCU_HY4_FLASH_FUSED_IHC_PRE_NORM", raising=False)
    assert obj.prepare_fused_weights() is False
    monkeypatch.setenv("HCU_HY4_FLASH_FUSED_IHC_PRE_NORM", "1")
    assert obj.prepare_fused_weights() is False
    assert "_fused_packed" not in obj._buffers


class Recorder:
    def __init__(self, name, log):
        self.name = name
        self.log = log

    def __call__(self, *args, **kwargs):
        self.log.append((self.name, args, kwargs))
        if self.name in ("input_layernorm", "post_attention_layernorm"):
            return args[0]
        return torch.full((2, 3072), 1.0, dtype=torch.bfloat16)


def make_layer(log):
    def hc_side(prefix):
        def prepare_input(x):
            log.append((f"{prefix}.prepare_input", (x,), {}))
            return x

        def pre(x):
            log.append((f"{prefix}.pre", (x,), {}))
            reduced = torch.full((2, 3072), 2.0, dtype=torch.bfloat16)
            gates = torch.ones((2, 4), dtype=torch.float32)
            return reduced, gates, x

        def post(x, residual, gates):
            log.append((f"{prefix}.post", (x, residual, gates), {}))
            return residual

        return NS(
            enable_ihc=True, hc_pre=NS(), prepare_input=prepare_input,
            pre=pre, post=post,
        )

    return NS(
        hc_attn_layer=hc_side("attn"),
        hc_mlp_layer=hc_side("mlp"),
        input_layernorm=Recorder("input_layernorm", log),
        post_attention_layernorm=Recorder("post_attention_layernorm", log),
        self_attn=Recorder("self_attn", log),
        mlp=Recorder("mlp", log),
    )


def test_decoder_forward_ihc_fallback_preserves_residual_and_order(monkeypatch):
    monkeypatch.setattr(backend, "try_fused_pre_norm", lambda *a: None)
    log = []
    layer = make_layer(log)
    hidden = torch.zeros((2, 4, 3072), dtype=torch.bfloat16)
    positions = torch.arange(2)
    out, residual = HYV4FlashDecoderLayer._forward_ihc(layer, positions, hidden)
    assert residual is None
    assert out is hidden
    names = [entry[0] for entry in log]
    assert names == [
        "attn.prepare_input", "attn.pre", "input_layernorm",
        "self_attn", "attn.post", "mlp.prepare_input", "mlp.pre",
        "post_attention_layernorm", "mlp", "mlp.post",
    ]
    attn_post = next(e for e in log if e[0] == "attn.post")
    assert attn_post[1][1] is hidden
    assert next(e for e in log if e[0] == "self_attn")[2]["positions"] is positions


def test_decoder_forward_ihc_uses_fused_result_and_skips_pre_and_norm(monkeypatch):
    log = []
    calls = []

    def fake_fused(hc_pre, norm, x):
        calls.append((hc_pre, norm, x))
        if len(calls) == 1:
            return torch.full((2, 3072), 3.0, dtype=torch.bfloat16), torch.full((2, 4), 0.5)
        return torch.full((2, 3072), 4.0, dtype=torch.bfloat16), torch.full((2, 4), 0.25)

    monkeypatch.setattr(backend, "try_fused_pre_norm", fake_fused)
    layer = make_layer(log)
    hidden = torch.zeros((2, 4, 3072), dtype=torch.bfloat16)
    out, residual = HYV4FlashDecoderLayer._forward_ihc(layer, torch.arange(2), hidden)
    assert residual is None
    assert out is hidden
    names = [entry[0] for entry in log]
    assert names == [
        "attn.prepare_input", "self_attn", "attn.post",
        "mlp.prepare_input", "mlp", "mlp.post",
    ]
    assert len(calls) == 2
    assert calls[0][1] is layer.input_layernorm
    assert calls[1][1] is layer.post_attention_layernorm
    attn_post = next(e for e in log if e[0] == "attn.post")
    assert attn_post[1][1] is hidden
    assert float(attn_post[1][2].max()) == 0.5
    mlp_post = next(e for e in log if e[0] == "mlp.post")
    assert float(mlp_post[1][2].max()) == 0.25
    attn_in = next(e for e in log if e[0] == "self_attn")[2]["hidden_states"]
    assert float(attn_in.max()) == 3.0
    mlp_in = next(e for e in log if e[0] == "mlp")[1][0]
    assert float(mlp_in.max()) == 4.0


def test_model_prepare_hook_calls_both_boundaries():
    calls = []
    pre = NS(prepare_fused_weights=lambda: calls.append("pre"))
    layer = NS(hc_attn_layer=NS(hc_pre=pre), hc_mlp_layer=NS(hc_pre=pre))
    model = NS(layers=[layer])
    HYV4FlashModel._prepare_fused_ihc_weights(model)
    assert calls == ["pre", "pre"]
    HYV4FlashModel._prepare_fused_ihc_weights(NS(layers=[NS()]))


def test_post_pre_norm_zero_rows_returns_empty_without_cuda():
    x = torch.empty((0, 3072), dtype=torch.bfloat16)
    residual = torch.empty((0, 4, 3072), dtype=torch.bfloat16)
    post = torch.empty((0, 4), dtype=torch.float32)
    weight = torch.zeros((8, 12288), dtype=torch.float32)
    scale = torch.ones((2,), dtype=torch.float32)
    base = torch.zeros((8,), dtype=torch.float32)
    norm_weight = torch.ones((3072,), dtype=torch.bfloat16)
    packed = torch.zeros((12288, 32), dtype=torch.bfloat16)
    new_residual, normed, new_post = fused.post_pre_norm(
        x, residual, post, weight, scale, base, norm_weight, packed,
        1.5, 1e-6, 1e-5, 1e-5,
    )
    assert new_residual.shape == (0, 4, 3072)
    assert normed.shape == (0, 3072) and normed.dtype == torch.bfloat16
    assert new_post.shape == (0, 4) and new_post.dtype == torch.float32


def test_supported_post_pre_is_false_on_cpu():
    x = torch.empty((4, 3072), dtype=torch.bfloat16)
    residual = torch.empty((4, 4, 3072), dtype=torch.bfloat16)
    post = torch.empty((4, 4), dtype=torch.float32)
    weight = torch.zeros((8, 12288), dtype=torch.float32)
    scale = torch.ones((2,), dtype=torch.float32)
    base = torch.zeros((8,), dtype=torch.float32)
    norm_weight = torch.ones((3072,), dtype=torch.bfloat16)
    packed = torch.zeros((12288, 32), dtype=torch.bfloat16)
    assert not fused._supported_post_pre(
        x, residual, post, weight, scale, base, norm_weight, packed)


def test_post_pre_fake_impl_shapes_and_dtypes():
    x = torch.empty((7, 3072), dtype=torch.bfloat16)
    residual = torch.empty((7, 4, 3072), dtype=torch.bfloat16)
    post = torch.empty((7, 4), dtype=torch.float32)
    new_residual, normed, new_post = backend._post_pre_norm_fake(
        x, residual, post, None, None, None, None, None, 1.5, 1e-6, 1e-5,
        1e-5,
    )
    assert new_residual.shape == (7, 4, 3072)
    assert normed.shape == (7, 3072) and normed.dtype == torch.bfloat16
    assert new_post.shape == (7, 4) and new_post.dtype == torch.float32


def test_try_fused_post_pre_norm_requires_prepared_pre():
    x = torch.empty((4, 3072), dtype=torch.bfloat16)
    residual = torch.empty((4, 4, 3072), dtype=torch.bfloat16)
    post = torch.empty((4, 4), dtype=torch.float32)
    norm = NS(weight=torch.ones((3072,), dtype=torch.bfloat16),
              variance_epsilon=1e-5)
    hc_post = NS(hpc_op=None)
    assert backend.try_fused_post_pre_norm(
        hc_post, None, norm, x, residual, post) is None
    hc_pre = NS(_fused_ok=False, hpc_op=None, hc_fn=NS(weight=torch.zeros((8, 12288))))
    assert backend.try_fused_post_pre_norm(
        hc_post, hc_pre, norm, x, residual, post) is None
    hc_pre._fused_ok = True
    hc_pre._fused_packed = torch.zeros((12288, 32), dtype=torch.bfloat16)
    assert backend.try_fused_post_pre_norm(
        hc_post, hc_pre, norm, x, residual, post) is None
    assert backend.try_fused_post_pre_norm(
        NS(hpc_op=object()), hc_pre, norm, x, residual, post) is None


def test_decoder_forward_ihc_uses_fused_post_pre(monkeypatch):
    log = []
    post_pre_calls = []

    def fake_pre_norm(hc_pre, norm, x):
        return (torch.full((2, 3072), 3.0, dtype=torch.bfloat16),
                torch.full((2, 4), 0.5))

    def fake_post_pre(hc_post, hc_pre, norm, x, residual, post):
        post_pre_calls.append((hc_post, hc_pre, norm, x, residual, post))
        return (torch.full_like(residual, 7.0),
                torch.full((2, 3072), 4.0, dtype=torch.bfloat16),
                torch.full((2, 4), 0.25))

    monkeypatch.setattr(backend, "try_fused_pre_norm", fake_pre_norm)
    monkeypatch.setattr(backend, "try_fused_post_pre_norm", fake_post_pre)
    layer = make_layer(log)
    layer.hc_attn_layer.hc_post = NS(hpc_op=None)
    layer.hc_mlp_layer.hc_pre = NS()
    hidden = torch.zeros((2, 4, 3072), dtype=torch.bfloat16)
    out, residual = HYV4FlashDecoderLayer._forward_ihc(
        layer, torch.arange(2), hidden)
    assert residual is None
    assert len(post_pre_calls) == 1
    assert post_pre_calls[0][0] is layer.hc_attn_layer.hc_post
    assert post_pre_calls[0][1] is layer.hc_mlp_layer.hc_pre
    assert post_pre_calls[0][2] is layer.post_attention_layernorm
    assert float(post_pre_calls[0][4].max()) == 0.0
    assert float(post_pre_calls[0][5].max()) == 0.5
    names = [entry[0] for entry in log]
    assert names == [
        "attn.prepare_input", "self_attn", "mlp", "mlp.post",
    ]
    mlp_in = next(e for e in log if e[0] == "mlp")[1][0]
    assert float(mlp_in.max()) == 4.0
    mlp_post = next(e for e in log if e[0] == "mlp.post")
    assert float(mlp_post[1][1].max()) == 7.0
    assert float(mlp_post[1][2].max()) == 0.25
