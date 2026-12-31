# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace

import pytest
import torch
from hcu_vllm_das.qwen4_dmtp import _fused_qk_rope_enabled, _resolve_fused_qk_rope


def _layer():
    return SimpleNamespace(
        _use_fp8_e5m2_attn=True,
        _fp8_attn_mod=object(),
        _q_len=4,
        zero_centered_qk_norm=True,
        layer_name="test",
    )


def test_qk_rope_opt_in(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_DMTP_FUSED_QK_ROPE", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert _resolve_fused_qk_rope(_layer(), 1) is None
    monkeypatch.setenv("VLLM_HCU_DMTP_FUSED_QK_ROPE", "1")
    assert _fused_qk_rope_enabled()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert _resolve_fused_qk_rope(_layer(), 1) is None


@pytest.mark.parametrize(
    "attr,value",
    [
        ("_use_fp8_e5m2_attn", False),
        ("_fp8_attn_mod", None),
        ("_q_len", 8),
        ("zero_centered_qk_norm", False),
    ],
)
def test_qk_rope_preserves_other_paths(monkeypatch, attr, value):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_DMTP_FUSED_QK_ROPE", "1")
    layer = _layer()
    assert _resolve_fused_qk_rope(layer, 2) is None
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda: SimpleNamespace(gcnArchName="gfx942"),
    )
    assert _resolve_fused_qk_rope(layer, 1) is None
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda: SimpleNamespace(gcnArchName="gfx936"),
    )
    setattr(layer, attr, value)
    assert _resolve_fused_qk_rope(layer, 1) is None


@pytest.mark.hcu
@pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="requires gfx936")
@pytest.mark.parametrize("rows", [1, 3])
@torch.inference_mode()
def test_qk_rope_graph_replay(monkeypatch, rows):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_DMTP_FUSED_QK_ROPE", "1")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with set_current_vllm_config(VllmConfig()), torch.cuda.stream(stream):
        n, dtype = 56, torch.bfloat16
        layer = _layer()
        layer.q_norm = GemmaRMSNorm(256, eps=1e-6).to("cuda", dtype)
        layer.k_norm = GemmaRMSNorm(256, eps=1e-6).to("cuda", dtype)
        layer.q_norm.weight.uniform_(-0.5, 0.5)
        layer.k_norm.weight.uniform_(-0.5, 0.5)
        layer.rotary_emb = MRotaryEmbedding(
            256, 64, 262144, 1e7, True, dtype, [11, 11, 10], True, positions_factor=1
        ).cuda()
        fuse = _resolve_fused_qk_rope(layer, 1)
        assert fuse is not None
        x = torch.randn((n, 5120), dtype=dtype, device="cuda")
        pos = torch.zeros((rows, 67), dtype=torch.long, device="cuda")[:, :n]
        if rows == 1:
            pos = pos[0]
        assert fuse(layer, x.float(), pos) is None
        assert fuse(layer, x, pos[..., :-1]) is None
        assert fuse(layer, x, pos) is not None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            q, k = fuse(layer, x, pos)
        for base in (0, 131072):
            pos.random_(base, base + 8192)
            x.normal_()
            saved = x.clone()
            graph.replay()
            assert torch.equal(saved, x)
            q0, k0, _ = x.split([4096, 512, 512], dim=-1)
            q0 = layer.q_norm(q0.view(n, 16, 256)).view(n, 4096)
            k0 = layer.k_norm(k0.view(n, 2, 256)).view(n, 512)
            q0, k0 = layer.rotary_emb(pos, q0, k0)
            for ref, out in ((q0, q), (k0, k)):
                assert out.is_contiguous() and out.dtype == dtype
                assert (ref.float() - out.float()).norm() <= ref.float().norm() * 0.003
