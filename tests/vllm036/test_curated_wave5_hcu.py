# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Real HCU device tests (numerical parity + changed-input HIP Graph replay)
for Wave 5 curated optimizations on gfx936 and gfx938."""

from __future__ import annotations

import os
import pytest
import torch
import torch.nn.functional as F

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        os.environ.get("VLLM036_HCU_TEST") != "1" or not torch.cuda.is_available(),
        reason="Set VLLM036_HCU_TEST=1 on an idle HCU device to run live tests",
    ),
]


def _arch() -> str:
    props = torch.cuda.get_device_properties(0)
    return getattr(props, "gcnArchName", "").split(":")[0]


def _bootstrap() -> None:
    if os.environ.get("VLLM_PLUGINS") == "__disabled__":
        os.environ.pop("VLLM_PLUGINS", None)
    from vllm.plugins import load_general_plugins

    load_general_plugins()


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()


@pytest.mark.hcu
@pytest.mark.gfx938
@pytest.mark.parametrize(
    ("m", "h", "k", "n"),
    [
        (1000, 16, 512, 128),  # Non-128-multiple tail, DeepSeek TP8
        (2048, 32, 512, 128),  # DeepSeek TP4
        (2048, 64, 512, 256),  # GLM-5 / GLM-5.4 PCP
        (1536, 48, 512, 128),  # Non-power-of-two head count swizzle
    ],
)
def test_mla_value_bmm_parity_and_graph_replay(
    m: int, h: int, k: int, n: int
) -> None:
    _bootstrap()
    from vllm.model_executor.layers.attention import mla_attention as ma
    from hcu_vllm_das import mla_value_bmm as mod

    assert getattr(ma.MLAAttention._v_up_proj, "_hcu_mla_value_bmm", False)
    if _arch() != "gfx938":
        pytest.skip("Token-major MLA value BMM targets gfx938")

    device = "cuda:0"
    torch.manual_seed(17)
    xa = torch.randn((m, h, k), device=device, dtype=torch.bfloat16) * 0.25
    xb = torch.randn((m, h, k), device=device, dtype=torch.bfloat16) * 0.35 - 0.1
    w = torch.randn((h, k, n), device=device, dtype=torch.bfloat16) * 0.25

    out = torch.empty((m, h, n), device=device, dtype=torch.bfloat16)
    ref = torch.empty_like(out)
    assert mod.can_use_mla_value_bmm(xa, w, out)
    mod.mla_value_bmm(xa, w, out)
    torch.bmm(xa.transpose(0, 1), w, out=ref.transpose(0, 1))
    assert _cos(out, ref) > 0.99999
    assert (out.float() - ref.float()).abs().max().item() < 0.05

    # Changed-input HIP Graph replay through the hooked MLAAttention._v_up_proj
    lora_calls = []
    stub = object.__new__(ma.MLAAttention)
    stub.num_heads = h
    stub.kv_lora_rank = k
    stub.v_head_dim = n
    stub.W_UV = w
    stub.is_aiter_triton_fp4_bmm_enabled = False
    stub.is_aiter_triton_fp8_bmm_enabled = False
    stub.is_aiter_triton_bf16_bmm_enabled = False
    stub.is_amx_bmm_enabled = False
    stub._apply_lora_projection = lambda li, o3, is_query=False: lora_calls.append(is_query)

    buf_x = xa.clone()
    buf_o = torch.empty_like(out)
    for _ in range(3):
        stub._v_up_proj(buf_x, buf_o)
    torch.cuda.synchronize()
    assert len(lora_calls) == 3

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        stub._v_up_proj(buf_x, buf_o)

    buf_x.copy_(xb)
    g.replay()
    torch.cuda.synchronize()

    ref_b = torch.empty_like(out)
    torch.bmm(xb.transpose(0, 1), w, out=ref_b.transpose(0, 1))
    assert not torch.equal(buf_o, out)
    assert _cos(buf_o, ref_b) > 0.99999


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1, 256, 5120),
        (16, 512, 5120),
        (32, 1024, 5120),
        (16, 2048, 5120),
    ],
)
def test_bf16_fp32_mmac_compressor_parity_and_graph_replay(
    m: int, n: int, k: int
) -> None:
    _bootstrap()
    from hcu_vllm_das.dsv41 import bf16_fp32_mmac as mmac
    from hcu_vllm_das.dsv41 import compressor_gemm as cg

    device = "cuda:0"
    torch.manual_seed(31)
    xa = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.2
    xb = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.3 + 0.05
    w = torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.2

    assert mmac.supported(xa, w)
    ya = cg.compressor_kv_score_mm(xa, w)
    assert cg.get_last_backend() == "mmac"
    ref_a = torch.mm(xa, w.T, out_dtype=torch.float32)
    assert _cos(ya, ref_a) > 0.999999
    assert (ya - ref_a).abs().max().item() < 1e-3

    # Warmed MMAC captures and replays cleanly in a HIP Graph with changed input
    buf_x = xa.clone()
    buf_y = torch.empty_like(ya)
    for _ in range(3):
        buf_y.copy_(cg.compressor_kv_score_mm(buf_x, w))
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        buf_y.copy_(cg.compressor_kv_score_mm(buf_x, w))

    buf_x.copy_(xb)
    g.replay()
    torch.cuda.synchronize()

    ref_b = torch.mm(xb, w.T, out_dtype=torch.float32)
    assert not torch.equal(buf_y, ya)
    assert _cos(buf_y, ref_b) > 0.999999
    assert (buf_y - ref_b).abs().max().item() < 1e-3
