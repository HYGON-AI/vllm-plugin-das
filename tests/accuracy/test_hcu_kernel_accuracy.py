# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Numerical reference checks that execute real HCU extension kernels."""

from __future__ import annotations

import __future__
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as functional


pytestmark = pytest.mark.hcu

_REPOSITORY = Path(__file__).resolve().parents[2]


def _deepseek_v4_fused_insert_method() -> Any:
    """Compile the production wrapper method without importing its vLLM graph."""
    source_path = (
        _REPOSITORY
        / "vllm_hcu/model_executor/layers/deepseek_v4_attention.py"
    )
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    wrapper = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "DeepseekV4MultiHeadLatentAttentionWrapper"
    )
    method = next(
        node
        for node in wrapper.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_fused_qnorm_rope_kv_insert"
    )
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace: dict[str, Any] = {
        "cast": lambda _type, value: value,
        "torch": torch,
    }
    exec(
        compile(
            module,
            str(source_path),
            "exec",
            __future__.annotations.compiler_flag,
        ),
        namespace,
    )
    return namespace[method.name]


def _deepseek_v4_cache_gather() -> Any:
    """Load the cache decoder without its vLLM-version-sensitive package init."""
    source_path = (
        _REPOSITORY
        / "vllm_hcu/v1/attention/ops/deepseek_v4_ops/cache_utils.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_hcu_test_deepseek_v4_cache_utils", source_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.dequantize_and_gather_k_cache


def _hcu_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("a live HCU/ROCm device is required")
    properties = torch.cuda.get_device_properties(0)
    if not hasattr(properties, "gcnArchName"):
        pytest.skip("the active torch device is not an HCU/ROCm device")
    return torch.device("cuda", 0)


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize(
    ("query_len", "causal"),
    [(8, True), (7, False)],
    ids=["target-verification", "dspark-drafter"],
)
def test_hcu_qwen3_dspark_vendor_kernel_replays_in_cuda_graph(
    query_len: int,
    causal: bool,
    layout: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check DSpark's causal/noncausal semantics independently of vendor PA."""
    from vllm_hcu.v1.attention.backends import fa_utils

    monkeypatch.setattr(fa_utils, "get_kv_cache_layout", lambda: layout)
    hcu_varlen = fa_utils.flash_attn_varlen_func

    device = _hcu_device()
    torch.manual_seed(42)
    batch_size, q_heads, kv_heads, head_dim = 2, 16, 4, 128
    q = torch.randn(
        (batch_size * query_len, q_heads, head_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    shape = (64, kv_heads, head_dim) if layout == "NHD" else (kv_heads, 64, head_dim)
    kv = torch.randn((4, 2, *shape), device=device, dtype=torch.bfloat16)
    logical = kv if layout == "NHD" else kv.transpose(2, 3)
    k, v = logical.unbind(1)
    cu_seqlens_q = torch.arange(
        0,
        (batch_size + 1) * query_len,
        query_len,
        device=device,
        dtype=torch.int32,
    )
    seqused_k = torch.tensor([query_len, 128], device=device, dtype=torch.int32)
    block_table = torch.tensor([[0, 1], [2, 3]], device=device, dtype=torch.int32)
    scalar_descales = tuple(
        torch.tensor(1.0, device=device, dtype=torch.float32)
        for _ in range(3)
    )
    descales = tuple(scale.expand(batch_size, kv_heads) for scale in scalar_descales)
    common = {
        "q": q,
        "k": k,
        "v": v,
        "cu_seqlens_q": cu_seqlens_q,
        "max_seqlen_q": query_len,
        "seqused_k": seqused_k,
        "max_seqlen_k": 128,
        "softmax_scale": head_dim**-0.5,
        "causal": causal,
        "window_size": (-1, -1),
        "block_table": block_table,
        "q_descale": descales[0],
        "k_descale": descales[1],
        "v_descale": descales[2],
    }

    def reference() -> torch.Tensor:
        # Native direct PA on this runtime ignores causal=False. Comparing
        # against it would reject the correct noncausal strided-prefix path.
        # Gather logical pages and apply GQA/masking explicitly in FP32.
        outputs = []
        for batch in range(batch_size):
            length = int(seqused_k[batch])
            pages = block_table[batch, : (length + 63) // 64].long()
            key = k.index_select(0, pages).flatten(0, 1)[:length].float()
            value = v.index_select(0, pages).flatten(0, 1)[:length].float()
            key = key.repeat_interleave(q_heads // kv_heads, dim=1)
            value = value.repeat_interleave(q_heads // kv_heads, dim=1)
            query = q[batch * query_len : (batch + 1) * query_len].float()
            scores = torch.einsum("qhd,khd->hqk", query, key) * head_dim**-0.5
            if causal:
                positions = torch.arange(length, device=device)[None, :]
                end = length - query_len + torch.arange(query_len, device=device)[:, None]
                scores.masked_fill_((positions > end)[None], float("-inf"))
            outputs.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), value))
        return torch.cat(outputs)

    backing = torch.full((*q.shape[:-1], head_dim * 2), -7, device=device, dtype=q.dtype)
    actual_out = backing[..., ::2]
    assert hcu_varlen(out=actual_out, **common) is actual_out
    torch.testing.assert_close(actual_out.float(), reference(), rtol=1e-2, atol=1e-2)
    for _ in range(3):
        hcu_varlen(out=actual_out, **common)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        hcu_varlen(out=actual_out, **common)

    q.neg_()
    v.add_(0.125)
    block_table.copy_(block_table.flip(1))
    seqused_k[0] = query_len + 3
    actual_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    assert not torch.isnan(actual_out).any().item()
    torch.testing.assert_close(actual_out.float(), reference(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(backing[..., 1::2], torch.full_like(actual_out, -7))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("query_len", [1, 3])
@pytest.mark.parametrize("softcap", [0.0, 2.0])
def test_hcu_d256_strided_decode_matches_reference_and_graph(
    monkeypatch, dtype, layout, query_len, softcap,
):
    from vllm_hcu.v1.attention.backends import fa_utils

    device = _hcu_device()
    monkeypatch.setattr(fa_utils, "get_kv_cache_layout", lambda: layout)
    torch.manual_seed(543)
    physical = torch.randn(
        (4, 2, 64, 2, 256) if layout == "NHD" else (4, 2, 2, 64, 256),
        device=device, dtype=dtype,
    )
    key, value = (physical if layout == "NHD" else physical.transpose(2, 3)).unbind(1)
    query = torch.randn(2 * query_len, 4, 512, device=device, dtype=dtype)[..., ::2]
    backing = torch.full_like(query, -7).repeat_interleave(2, dim=-1)
    output = backing[..., ::2]
    cu = torch.tensor([0, query_len, 2 * query_len], device=device, dtype=torch.int32)
    seq = torch.tensor([65, 81], device=device, dtype=torch.int32)
    table = torch.tensor([[0, 1], [2, 3]], device=device, dtype=torch.int32)
    window = (7, 0) if softcap else (-1, -1)

    def reference():
        results = []
        for batch, length in enumerate((65, 81)):
            k = key[2 * batch:2 * batch + 2].reshape(128, 2, 256)[:length]
            v = value[2 * batch:2 * batch + 2].reshape(128, 2, 256)[:length]
            k = k.repeat_interleave(2, dim=1).float()
            v = v.repeat_interleave(2, dim=1).float()
            q = query[batch * query_len:(batch + 1) * query_len].float()
            scores = torch.einsum("thd,shd->hts", q, k) / 16
            if softcap:
                scores = softcap * torch.tanh(scores / softcap)
            positions = torch.arange(length, device=device)[None, :]
            end = length - query_len + torch.arange(query_len, device=device)[:, None]
            mask = positions <= end
            if window[0] >= 0:
                mask &= positions >= end - window[0]
            scores.masked_fill_(~mask[None], float("-inf"))
            results.append(torch.einsum("hts,shd->thd", scores.softmax(-1), v))
        return torch.cat(results)

    def run():
        return fa_utils.varlen_fwd_unified(
            q=query, k=key, v=value, out=output, cu_seqlens_q=cu,
            seqused_k=seq, block_table=table, max_seqlen_q=query_len,
            max_seqlen_k=81, causal=True, window_size=window, softcap=softcap,
        )

    assert run() is output
    torch.testing.assert_close(output.float(), reference(), atol=0.015, rtol=0.03)
    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    query.mul_(0.5)
    value.add_(0.25)
    graph.replay()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(output.float(), reference(), atol=0.015, rtol=0.03)
    torch.testing.assert_close(backing[..., 1::2], torch.full_like(output, -7))


def test_concat_and_cache_mla_e5m2_matches_reference_and_graph() -> None:
    device = _hcu_device()
    import vllm_hcu.hcu_ops  # noqa: F401

    generator = torch.Generator(device=device).manual_seed(20260927)
    kv_c = torch.randn(
        (3, 512), generator=generator, device=device, dtype=torch.bfloat16
    )
    k_pe = torch.randn(
        (3, 64), generator=generator, device=device, dtype=torch.bfloat16
    )
    kv_cache = torch.zeros(
        (2, 64, 576), device=device, dtype=torch.float8_e5m2
    )
    slot_mapping = torch.tensor([0, 65, -1], device=device, dtype=torch.int64)
    scale = torch.ones(1, device=device, dtype=torch.float32)

    for _ in range(2):
        torch.ops.hcu_ops.concat_and_cache_mla(
            kv_c,
            k_pe,
            kv_cache,
            slot_mapping,
            "fp8_e5m2",
            scale,
        )
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.hcu_ops.concat_and_cache_mla(
            kv_c,
            k_pe,
            kv_cache,
            slot_mapping,
            "fp8_e5m2",
            scale,
        )
    graph.replay()
    torch.cuda.synchronize(device)

    expected = torch.cat((kv_c, k_pe), dim=1).to(torch.float8_e5m2)
    torch.testing.assert_close(kv_cache[0, 0].float(), expected[0].float())
    torch.testing.assert_close(kv_cache[1, 1].float(), expected[1].float())
    assert kv_cache[0, 1].float().abs().max().item() == 0


def test_lightop_e5m2_mla_cache_gather_matches_reference_and_graph() -> None:
    from lightop import gather_and_maybe_dequant_cache

    device = _hcu_device()
    head_dim = 576
    src_cache = (
        torch.arange(
            4 * 64 * head_dim,
            device=device,
            dtype=torch.float32,
        )
        .reshape(4, 64, head_dim)
        .remainder(17)
        .sub(8)
        .to(torch.float8_e5m2)
    )
    dst = torch.empty((4, head_dim), device=device, dtype=torch.bfloat16)
    block_table = torch.tensor(
        [[0, 1], [2, 3]], device=device, dtype=torch.int32
    )
    cu_seq_lens = torch.tensor([0, 2, 4], device=device, dtype=torch.int32)
    token_to_seq = torch.tensor([0, 0, 1, 1], device=device, dtype=torch.int32)
    seq_starts = torch.tensor([3, 65], device=device, dtype=torch.int32)
    scale = torch.tensor([0.5], device=device, dtype=torch.float32)
    args = (
        src_cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        4,
        "fp8_e5m2",
        scale,
        seq_starts,
    )

    for _ in range(2):
        gather_and_maybe_dequant_cache(*args)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gather_and_maybe_dequant_cache(*args)
    graph.replay()
    torch.cuda.synchronize(device)

    expected = torch.stack(
        (
            src_cache[0, 3],
            src_cache[0, 4],
            src_cache[3, 1],
            src_cache[3, 2],
        )
    ).float().mul(0.5).to(torch.bfloat16)
    torch.testing.assert_close(dst.float(), expected.float())


@pytest.mark.parametrize("shape", [(1, 256), (17, 256), (4, 1024)])
def test_lightop_silu_and_mul_matches_float32_reference(
    shape: tuple[int, int],
) -> None:
    device = _hcu_device()
    try:
        from lightop.activation import silu_and_mul_opt
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"lightop silu_and_mul kernel is unavailable: {exc}")

    generator = torch.Generator(device=device).manual_seed(20250724)
    value = torch.randn(
        shape,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    actual = torch.empty(
        (shape[0], shape[1] // 2),
        device=device,
        dtype=value.dtype,
    )
    silu_and_mul_opt(actual, value)
    left, right = value.float().chunk(2, dim=-1)
    reference = functional.silu(left) * right

    torch.testing.assert_close(
        actual.float(),
        reference,
        rtol=3e-2,
        atol=3e-2,
    )


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        ((1, 256), torch.bfloat16),
        ((11, 256), torch.bfloat16),
        ((3, 1024), torch.float16),
        ((2, 4096), torch.bfloat16),
    ],
)
def test_lightop_fused_add_rms_norm_matches_float32_reference(
    shape: tuple[int, int],
    dtype: torch.dtype,
) -> None:
    device = _hcu_device()
    try:
        from lightop.norm import fused_add_rms_norm
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"lightop fused_add_rms_norm kernel is unavailable: {exc}")

    generator = torch.Generator(device=device).manual_seed(1219304)
    value = torch.randn(
        shape,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    residual = torch.randn(
        shape,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    weight = torch.randn(
        shape[-1],
        generator=generator,
        device=device,
        dtype=dtype,
    )
    original_value = value.float().clone()
    original_residual = residual.float().clone()
    epsilon = 1e-6
    summed = original_value + original_residual
    reference = (
        summed
        * torch.rsqrt(summed.square().mean(dim=-1, keepdim=True) + epsilon)
        * weight.float()
    )

    fused_add_rms_norm(value, residual, weight, epsilon)

    torch.testing.assert_close(
        value.float(),
        reference,
        rtol=4e-2,
        atol=4e-2,
    )
    torch.testing.assert_close(
        residual.float(),
        summed,
        rtol=2e-2,
        atol=2e-2,
    )


@pytest.mark.parametrize(
    ("shape", "valid_tokens"),
    [
        ((1, 7, 64), (7,)),
        ((4, 19, 127), (19, 11, 3, 0)),
        ((8, 33, 256), (33, 29, 23, 17, 11, 5, 1, 0)),
    ],
)
def test_hcu_expert_int8_quant_dequant_error_is_bounded(
    shape: tuple[int, int, int],
    valid_tokens: tuple[int, ...],
) -> None:
    device = _hcu_device()
    from vllm_hcu.model_executor.layers.fused_moe.int8_quant_runtime import (
        per_token_quant_int8,
    )

    generator = torch.Generator(device=device).manual_seed(136597310)
    value = torch.randn(
        shape,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    counts = torch.tensor(valid_tokens, device=device, dtype=torch.int32)

    quantized, scales = per_token_quant_int8(value, counts)

    for expert, valid in enumerate(counts.tolist()):
        if valid == 0:
            continue
        source = value[expert, :valid].float()
        expected_scale = (
            source.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 127.0
        )
        dequantized = quantized[expert, :valid].float() * scales[expert, :valid]
        error = (dequantized - source).abs()
        assert torch.all(error <= expected_scale / 2 + 2e-2)
        torch.testing.assert_close(
            scales[expert, :valid],
            expected_scale,
            rtol=2e-2,
            atol=2e-3,
        )


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        ((1, 128), torch.bfloat16),
        ((13, 256), torch.bfloat16),
        ((4, 1024), torch.float16),
        ((2, 4096), torch.bfloat16),
    ],
)
def test_lightop_rms_norm_matches_float32_reference(
    shape: tuple[int, int],
    dtype: torch.dtype,
) -> None:
    device = _hcu_device()
    try:
        from lightop.norm import rmsnorm_forward_autograd
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"lightop RMSNorm kernel is unavailable: {exc}")

    generator = torch.Generator(device=device).manual_seed(20250725)
    value = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    weight = torch.randn(
        shape[-1],
        generator=generator,
        device=device,
        dtype=dtype,
    )
    epsilon = 1e-6
    reference = (
        value.float()
        * torch.rsqrt(value.float().square().mean(dim=-1, keepdim=True) + epsilon)
        * weight.float()
    )

    actual = rmsnorm_forward_autograd(value, weight, epsilon, False)

    torch.testing.assert_close(
        actual.float(),
        reference,
        rtol=4e-2,
        atol=4e-2,
    )


@pytest.mark.parametrize("shape", [(3, 256), (2, 2048)])
def test_lightop_gemma_rms_norm_matches_float32_reference(
    shape: tuple[int, int],
) -> None:
    device = _hcu_device()
    try:
        from lightop.norm import gemma_rmsnorm
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"lightop Gemma RMSNorm kernel is unavailable: {exc}")

    generator = torch.Generator(device=device).manual_seed(20250726)
    value = torch.randn(
        shape,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    weight = torch.randn(
        shape[-1],
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    epsilon = 1e-6
    actual = torch.empty_like(value)
    gemma_rmsnorm(value, weight, epsilon, out=actual)
    normalized = value.float() * torch.rsqrt(
        value.float().square().mean(dim=-1, keepdim=True) + epsilon
    )
    reference = normalized * (1.0 + weight.float())

    torch.testing.assert_close(
        actual.float(),
        reference,
        rtol=4e-2,
        atol=4e-2,
    )


@pytest.mark.parametrize("shape", [(1, 256), (9, 512), (3, 2048)])
def test_lightop_fused_silu_quant_has_bounded_dequant_error(
    shape: tuple[int, int],
) -> None:
    device = _hcu_device()
    try:
        from lightop.activation import fuse_silu_mul_per_token_quant
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"lightop fused SiluAndMul quant kernel is unavailable: {exc}")

    generator = torch.Generator(device=device).manual_seed(20250727)
    value = torch.randn(
        shape,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    output = torch.empty(
        (shape[0], shape[1] // 2),
        device=device,
        dtype=torch.int8,
    )
    scales = torch.empty((shape[0], 1), device=device, dtype=torch.float32)
    fuse_silu_mul_per_token_quant(value, output=output, scales=scales)
    left, right = value.float().chunk(2, dim=-1)
    reference = functional.silu(left) * right
    expected_scale = (
        reference.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 127.0
    )
    dequantized = output.float() * scales

    torch.testing.assert_close(
        scales,
        expected_scale,
        rtol=2e-2,
        atol=2e-3,
    )
    assert torch.all(
        (dequantized - reference).abs() <= expected_scale / 2 + 3e-2
    )


@pytest.mark.parametrize("shape", [(5, 256), (2, 1024)])
def test_lightop_fused_rms_quant_has_bounded_dequant_error(
    shape: tuple[int, int],
) -> None:
    device = _hcu_device()
    try:
        from lightop.norm import rms_norm_dynamic_per_token_quant
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"lightop fused RMS quant kernel is unavailable: {exc}")

    generator = torch.Generator(device=device).manual_seed(20250728)
    value = torch.randn(
        shape,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    weight = torch.randn(
        shape[-1],
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    original_value = value.float().clone()
    epsilon = 1e-6
    output, scales = rms_norm_dynamic_per_token_quant(
        value,
        weight,
        epsilon,
        torch.int8,
        residual=None,
        update_input=True,
    )
    reference = (
        original_value
        * torch.rsqrt(original_value.square().mean(dim=-1, keepdim=True) + epsilon)
        * weight.float()
    )
    expected_scale = (
        reference.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 127.0
    )
    dequantized = output.float() * scales

    assert torch.all(torch.isfinite(scales))
    assert torch.all(scales > 0)
    tolerance = torch.maximum(scales, expected_scale) / 2 + 4e-2
    assert torch.all(
        (dequantized - reference).abs() <= tolerance
    )


@pytest.mark.parametrize("shape", [(3, 256), (2, 1024)])
def test_lightop_per_token_fp8_quant_matches_dequant_reference(
    shape: tuple[int, int],
) -> None:
    device = _hcu_device()
    try:
        from lightop.quant import per_token_quant_fp8
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"lightop per-token FP8 kernel is unavailable: {exc}")
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is None:
        fp8_dtype = getattr(torch, "float8_e5m2", None)
    if fp8_dtype is None:
        pytest.skip("torch float8_e4m3fn/float8_e5m2 is unavailable")

    generator = torch.Generator(device=device).manual_seed(20250729)
    value = torch.randn(
        shape,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    output = torch.empty_like(value, dtype=fp8_dtype)
    scales = torch.empty((shape[0], 1), device=device, dtype=torch.float32)
    per_token_quant_fp8(
        value,
        dtype=fp8_dtype,
        out_q=output,
        out_scale=scales,
    )
    dequantized = output.float() * scales

    torch.testing.assert_close(
        dequantized,
        value.float(),
        rtol=1.2e-1,
        atol=1.2e-1,
    )


def test_lightop_moe_align_out_kernel_produces_valid_expert_blocks() -> None:
    device = _hcu_device()
    try:
        from lightop.moe import moe_align_block_size_out
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"lightop MoE align kernel is unavailable: {exc}")

    topk_ids = torch.tensor(
        [[0, 1], [1, 2], [3, 0], [2, 3]],
        device=device,
        dtype=torch.int32,
    )
    num_experts = 4
    block_size = 4
    max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
    sorted_ids = torch.full(
        (max_num_tokens_padded,),
        topk_ids.numel(),
        device=device,
        dtype=torch.int32,
    )
    expert_ids = torch.empty(
        ((max_num_tokens_padded + block_size - 1) // block_size,),
        device=device,
        dtype=torch.int32,
    )
    num_tokens_post_pad = torch.empty((1,), device=device, dtype=torch.int32)

    moe_align_block_size_out(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        None,
        None,
        None,
        is_ep=False,
        is_fuse_fill=False,
    )
    torch.cuda.synchronize(device)

    valid_count = int(num_tokens_post_pad.item())
    assert valid_count == 16
    valid_sorted = sorted_ids[:valid_count].cpu()
    valid_experts = expert_ids[: valid_count // block_size].cpu()
    flattened_topk = topk_ids.flatten().cpu()
    routed = valid_sorted[valid_sorted < topk_ids.numel()]
    assert torch.equal(torch.sort(routed).values, torch.arange(topk_ids.numel()))
    for block_index, expert in enumerate(valid_experts.tolist()):
        token_indices = valid_sorted[
            block_index * block_size : (block_index + 1) * block_size
        ]
        token_indices = token_indices[token_indices < topk_ids.numel()]
        assert torch.all(flattened_topk[token_indices] == expert)


def test_lightop_sparse_mqa_matches_fp32_reference() -> None:
    device = _hcu_device()
    try:
        from lightop.attention import mqa_logits
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"lightop sparse MQA kernel is unavailable: {exc}")
    from vllm.platforms import current_platform
    from vllm_hcu.platforms.hcu import on_gfx938

    use_fp8 = on_gfx938()
    kernel_dtype = current_platform.fp8_dtype() if use_fp8 else torch.bfloat16
    num_queries, num_keys, num_heads, head_dim = 4, 128, 8, 128
    generator = torch.Generator(device=device).manual_seed(20250825)
    query = torch.randn(
        (num_queries, num_heads, head_dim),
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    ).to(kernel_dtype)
    key = torch.randn(
        (num_keys, head_dim),
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    ).to(kernel_dtype)
    weights = torch.rand(
        (num_queries, num_heads),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).contiguous()
    row_starts = torch.zeros((num_queries,), device=device, dtype=torch.int32)
    row_ends = torch.full(
        (num_queries,), num_keys, device=device, dtype=torch.int32
    )
    key_scale = torch.ones((num_keys,), device=device, dtype=torch.float32)
    kernel_key_scale = key_scale if use_fp8 else None

    actual = mqa_logits(
        query,
        key,
        weights,
        row_starts,
        row_ends,
        kernel_key_scale,
    )
    score = (
        torch.einsum(
            "mhd,nd->hmn",
            query.to(torch.bfloat16),
            key.to(torch.bfloat16),
        ).float()
        * key_scale
    )
    reference = (score.relu() * weights.unsqueeze(-1).transpose(0, 1)).sum(dim=0)

    torch.testing.assert_close(actual, reference, rtol=2e-2, atol=2e-1)


def test_lightop_paged_sparse_mqa_matches_packed_cache_reference() -> None:
    device = _hcu_device()
    try:
        from lightop.attention import paged_mqa_logits
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"lightop paged sparse MQA kernel is unavailable: {exc}")
    from vllm.platforms import current_platform
    from vllm_hcu.v1.attention.ops.rocm_aiter_mla_sparse import (
        fp8_paged_mqa_logits_torch,
        indexer_k_quant_and_cache_triton,
    )

    fp8_dtype = current_platform.fp8_dtype()
    block_size, num_heads, head_dim = 64, 8, 128
    generator = torch.Generator(device=device).manual_seed(20250826)
    query = torch.randn(
        (1, 1, num_heads, head_dim),
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    ).to(fp8_dtype)
    key = torch.randn(
        (block_size, head_dim),
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    kv_cache = torch.zeros(
        (1, block_size, 1, head_dim + 4),
        device=device,
        dtype=torch.uint8,
    )
    slot_mapping = torch.arange(block_size, device=device, dtype=torch.int64)
    indexer_k_quant_and_cache_triton(
        key,
        kv_cache,
        slot_mapping,
        quant_block_size=128,
        scale_fmt=None,
    )
    weights = torch.rand(
        (1, num_heads),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).contiguous()
    context_lens = torch.tensor([block_size], device=device, dtype=torch.int32)
    block_tables = torch.tensor([[0]], device=device, dtype=torch.int32)

    actual = paged_mqa_logits(
        query,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        None,
        block_size,
        False,
    )
    reference = fp8_paged_mqa_logits_torch(
        query,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        block_size,
    )

    torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-4)


def test_lightop_deepseek_v4_fused_insert_updates_q_and_cache() -> None:
    device = _hcu_device()
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    if arch not in {"gfx936", "gfx938"}:
        pytest.skip("LightOp DeepSeek V4 fused insert requires gfx936 or gfx938")
    try:
        from lightop import attention as lightop_attention

        getattr(
            lightop_attention,
            "fused_deepseek_v4_qnorm_rope_kvnorm_rope_quant_insert_int32",
        )
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"lightop DeepSeek V4 fused insert is unavailable: {exc}")
    fused_insert = _deepseek_v4_fused_insert_method()
    dequantize_and_gather_k_cache = _deepseek_v4_cache_gather()

    num_tokens, num_heads, head_dim = 2, 4, 512
    block_size = 64
    epsilon = 1e-6
    generator = torch.Generator(device=device).manual_seed(20250827)
    query = torch.randn(
        (num_tokens, num_heads, head_dim),
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    query_before = query.float().clone()
    key_value = torch.randn(
        (num_tokens, head_dim),
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    key_value_before = key_value.float().clone()
    kv_norm_weight = torch.randn(
        (head_dim,),
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    sentinel = 0xA5
    cache = torch.full(
        (1, block_size, 584), sentinel, device=device, dtype=torch.uint8
    )
    slot_mapping = torch.tensor(
        [1, 99, 3, 99], device=device, dtype=torch.int64
    )[::2]
    assert not slot_mapping.is_contiguous()
    positions = torch.tensor([1, 3], device=device, dtype=torch.int64)
    angles = torch.linspace(
        0.1, 1.2, steps=4 * 32, device=device, dtype=torch.float32
    ).view(4, 32)
    cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    metadata = SimpleNamespace(slot_mapping=slot_mapping, block_size=block_size)
    wrapper = SimpleNamespace(
        swa_cache_layer=SimpleNamespace(prefix="swa", kv_cache=cache),
        kv_norm=SimpleNamespace(weight=SimpleNamespace(data=kv_norm_weight)),
        rotary_emb=SimpleNamespace(cos_sin_cache=cos_sin_cache),
        eps=epsilon,
    )

    fused_insert(wrapper, query, key_value, positions, {"swa": metadata})
    torch.cuda.synchronize(device)

    def apply_rope(value: torch.Tensor) -> torch.Tensor:
        result = value.clone()
        rope = result[..., 448:].reshape(*result.shape[:-1], 32, 2)
        selected = cos_sin_cache[positions]
        broadcast_dims = (positions.shape[0],) + (1,) * (
            value.ndim - 2
        ) + (32,)
        cos = selected[:, :32].reshape(broadcast_dims)
        sin = selected[:, 32:].reshape(broadcast_dims)
        even = rope[..., 0].clone()
        odd = rope[..., 1].clone()
        rope[..., 0] = even * cos - odd * sin
        rope[..., 1] = odd * cos + even * sin
        return result

    reference_query = apply_rope(
        query_before
        * torch.rsqrt(
            query_before.square().mean(dim=-1, keepdim=True) + epsilon
        )
    )
    torch.testing.assert_close(
        query.float(), reference_query, rtol=1e-2, atol=1e-2
    )

    gathered_key = torch.empty(
        (1, 4, head_dim), device=device, dtype=torch.bfloat16
    )
    dequantize_and_gather_k_cache(
        gathered_key,
        cache,
        torch.tensor([4], device=device, dtype=torch.int32),
        None,
        torch.tensor([[0]], device=device, dtype=torch.int32),
        block_size,
        0,
    )
    torch.cuda.synchronize(device)
    reference_key = (
        key_value_before
        * torch.rsqrt(
            key_value_before.square().mean(dim=-1, keepdim=True) + epsilon
        )
        * kv_norm_weight.float()
    )
    reference_key = apply_rope(reference_key)
    gathered_targets = gathered_key[0, slot_mapping].float()
    torch.testing.assert_close(
        gathered_targets[:, :448],
        reference_key[:, :448],
        rtol=1.5e-1,
        atol=2.5e-1,
    )
    torch.testing.assert_close(
        gathered_targets[:, 448:],
        reference_key[:, 448:],
        rtol=1e-2,
        atol=1e-2,
    )

    raw_cache = cache.view(-1)
    scale_base = block_size * 576
    for untouched_slot in (0, 2):
        token_data = raw_cache[
            untouched_slot * 576 : (untouched_slot + 1) * 576
        ]
        scale_start = scale_base + untouched_slot * 8
        token_scales = raw_cache[scale_start : scale_start + 8]
        assert torch.all(token_data == sentinel)
        assert torch.all(token_scales == sentinel)


@pytest.mark.parametrize("next_n", [1, 8])
def test_bf16_indexer_decode_ignores_interleaved_pages(next_n: int) -> None:
    from vllm_hcu.v1.attention.ops.rocm_aiter_mla_sparse import (
        _restore_collapsed_bf16_page,
        rocm_fp8_paged_mqa_logits,
    )

    device = _hcu_device()
    if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx936":
        pytest.skip("requires the gfx936 BF16 indexer")
    pages, page_size, heads, dim = 4, 64, 64, 128
    stride = 585792  # Observed BLHNC page stride, in BF16 elements.
    generator = torch.Generator().manual_seed(1126)
    keys = torch.randn(pages, page_size, dim, generator=generator, dtype=torch.bfloat16)
    q = torch.randn(2, next_n, heads, dim, generator=generator, dtype=torch.bfloat16)
    weights = torch.rand(2 * next_n, heads, generator=generator)
    table = torch.tensor([[3, 0, 2], [1, 2, 0]], dtype=torch.int32)
    ends = torch.tensor([[128], [65]], dtype=torch.int32) + torch.arange(
        next_n, dtype=torch.int32
    )
    expected = torch.full((2, next_n, 192), -torch.inf)
    for batch, ids in enumerate(table):
        logical_keys = keys[ids.long()].reshape(-1, dim).float()
        for j, length in enumerate(ends[batch].tolist()):
            dots = (q[batch, j].float() @ logical_keys[:length].T).relu()
            expected[batch, j, :length] = (dots * weights[batch * next_n + j, :, None]).sum(0)

    backing = torch.empty(pages * stride, dtype=torch.bfloat16, device=device)
    cache = backing.as_strided((pages, page_size, 1, dim), (stride, dim, dim, 1))
    # NaN sentinels make reads from another layer visible in every valid row.
    backing.fill_(float("nan"))
    cache[:, :, 0].copy_(keys)
    lengths = ends[:, 0] if next_n == 1 else ends
    actual = rocm_fp8_paged_mqa_logits(
        q.to(device), cache, weights.to(device), lengths.to(device), table.to(device),
        None, expected.shape[-1],
    )
    torch.testing.assert_close(
        actual.cpu().reshape_as(expected), expected, atol=2e-4, rtol=1e-5
    )
    collapsed = cache[:, :1, 0]
    restored = _restore_collapsed_bf16_page(collapsed, page_size, dim)
    restored_logits = rocm_fp8_paged_mqa_logits(
        q.to(device), restored.unsqueeze(-2), weights.to(device),
        lengths.to(device), table.to(device), None, expected.shape[-1],
    )
    torch.testing.assert_close(restored_logits, actual, atol=0, rtol=0)

    # Reuse pages to cross the capped launch grid with a small physical cache.
    repeats = 45
    long_table = table.repeat(1, repeats)
    long_ends = ends + (repeats - 1) * expected.shape[-1]
    long_logits = rocm_fp8_paged_mqa_logits(
        q.to(device), cache, weights.to(device), long_ends.to(device),
        long_table.to(device), None, long_table.shape[1] * page_size,
        clean_logits=False,
    ).cpu().reshape(2, next_n, -1)
    for batch in range(2):
        for j in range(next_n):
            length = int(ends[batch, j])
            start = int(long_ends[batch, j]) - length
            torch.testing.assert_close(
                long_logits[batch, j, start:start + length],
                expected[batch, j, :length],
                atol=2e-4, rtol=1e-5,
            )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("decodes", [1, 3])
@pytest.mark.parametrize("prefill", [5, 17])
@pytest.mark.parametrize("prefix", [0, 61])
def test_hcu_mixed_pd_matches_paged_fp32(monkeypatch, dtype, decodes, prefill, prefix):
    device = _hcu_device()
    from vllm_hcu.v1.attention.backends import fa_utils
    from vllm_hcu.v1.attention.backends import flash_attn as fa

    monkeypatch.setattr(fa_utils, "get_kv_cache_layout", lambda: "NHD")
    monkeypatch.setattr(fa, "_SPLIT_PD", False)
    monkeypatch.setattr(fa, "_get_flash_attn_mode", lambda: "varlen")
    generator = torch.Generator(device=device).manual_seed(1234)
    total = decodes + prefill
    q = torch.randn(total, 4, 256, device=device, dtype=dtype, generator=generator)
    cache = torch.randn(
        2 * (decodes + 1), 2, 64, 2, 256, device=device, dtype=dtype, generator=generator
    )
    k, v = cache.unbind(1)
    table = torch.arange(len(cache), device=device, dtype=torch.int32).flip(0).view(-1, 2)
    lengths = [65] * decodes + [prefix + prefill]
    seq = torch.tensor(lengths, device=device, dtype=torch.int32)
    starts = list(range(decodes + 1)) + [total]
    cu = torch.tensor(starts, device=device, dtype=torch.int32)
    out = torch.full((total + 2, 4, 256), -99, device=device, dtype=dtype)
    owner = fa.FlashAttentionImpl(
        num_heads=4, head_size=256, scale=1 / 16, num_kv_heads=2,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto",
        kv_sharing_target_layer_name=None,
    )
    meta = SimpleNamespace(
        split_num_reqs=decodes + 1, query_start_loc=cu, seq_lens=seq,
        block_table=table, use_cascade=False, scheduler_metadata=None,
        num_actual_tokens=total, num_decodes=decodes, num_decode_tokens=decodes,
        decode_query_len=1, prefill_max_query_len=prefill,
        max_query_len=prefill, max_seq_len=max(lengths),
        causal=True, sliding_window=(-1, -1),
    )
    scale = torch.ones(1, device=device)
    layer = SimpleNamespace(_q_scale=scale, _k_scale=scale, _v_scale=scale)
    calls = []
    vendor = fa._select_flash_attn_varlen_func()

    def record(**kwargs):
        calls.append(kwargs["max_seqlen_q"])
        return vendor(**kwargs)

    monkeypatch.setattr(fa, "_select_flash_attn_varlen_func", lambda: record)
    step = torch.zeros(total, 2, 256, device=device, dtype=dtype)
    assert owner.forward(layer, q, step, step, cache, meta, out) is out
    assert calls == [1, prefill]
    for i, length in enumerate(lengths):
        sl = slice(starts[i], starts[i + 1])
        pages = table[i].long()
        keys = k[pages].flatten(0, 1)[:length].repeat_interleave(2, dim=1)
        values = v[pages].flatten(0, 1)[:length].repeat_interleave(2, dim=1)
        logits = torch.einsum("thd,shd->hts", q[sl].float(), keys.float()) / 16
        mask = torch.ones_like(logits, dtype=torch.bool).triu(1 + length - len(q[sl]))
        weights = logits.masked_fill(mask, -torch.inf).softmax(-1)
        ref = torch.einsum("hts,shd->thd", weights, values.float())
        torch.testing.assert_close(out[sl].float(), ref, atol=0.015, rtol=0.03)
    assert torch.all(out[total:] == -99)


@torch.inference_mode()
def test_hcu_prefill_workspace_releases_scratch_between_layers(monkeypatch):
    import weakref

    device = _hcu_device()
    from vllm import forward_context
    from vllm_hcu.v1.attention.backends import fa_utils, prefill_workspace

    if not prefill_workspace._is_gfx936(device):
        pytest.skip("gfx936 only")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(fa_utils, "get_kv_cache_layout", lambda: "NHD")
    ctx = forward_context.ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    native = fa_utils.flash_attn_2_cuda
    gather = native.pagedkv_to_contiguouskv
    scratch = []

    def poison(k, v, *args):
        for buffer in (k, v):
            buffer.fill_(float("nan"))
            scratch.append(weakref.ref(buffer))
        return gather(k, v, *args)

    q = torch.randn(48, 16, 256, device=device, dtype=torch.bfloat16)
    table = torch.arange(16, device=device, dtype=torch.int32).view(2, 8)
    for lengths, window in (([511, 257], (-1, -1)), ([64, 33], (127, 0)), ([64, 33], (-1, -1))):
        k, v = torch.randn(16, 2, 64, 2, 256, device=device, dtype=q.dtype).unbind(1)
        args = dict(
            q=q, k=k, v=v, causal=True, block_table=table, window_size=window,
            cu_seqlens_q=torch.tensor([0, 32, 48], device=device, dtype=torch.int32),
            seqused_k=torch.tensor(lengths, device=device, dtype=torch.int32),
            max_seqlen_q=32, max_seqlen_k=512, softmax_scale=1 / 16,
        )
        monkeypatch.setenv("VLLM_HCU_FLASH_ATTN_PREFILL_WORKSPACE", "0")
        expected = fa_utils.flash_attn_varlen_func(**args, out=torch.empty_like(q))
        monkeypatch.setenv("VLLM_HCU_FLASH_ATTN_PREFILL_WORKSPACE", "1")
        out = torch.empty_like(q)
        scratch.clear()
        with forward_context.override_forward_context(ctx), monkeypatch.context() as patch:
            if window == (-1, -1):
                patch.setattr(native, "pagedkv_to_contiguouskv", poison)
            fa_utils.flash_attn_varlen_func(**args, out=out)
            if window == (-1, -1):
                assert len(scratch) == 2 and all(ref() is None for ref in scratch)
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
    with forward_context.override_forward_context(ctx), torch.cuda.stream(torch.cuda.Stream(device=device)):
        result = prefill_workspace.try_prefill_workspace(dict(args, layout="bshd", out=out))
        assert result is NotImplemented


def test_hcu_d256_multiquery_preserves_sinks(monkeypatch):
    device = _hcu_device()
    from vllm_hcu.v1.attention.backends import fa_utils

    monkeypatch.setattr(fa_utils, "get_kv_cache_layout", lambda: "NHD")
    q = torch.zeros(2, 4, 256, dtype=torch.bfloat16, device=device)
    k, v = torch.zeros(2, 2, 64, 2, 256, dtype=q.dtype, device=device).unbind(1)
    v.fill_(1)
    out = torch.empty_like(q)
    fa_utils.varlen_fwd_unified(
        q=q, k=k, v=v, out=out, causal=True, max_seqlen_q=2, max_seqlen_k=2,
        cu_seqlens_q=torch.tensor([0, 2], device=device, dtype=torch.int32),
        seqused_k=torch.tensor([2], device=device, dtype=torch.int32),
        block_table=torch.zeros((1, 1), device=device, dtype=torch.int32),
        s_aux=torch.zeros(4, device=device, dtype=q.dtype),
    )
    # A zero-logit sink adds one to the denominator. Ignoring it gives all ones.
    expected = torch.tensor([0.5, 2 / 3], device=device)[:, None, None]
    torch.testing.assert_close(out.float(), expected.expand_as(out), atol=0.003, rtol=0)
