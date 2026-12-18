# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HCU small-row BF16 vocabulary projection, scoped to Qwen4 model heads.

gfx938's default BLAS GEMV scans a 248K vocabulary head in about 8 ms.
The row-parallel reduction below retains FP32 accumulation and BF16 storage.
All larger batches, quantized and unsupported layouts retain the vLLM dispatcher.
"""

import os

import torch
import triton
import triton.language as tl

from vllm import envs
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _decode_lm_head_gemv(
    X,
    W,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    SW: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    M: tl.constexpr,
    SX: tl.constexpr,
):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    cols = tl.arange(0, BK)
    w = tl.load(
        W + rows[:, None] * SW + cols[None, :],
        (rows[:, None] < N) & (cols[None, :] < K),
        other=0,
    ).to(tl.float32)
    for m in tl.static_range(M):
        x = tl.load(X + m * SX + cols, cols < K, other=0).to(tl.float32)
        y = tl.sum(w * x[None, :], axis=1)
        tl.store(Y + m * N + rows, y, rows < N)


@triton.jit
def _skinny_projection(
    X,
    W,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SX: tl.constexpr,
    SW: tl.constexpr,
):
    # Adapted from guanyu1998/vllm-plugin-das, gy-deepep-ht-ll at 8caed893:
    # vllm_hcu/model_executor/layers/skinny_lm_head.py (Apache-2.0).
    # Retain its 16x64x128 matrix tile; accept padded row strides directly.
    m = tl.arange(0, 16)
    n = tl.program_id(0) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 128)
    acc = tl.zeros((16, 64), tl.float32)
    for base in range(0, K, 128):
        x = tl.load(X + m[:, None] * SX + base + k[None, :], m[:, None] < M, other=0)
        w = tl.load(W + n[None, :] * SW + base + k[:, None], n[None, :] < N, other=0)
        acc += tl.dot(x, w)
    tl.store(
        Y + m[:, None] * N + n[None, :],
        acc.to(tl.bfloat16),
        (m[:, None] < M) & (n[None, :] < N),
    )


def skinny_projection(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    if (
        x.ndim == 2
        and 1 <= x.shape[0] <= 4
        and x.stride(1) == 1
        and weight.ndim == 2
        and weight.shape[1] == x.shape[1] == 2048
        and weight.shape[0] in (12288, 248320)
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.stride(1) == 1
        and bias is None
    ):
        n, k = weight.shape
        output = x.new_empty((x.shape[0], n))
        _skinny_projection[(triton.cdiv(n, 64),)](
            x,
            weight,
            output,
            x.shape[0],
            n,
            k,
            x.stride(0),
            weight.stride(0),
            num_warps=2,
            num_stages=1,
        )
        return output
    return rocm_unquantized_gemm_impl(x, weight, bias)


def decode_lm_head(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    if (
        os.getenv('HCU_QWEN4_BF16_HEAD_TILED', '0') == '1'
        and x.ndim == weight.ndim == 2
        and 8 <= x.shape[0] <= 512
        and weight.shape == (248320, 2048)
        and x.shape[1] == 2048
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_cuda and x.device == weight.device
        and x.stride(1) == weight.stride(1) == 1
        and bias is None
    ):
        from .low_latency_head_tiled import head_tiled
        return head_tiled(x, weight)
    if (
        x.ndim == 2
        and 2 <= x.shape[0] <= 4
        and weight.ndim == 2
        and weight.shape == (248320, 2048)
    ):
        return skinny_projection(x, weight, bias)
    if (
        x.ndim == 2
        and 1 <= x.shape[0] <= 2
        and x.stride(1) == 1
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.ndim == 2
        and weight.shape[0] >= 65536
        and weight.shape[1] == x.shape[1] == 2048
        and weight.stride(1) == 1
        and bias is None
    ):
        n, k = weight.shape
        output = torch.empty((x.shape[0], n), device=x.device, dtype=x.dtype)
        _decode_lm_head_gemv[(triton.cdiv(n, 8),)](
            x,
            weight,
            output,
            n,
            k,
            weight.stride(0),
            8,
            triton.next_power_of_2(k),
            x.shape[0],
            x.stride(0),
            num_warps=4,
        )
        return output
    return rocm_unquantized_gemm_impl(x, weight, bias)


def _fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="hcu_qwen4_decode_lm_head",
    op_func=decode_lm_head,
    fake_impl=_fake,
)
direct_register_custom_op(
    op_name="hcu_qwen4_skinny_projection",
    op_func=skinny_projection,
    fake_impl=_fake,
)


class DecodeLMHeadMethod(UnquantizedEmbeddingMethod):
    def apply(self, layer, x, bias=None):
        return torch.ops.vllm.hcu_qwen4_decode_lm_head(x, layer.weight, bias)


class DecodeLinearLMHeadMethod(UnquantizedLinearMethod):
    def apply(self, layer, x, bias=None):
        return torch.ops.vllm.hcu_qwen4_decode_lm_head(x, layer.weight, bias)


class DecodeGDNProjectionMethod(UnquantizedLinearMethod):
    def apply(self, layer, x, bias=None):
        return torch.ops.vllm.hcu_qwen4_skinny_projection(x, layer.weight, bias)


def enable_qwen4_decode_lm_head(module, dtype):
    from .low_latency_qsa import enable_qwen4_qsa_profile

    enable_qwen4_qsa_profile()
    from .low_latency_moe import enable_qwen4_tiny_moe

    enable_qwen4_tiny_moe()
    if dtype != torch.bfloat16 or envs.VLLM_BATCH_INVARIANT:
        return
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0]
    if arch == "gfx936":
        from .low_latency_gfx936 import enable_bf16_tp2_head
        enable_bf16_tp2_head(module, dtype)
        if os.getenv("HCU_QWEN4_GFX936_INT8_DENSE", "0") == "1":
            from .low_latency_gfx936_int8_dense import enable_dense
            enable_dense(module, dtype)
        from .low_latency_gfx936_swiglu import enable_shared_silu
        enable_shared_silu(module, dtype)
        from .low_latency_gfx936_hc import enable_hc_fusion
        enable_hc_fusion(module, dtype)
        if os.getenv("HCU_QWEN4_GFX936_HC_PREFILL", "0") == "1":
            from .low_latency_gfx936_hc_prefill import enable_hc_prefill
            enable_hc_prefill(module, dtype)
        if os.getenv("HCU_QWEN4_GFX936_GDN_OUTPUT", "0") == "1":
            from .low_latency_gfx936_gdn_output import enable as enable_gdn_output
            enable_gdn_output(module, dtype)
        if os.getenv("HCU_QWEN4_GFX936_DRAFT_INT8_HEAD", "0") == "1":
            from .low_latency_draft_int8_head import install_draft_int8_head
            install_draft_int8_head()
    if arch != "gfx938":
        return
    from vllm.logger import init_logger

    from .low_latency_w8a8 import enable_qwen4_decode_w8a8

    enable_qwen4_decode_w8a8(module)
    from .low_latency_fp8 import enable_qwen4_decode_fp8
    from .low_latency_fp8_moe import enable_qwen4_fp8_experts

    enable_qwen4_decode_fp8(module)
    from .low_latency_fp8_qkv_conv import enable as enable_fp8_qkv_conv
    enable_fp8_qkv_conv(module)
    enable_qwen4_fp8_experts()
    from .low_latency_fp8_quant import enable_qwen4_fp8_shared_quant
    enable_qwen4_fp8_shared_quant(module)
    from .low_latency_fp8_joint_moe import enable_qwen4_fp8_joint_moe
    enable_qwen4_fp8_joint_moe(module)
    from .low_latency_w8a8_shared import enable_qwen4_shared_fusion
    from .low_latency_w8a8_hc import enable_qwen4_hc_fusion
    from .low_latency_w8a8_router import enable_qwen4_tiny_router

    enable_qwen4_shared_fusion(module)
    enable_qwen4_hc_fusion(module)
    from .low_latency_fp8_hc import enable as enable_fp8_hc
    enable_fp8_hc(module)
    enable_qwen4_tiny_router()
    from .low_latency_moe_dual_quant import enable_qwen4_moe_dual_quant
    enable_qwen4_moe_dual_quant(module)
    from .low_latency_w4a8 import enable as enable_qwen4_w4a8
    enable_qwen4_w4a8(module)
    logger = init_logger("vllm.hcu_qwen4")
    if os.getenv("HCU_QWEN4_SKINNY_GDN", "0") == "1":
        count = 0
        for name, layer in module.named_modules():
            if (
                name.endswith("in_proj_qkvz")
                and type(getattr(layer, "quant_method", None))
                is UnquantizedLinearMethod
                and getattr(layer, "weight", None) is not None
                and layer.weight.shape == (12288, 2048)
                and layer.weight.dtype == torch.bfloat16
            ):
                layer.quant_method = DecodeGDNProjectionMethod()
                count += 1
        logger.info("Enabled HCU Qwen4 skinny GDN projection on %d layers", count)
    if os.getenv("HCU_QWEN4_DECODE_LM_HEAD", "1") != "1":
        return
    head = getattr(module, "lm_head", None)
    methods = {
        UnquantizedEmbeddingMethod: DecodeLMHeadMethod,
        UnquantizedLinearMethod: DecodeLinearLMHeadMethod,
    }
    if head is not None and type(head.quant_method) in methods:
        head.quant_method = methods[type(head.quant_method)]()
        logger.info("Enabled HCU Qwen4 BF16 small-row LM-head kernels (%s)", arch)
    if os.getenv("HCU_QWEN4_INT8_LM_HEAD", "0") == "1":
        from .low_latency_int8_head import enable_int8_head

        enable_int8_head(module)
    elif os.getenv("HCU_QWEN4_INT8_LM_HEAD", "0") == "draft":
        from .low_latency_draft_int8_head import install_draft_int8_head

        install_draft_int8_head()
    if os.getenv('HCU_QWEN4_CERTIFIED_GREEDY_HEAD', '0') == '1':
        from .low_latency_head_certified import install
        install(module)
