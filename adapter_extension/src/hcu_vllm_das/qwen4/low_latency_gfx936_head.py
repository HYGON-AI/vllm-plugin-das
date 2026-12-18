# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 full-vocabulary BF16 projection with row-bounded dispatch.

Dispatch lives inside an opaque op so FULL graphs capture the real row count.
TP1 uses a matrix tile for 33..64 rows and two local native projections for
65..256 rows. A separate opt-in writes two native projections directly into
the final output for 65..512 rows. TP2 uses matrix tiles for 3..64 rows. Every vocabulary row is
computed; unsupported inputs retain the head's original native/decode recipe.
"""
import os
from collections import Counter
from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from vllm.utils.torch_utils import direct_register_custom_op

_dispatch_counts = Counter()


@triton.jit
def _projection(X, W, Y, M, SX, SW, N: tl.constexpr, K: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for base in range(0, K, BK):
        a = tl.load(X + m[:, None] * SX + base + k[None, :],
                    (m[:, None] < M) & (base + k[None, :] < K), 0)
        b = tl.load(W + n[None, :] * SW + base + k[:, None],
                    (n[None, :] < N) & (base + k[:, None] < K), 0)
        acc = tl.dot(a, b, acc=acc)
    tl.store(Y + m[:, None] * N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


def _selected_profile(x, weight, bias):
    if not (x.ndim == weight.ndim == 2 and x.is_cuda and weight.device == x.device
            and x.dtype == weight.dtype == torch.bfloat16 and bias is None
            and x.shape[1] == weight.shape[1] == 2048
            and x.stride(1) == 1 and x.stride(0) >= 2048
            and weight.is_contiguous()):
        return "fallback"
    m, n = x.shape[0], weight.shape[0]
    if n == 248320:
        if 33 <= m <= 64:
            return "tile64"
        if (65 <= m <= 512
                and os.getenv("HCU_QWEN4_GFX936_BF16_HEAD_LOCAL_OUT", "0") == "1"):
            return "local2_out"
        if 65 <= m <= 256:
            return "local2"
    elif n == 124160:
        if 3 <= m <= 8:
            return "tile16"
        if 9 <= m <= 32:
            return "tile32"
        if 33 <= m <= 64:
            return "tile64"
    return "fallback"


def bf16_head(x: torch.Tensor, weight: torch.Tensor,
              bias: torch.Tensor | None = None,
              fallback_decode: bool = False) -> torch.Tensor:
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    profile = _selected_profile(x, weight, bias)
    mode = "capture" if x.is_cuda and torch.cuda.is_current_stream_capturing() else "eager"
    _dispatch_counts[(profile, int(x.numel() // x.shape[-1]),
                      int(weight.shape[0]), mode)] += 1
    if profile == "local2_out":
        # Both full-vocabulary halves write into disjoint column slices on
        # this GPU. Keep BF16 weights/outputs and avoid temporary cat buffers.
        m, n = x.shape[0], weight.shape[0]
        out = x.new_empty((m, n))
        width = n // 2
        for j, part in enumerate(weight.chunk(2, dim=0)):
            torch.mm(x, part.t(), out=out[:, j * width:(j + 1) * width])
        return out
    if profile == "local2":
        # Both complete contiguous halves stay on this same GPU. No TP change,
        # extra device, weight conversion, token selection or vocabulary pruning.
        return torch.cat([rocm_unquantized_gemm_impl(x, part)
                          for part in weight.chunk(2, dim=0)], dim=-1)
    if profile.startswith("tile"):
        bm = int(profile[4:])
        bn, bk, warps = (32, 128, 2) if bm == 16 else (64, 128, 4)
        m, n = x.shape[0], weight.shape[0]
        out = x.new_empty((m, n))
        _projection[(triton.cdiv(n, bn), triton.cdiv(m, bm))](
            x, weight, out, m, x.stride(0), weight.stride(0), n, 2048,
            bm, bn, bk, num_warps=warps, num_stages=1)
        return out
    if not x.is_cuda:
        return F.linear(x, weight, bias)
    if fallback_decode:
        from .low_latency import decode_lm_head
        return decode_lm_head(x, weight, bias)
    return rocm_unquantized_gemm_impl(x, weight, bias)


def _fake(x, weight, bias=None, fallback_decode=False):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op("hcu_qwen4_gfx936_bf16_head", bf16_head,
                          fake_impl=_fake)


def audit():
    return {
        "scope": "Eager and graph-capture calls; FULL graph replay does not rerun Python counters",
        "local_out_enabled": os.getenv("HCU_QWEN4_GFX936_BF16_HEAD_LOCAL_OUT", "0") == "1",
        "selected_calls": sum(v for k, v in _dispatch_counts.items() if k[0] != "fallback"),
        "fallback_calls": sum(v for k, v in _dispatch_counts.items() if k[0] == "fallback"),
        "dispatch": [dict(profile=k[0], rows=k[1], local_vocabulary=k[2],
                          mode=k[3], calls=v)
                     for k, v in sorted(_dispatch_counts.items())],
    }


def _apply(method, layer, x, bias=None):
    return torch.ops.vllm.hcu_qwen4_gfx936_bf16_head(
        x, layer.weight, bias, method._hcu_bf16_head_fallback_decode)


def enable_bf16_head(module, dtype):
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm
    from .low_latency import DecodeLMHeadMethod, DecodeLinearLMHeadMethod
    from .ct_w4a8 import Qwen4CTW4A8Config

    if (os.getenv("HCU_QWEN4_GFX936_BF16_HEAD_BUCKETS", "0") != "1"
            or dtype != torch.bfloat16 or envs.VLLM_BATCH_INVARIANT
            or torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx936"):
        return False
    context = get_current_vllm_config_or_none()
    if (context is None or type(context.quant_config) is not Qwen4CTW4A8Config
            or context.lora_config is not None
            or context.parallel_config.tensor_parallel_size not in (1, 2)
            or context.parallel_config.enable_expert_parallel
            or "Qwen4ExpForConditionalGeneration" not in (
                getattr(context.model_config.hf_config, "architectures", None) or [])):
        return False
    head = getattr(module, "lm_head", None)
    weight = getattr(head, "weight", None)
    method = getattr(head, "quant_method", None)
    tp = context.parallel_config.tensor_parallel_size
    allowed = (UnquantizedEmbeddingMethod, UnquantizedLinearMethod,
               DecodeLMHeadMethod, DecodeLinearLMHeadMethod)
    if (weight is None or type(method) not in allowed
            or weight.shape != (248320 // tp, 2048)
            or weight.dtype != torch.bfloat16 or not weight.is_cuda
            or not weight.is_contiguous()
            or hasattr(method, "_hcu_bf16_head_original_apply")):
        return False
    if (type(method) is UnquantizedLinearMethod
            and getattr(method, "_gemm_impl", None) is not rocm_unquantized_gemm):
        return False
    method._hcu_bf16_head_original_apply = method.apply
    method._hcu_bf16_head_fallback_decode = type(method) in (
        DecodeLMHeadMethod, DecodeLinearLMHeadMethod)
    method.apply = MethodType(_apply, method)
    head._hcu_gfx936_bf16_head_buckets = True
    from vllm.logger import init_logger
    init_logger("vllm.hcu_qwen4").info(
        "Enabled opt-in gfx936 BF16 head row buckets (TP%d, full248320 vocabulary, fallback_decode=%s)",
        tp, method._hcu_bf16_head_fallback_decode)
    return True
