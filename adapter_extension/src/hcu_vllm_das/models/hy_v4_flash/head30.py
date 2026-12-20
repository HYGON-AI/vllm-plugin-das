# SPDX-License-Identifier: Apache-2.0
"""TP4 FP32 vocabulary projection with one accumulator per output."""

from functools import lru_cache

import torch

from vllm import envs
from vllm.model_executor.layers.logits_processor import (
    LogitsProcessor,
    UnquantizedEmbeddingMethod,
    UnquantizedLinearMethod,
)
from vllm.triton_utils import triton

from ...environment import fp8_fusions_enabled
from .runtime import is_hcu_platform


def tile(m):
    if not 1 <= m <= 768:
        return None
    return (16, 128, 2) if m <= 16 else (32, 128, 4) if m <= 32 else (64, 128, 4)


@lru_cache(maxsize=1)
def _kernel():
    try:
        from hcu_adapter.kernels.compressor_gemm_triton import (
            _bf16_fp32_splitk_kernel as dot,
        )
    except ImportError:
        return None
    return (
        dot
        if tuple(getattr(dot, "arg_names", ()))
        == (
            "A_ptr",
            "B_ptr",
            "P_ptr",
            "M",
            "N",
            "K",
            "stride_am",
            "stride_bk",
            "stride_bn",
            "BM",
            "BN",
            "BK",
            "SPLIT_K",
        )
        else None
    )


def project(x, w):
    m, k = x.shape
    n = w.shape[0]
    bm, bn, warps = tile(m)
    dst = torch.empty((m, n), dtype=torch.float32, device=x.device)
    # One partition stores the FP32 dot directly. Do not invoke the
    # compressor wrapper, which has a different device and reduction ABI.
    _kernel()[(triton.cdiv(m, bm), n // bn, 1)](
        x,
        w,
        dst,
        m,
        n,
        k,
        x.stride(0),
        1,
        w.stride(0),
        bm,
        bn,
        64,
        1,
        num_warps=warps,
        num_stages=2,
    )
    return dst


def _eligible(lm_head, x, dtype, bias):
    if (
        bias is not None
        or dtype != torch.float32
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != 3072
        or tile(x.shape[0]) is None
        or not x.is_contiguous()
        or getattr(lm_head, "tp_size", None) != 4
        or torch.is_grad_enabled()
        or type(lm_head.quant_method)
        not in (UnquantizedLinearMethod, UnquantizedEmbeddingMethod)
        or torch.is_autocast_enabled("cuda")
        or not fp8_fusions_enabled()
        or envs.VLLM_BATCH_INVARIANT
    ):
        return False
    w = lm_head.weight
    if (
        w.shape != (30208, 3072)
        or not w.is_contiguous()
        or w.dtype != x.dtype
        or w.device != x.device
        or w.is_neg()
        or x.is_neg()
    ):
        return False
    props = torch.cuda.get_device_properties(x.device)
    return (props.gcnArchName.split(":")[0], props.multi_processor_count) == (
        "gfx936",
        80,
    )


class _FlashProcessor(LogitsProcessor):
    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        if _eligible(lm_head, hidden_states, self.head_dtype, embedding_bias):
            return project(hidden_states, lm_head.weight)
        return super()._apply_head(lm_head, hidden_states, embedding_bias)


def make_processor(vocab_size):
    from vllm.model_executor.custom_op import op_registry_oot

    if (
        vocab_size == 120832
        and is_hcu_platform()
        and fp8_fusions_enabled()
        and not envs.VLLM_BATCH_INVARIANT
        and "LogitsProcessor" not in op_registry_oot
        and _kernel() is not None
    ):
        return _FlashProcessor(vocab_size)
    return LogitsProcessor(vocab_size)
