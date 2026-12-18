# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 QSA launch and exact BF16 TP2 vocabulary projection profiles."""
import os
from functools import wraps
import torch
from vllm import envs


def enable_qsa_profile():
    mode = os.getenv("HCU_QWEN4_GFX936_QSA_PROFILE", "0")
    if (mode not in {"1", "bf16"}
            or envs.VLLM_BATCH_INVARIANT
            or torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx936"):
        return
    from vllm.models.qwen4_exp.amd.ops import qsa as upstream
    from .low_latency_qsa import qsa_launch
    if os.getenv("HCU_QWEN4_GFX936_QSA_INDEXER_BUCKET", "0") != "0":
        from .low_latency_gfx936_qsa_indexer import enable_indexer_buckets
        enable_indexer_buckets(upstream)
    partial_kernel = None
    if mode == "bf16":
        from .low_latency_gfx936_qsa import qsa_gfx936_bf16_pv_kernel
        partial_kernel = qsa_gfx936_bf16_pv_kernel
    original = upstream.qsa_sparse_paged_attention
    if getattr(original, "_hcu_gfx936_profile", False):
        return
    flash_runner = None
    if os.getenv("HCU_QWEN4_GFX936_QSA_FLASH_ATTN", "0") == "1":
        from .low_latency_gfx936_qsa_flash_attn import FlashPagedAttention
        flash_runner = FlashPagedAttention()

    @wraps(original)
    def profiled(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out=None):
        supported = (
            q.ndim == 3 and q.shape[0] > 0
            and q.shape[1:] in ((16, 256), (8, 256))
            and k_cache.ndim == 4
            and k_cache.shape[2:] == (q.shape[1] // 8, 256)
            and all(k_cache.shape[:2])
            and v_cache.shape == k_cache.shape
            and q.dtype == torch.bfloat16
            and k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
            and all(t.is_cuda and t.device == q.device for t in
                    (q, k_cache, v_cache, logical_indices, block_table, token_to_req))
            and q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
            and logical_indices.ndim == 2
            and logical_indices.shape[0] == q.shape[0]
            and logical_indices.shape[1] > 0
            and logical_indices.stride(1) == 1
            and block_table.ndim == 2 and all(block_table.shape)
            and block_table.stride(1) == 1
            and token_to_req.shape == (q.shape[0],)
            and token_to_req.stride(0) == 1
            and logical_indices.dtype == block_table.dtype == token_to_req.dtype == torch.int32
            and (out is None or (out.shape == q.shape and out.dtype == q.dtype
                                and out.device == q.device and out.stride(2) == 1))
        )
        if not supported:
            return original(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out)
        if flash_runner is not None:
            return flash_runner(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out)
        programs = q.shape[0] * k_cache.shape[2]
        # Graph timing found regressions for <=4 programs; retain native there.
        if mode == "1" and programs <= 4:
            return original(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out)
        splits = 16 if programs <= 32 else 4 if programs <= 256 else 1
        block_n = 64
        if mode == "bf16":
            block_n = 32
            splits = 64 if programs <= 3 and k_cache.shape[2] == 1 else (
                32 if programs <= 32 else 16 if programs <= 128 else 4)
        selected_partial = partial_kernel
        warps = 4
        if (mode == "bf16" and q.shape[0] >= 1024
                and logical_indices.shape[1] <= 4096
                and os.getenv("HCU_QWEN4_GFX936_QSA_PREFILL_BOUNDS", "0") == "1"):
            from .low_latency_gfx936_qsa_prefill import qsa_gfx936_bounded_prefill_kernel
            selected_partial = qsa_gfx936_bounded_prefill_kernel
            # Separate opt-in: removing split merge changes FP32 reduction
            # order, so it requires its own full-model precision acceptance.
            if os.getenv("HCU_QWEN4_GFX936_QSA_PREFILL_SINGLE_SPLIT", "0") == "1":
                splits, warps = 1, 2
                if os.getenv("HCU_QWEN4_GFX936_QSA_PREFILL_CONST_SPLIT", "0") == "1":
                    from .low_latency_gfx936_qsa_prefill import fixed_single_split_kernel
                    selected_partial = fixed_single_split_kernel
                if (os.getenv("HCU_QWEN4_GFX936_QSA_PREFILL_PRECOMPUTED_BOUNDS", "0") == "1"
                        and os.getenv("HCU_QWEN4_GFX936_QSA_PREFILL_CONST_SPLIT", "0") != "1"):
                    from .low_latency_gfx936_qsa_prefill import precomputed_single_split_kernel
                    selected_partial = precomputed_single_split_kernel
        return qsa_launch(q, k_cache, v_cache, logical_indices, block_table,
                          token_to_req, out=out, bn=block_n, ns=splits, nw=warps, bm=16,
                          partial_kernel=selected_partial, gfx936_profile=True)

    profiled._hcu_gfx936_profile = True
    upstream.qsa_sparse_paged_attention = profiled
    from vllm.logger import init_logger
    init_logger("vllm.hcu_qwen4").info(
        "Enabled opt-in gfx936 FP8 QSA TP1/TP2 profile: %s main_backend=%s", mode,
        "flash_attn.sparse_gqa_paged_attn_fp8_func" if flash_runner is not None else "triton")


def _enable_bf16_tp2_head(module, dtype):
    if (os.getenv("HCU_QWEN4_GFX936_TP2_HEAD", "0") != "1"
            or dtype != torch.bfloat16 or envs.VLLM_BATCH_INVARIANT
            or torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx936"):
        return
    from vllm.distributed import get_tensor_model_parallel_world_size
    if get_tensor_model_parallel_world_size() != 2:
        return
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from .low_latency import DecodeLMHeadMethod, DecodeLinearLMHeadMethod
    head = getattr(module, "lm_head", None)
    if (head is None or getattr(head, "weight", None) is None
            or head.weight.shape != (124160, 2048)
            or head.weight.dtype != torch.bfloat16):
        return
    methods = {UnquantizedEmbeddingMethod: DecodeLMHeadMethod,
               UnquantizedLinearMethod: DecodeLinearLMHeadMethod}
    method = methods.get(type(head.quant_method))
    if method is not None:
        head.quant_method = method()
        from vllm.logger import init_logger
        init_logger("vllm.hcu_qwen4").info("Enabled opt-in gfx936 TP2 BF16 head profile (full vocabulary, local N=124160)")


def enable_bf16_tp2_head(module, dtype):
    _enable_bf16_tp2_head(module, dtype)
    if os.getenv("HCU_QWEN4_GFX936_BF16_HEAD_BUCKETS", "0") == "1":
        from .low_latency_gfx936_head import enable_bf16_head
        enable_bf16_head(module, dtype)
