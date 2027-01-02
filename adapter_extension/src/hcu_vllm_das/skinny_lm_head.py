# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Selective AITER skinny BF16 LM Head & grouped BMM dispatch for HCU."""

from __future__ import annotations

import functools
import logging
import threading
from typing import Any

import torch

from .environment import optional_custom_ops_allowed

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:  # pragma: no cover
    logger = logging.getLogger(__name__)

_arch_cache: dict[int, str] = {}
_aiter_lock = threading.Lock()
_aiter_checked = False
_aiter_gemm_fn = None
_aiter_argmax_fn = None
_HIT_GEMM_LOGGED = False
_HIT_ARGMAX_LOGGED = False
_HIT_BMM_LOGGED = False


def _arch_for(device: torch.device) -> str:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _arch_cache.get(idx)
    if cached is not None:
        return cached
    arch = getattr(
        torch.cuda.get_device_properties(device), "gcnArchName", ""
    ).split(":")[0]
    _arch_cache[idx] = arch
    return arch


def _load_aiter_skinny():
    global _aiter_checked, _aiter_gemm_fn, _aiter_argmax_fn
    if _aiter_checked:
        return _aiter_gemm_fn, _aiter_argmax_fn
    with _aiter_lock:
        if not _aiter_checked:
            try:
                from aiter.ops.skinny_lm_head import (
                    skinny_bf16_gemm,
                    skinny_bf16_gemm_argmax,
                )

                _aiter_gemm_fn = skinny_bf16_gemm if callable(skinny_bf16_gemm) else None
                _aiter_argmax_fn = (
                    skinny_bf16_gemm_argmax if callable(skinny_bf16_gemm_argmax) else None
                )
            except (ImportError, OSError, AttributeError):
                _aiter_gemm_fn = None
                _aiter_argmax_fn = None
            _aiter_checked = True
    return _aiter_gemm_fn, _aiter_argmax_fn


def select_gemm_mode(arch: str, m: int, n: int, k: int) -> str | None:
    """Select LM head GEMM acceleration strictly for measured-faster regimes.

    Benchmarked on real HCU hardware (BF16, K in {2048, 5120}):
    - gfx938 N=62080 (TP4): skinny beats rocBLAS 2.22x-8.59x for M=1..64.
    - gfx938 N=124160 (TP2): skinny beats rocBLAS 1.22x-2.98x for M=1..128.
    - gfx938 N=248320 (TP1): skinny avoids the 8-9ms rocBLAS cliff at M=1..2 (3.24x-11.20x).
    - gfx936 N=248320 (TP1): skinny avoids hipBLASLt cliffs at M in 17..31 and 33..48 (1.74x-1.95x);
      8-group bmm wins for M in 64..512 (1.36x-2.91x).
    """
    if m <= 0 or k <= 0 or k % 128 != 0 or n <= 0 or n % 64 != 0:
        return None
    if arch == "gfx938":
        if n == 62080 and m <= 64:
            return "skinny"
        if n == 124160 and m <= 128:
            return "skinny"
        if n == 248320 and m <= 2:
            return "skinny"
        return None
    if arch == "gfx936":
        if n == 248320:
            if (17 <= m <= 31) or (33 <= m <= 48):
                return "skinny"
            if 64 <= m <= 512 and n % 8 == 0:
                return "grouped_bmm"
        return None
    return None


def select_argmax_mode(arch: str, m: int, n: int, k: int) -> str | None:
    """Select fused LM head + argmax strictly for measured-faster regimes."""
    if m <= 0 or k <= 0 or k % 128 != 0 or n <= 0 or n % 64 != 0:
        return None
    if arch == "gfx938":
        if n == 62080 and m <= 64:
            return "skinny"
        if n == 124160 and m <= 128:
            return "skinny"
        if n == 248320 and m <= 2:
            return "skinny"
        return None
    if arch == "gfx936":
        if n == 248320 and ((17 <= m <= 31) or (33 <= m <= 48)):
            return "skinny"
        return None
    return None


def _grouped_bmm_project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    k = weight.shape[1]
    x2 = x.reshape(-1, k)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    rows = x2.shape[0]
    out = x2.new_empty((rows, weight.shape[0]))
    torch.bmm(
        x2.expand(8, -1, -1),
        weight.view(8, -1, k).transpose(1, 2),
        out=out.view(rows, 8, -1).transpose(0, 1),
    )
    return out.reshape(*orig_shape[:-1], weight.shape[0])


def _ensure_custom_ops() -> None:
    if not hasattr(torch.ops, "hcu_das_lm_head") or not hasattr(
        torch.ops.hcu_das_lm_head, "skinny_bf16_gemm"
    ):

        @torch.library.custom_op(
            "hcu_das_lm_head::skinny_bf16_gemm",
            mutates_args=(),
        )
        def _skinny_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            gemm_fn, _ = _load_aiter_skinny()
            assert gemm_fn is not None
            return gemm_fn(x, weight)

        @_skinny_gemm.register_fake
        def _skinny_gemm_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            return x.new_empty((*x.shape[:-1], weight.shape[0]))

    if not hasattr(torch.ops, "hcu_das_lm_head") or not hasattr(
        torch.ops.hcu_das_lm_head, "skinny_bf16_gemm_argmax"
    ):

        @torch.library.custom_op(
            "hcu_das_lm_head::skinny_bf16_gemm_argmax",
            mutates_args=(),
        )
        def _skinny_argmax(
            x: torch.Tensor,
            weight: torch.Tensor,
            valid_n: int,
            vocab_start: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _, argmax_fn = _load_aiter_skinny()
            assert argmax_fn is not None
            return argmax_fn(x, weight, valid_n=valid_n, vocab_start=vocab_start)

        @_skinny_argmax.register_fake
        def _skinny_argmax_fake(
            x: torch.Tensor,
            weight: torch.Tensor,
            valid_n: int,
            vocab_start: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m = x.numel() // weight.shape[1]
            return (
                torch.empty((m,), dtype=torch.float32, device=x.device),
                torch.empty((m,), dtype=torch.int64, device=x.device),
            )


def _is_eligible_bf16_lm_head(
    processor: Any,
    lm_head: Any,
    hidden_states: torch.Tensor,
    embedding_bias: torch.Tensor | None,
    unquantized_types: tuple[type, ...],
    vllm_envs: Any,
) -> bool:
    if not optional_custom_ops_allowed():
        return False
    if getattr(vllm_envs, "VLLM_BATCH_INVARIANT", False):
        return False
    if torch.is_grad_enabled() or embedding_bias is not None:
        return False
    if getattr(processor, "head_dtype", None) not in (None, torch.bfloat16):
        return False
    if not isinstance(getattr(lm_head, "quant_method", None), unquantized_types):
        return False
    weight = getattr(lm_head, "weight", None)
    return (
        isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and weight.ndim == 2
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and isinstance(hidden_states, torch.Tensor)
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.device == weight.device
        and hidden_states.ndim >= 2
        and hidden_states.shape[-1] == weight.shape[1]
    )


def install() -> bool:
    """Wrap Core ``LogitsProcessor`` with selective HCU skinny LM Head dispatch."""
    if not optional_custom_ops_allowed():
        return False
    try:
        import vllm.envs as vllm_envs
        from vllm.model_executor.layers import logits_processor as lp_mod
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )
    except ImportError:
        return False

    lp_cls = getattr(lp_mod, "LogitsProcessor", None)
    if lp_cls is None:
        return False
    if getattr(lp_cls._apply_head, "_hcu_skinny_lm_head", False):
        return True

    _ensure_custom_ops()
    unquantized_types = (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
    orig_apply_head = lp_cls._apply_head
    orig_get_top_tokens = getattr(lp_cls, "get_top_tokens", None)

    @functools.wraps(orig_apply_head)
    def patched_apply_head(self, lm_head, hidden_states, embedding_bias):
        if _is_eligible_bf16_lm_head(
            self, lm_head, hidden_states, embedding_bias, unquantized_types, vllm_envs
        ):
            weight = lm_head.weight
            n, k = weight.shape
            m = hidden_states.numel() // k
            mode = select_gemm_mode(_arch_for(hidden_states.device), m, n, k)
            if mode == "skinny":
                gemm_fn, _ = _load_aiter_skinny()
                if gemm_fn is not None:
                    global _HIT_GEMM_LOGGED
                    if not _HIT_GEMM_LOGGED:
                        _HIT_GEMM_LOGGED = True
                        logger.info(
                            "HCU skinny_lm_head GEMM active (arch=%s, M=%d, N=%d, K=%d)",
                            _arch_for(hidden_states.device),
                            m,
                            n,
                            k,
                        )
                    return torch.ops.hcu_das_lm_head.skinny_bf16_gemm(
                        hidden_states, weight
                    )
            elif mode == "grouped_bmm":
                global _HIT_BMM_LOGGED
                if not _HIT_BMM_LOGGED:
                    _HIT_BMM_LOGGED = True
                    logger.info(
                        "HCU grouped-BMM LM head active (arch=%s, M=%d, N=%d, K=%d)",
                        _arch_for(hidden_states.device),
                        m,
                        n,
                        k,
                    )
                return _grouped_bmm_project(hidden_states, weight)
        return orig_apply_head(self, lm_head, hidden_states, embedding_bias)

    patched_apply_head._hcu_skinny_lm_head = True
    lp_cls._apply_head = patched_apply_head

    if callable(orig_get_top_tokens):

        @functools.wraps(orig_get_top_tokens)
        def patched_get_top_tokens(self, lm_head, hidden_states, embedding_bias=None):
            if (
                self.soft_cap is None
                and self.scale == 1.0
                and _is_eligible_bf16_lm_head(
                    self,
                    lm_head,
                    hidden_states,
                    embedding_bias,
                    unquantized_types,
                    vllm_envs,
                )
            ):
                weight = lm_head.weight
                n, k = weight.shape
                m = hidden_states.numel() // k
                mode = select_argmax_mode(_arch_for(hidden_states.device), m, n, k)
                if mode == "skinny":
                    _, argmax_fn = _load_aiter_skinny()
                    shard = getattr(lm_head, "shard_indices", None)
                    tp_size = int(getattr(lm_head, "tp_size", 1))
                    if argmax_fn is not None and shard is not None and tp_size >= 1:
                        num_added_padded = int(
                            getattr(shard, "num_added_elements_padded", 0)
                        )
                        num_org_padded = int(
                            getattr(shard, "num_org_elements_padded", n)
                        )
                        num_pad = int(getattr(shard, "num_org_vocab_padding", 0))
                        vocab_start = int(getattr(shard, "org_vocab_start_index", 0))
                        org_vocab_size = getattr(self, "org_vocab_size", None)
                        lm_head_org_vocab = getattr(lm_head, "org_vocab_size", None)
                        lm_head_org_padded = getattr(
                            lm_head, "org_vocab_size_padded", None
                        )
                        valid_n = n - num_pad
                        if isinstance(org_vocab_size, int):
                            valid_n = min(valid_n, org_vocab_size - vocab_start)
                        if isinstance(lm_head_org_vocab, int):
                            valid_n = min(valid_n, lm_head_org_vocab - vocab_start)
                        # Require globally rank-invariant admission for TP>1 so
                        # no rank can diverge into fallback while peers enter
                        # tensor_model_parallel_all_gather (including models with
                        # added/LoRA vocab or smaller lm_head.org_vocab_size).
                        tp_uniform_ok = tp_size == 1 or (
                            isinstance(org_vocab_size, int)
                            and isinstance(lm_head_org_vocab, int)
                            and isinstance(lm_head_org_padded, int)
                            and lm_head_org_padded == tp_size * n
                            and min(org_vocab_size, lm_head_org_vocab)
                            > (tp_size - 1) * n
                            and vocab_start % n == 0
                        )
                        if (
                            num_added_padded == 0
                            and num_org_padded == n
                            and tp_uniform_ok
                            and 0 < valid_n <= n
                        ):
                            global _HIT_ARGMAX_LOGGED
                            if not _HIT_ARGMAX_LOGGED:
                                _HIT_ARGMAX_LOGGED = True
                                logger.info(
                                    "HCU skinny_lm_head fused argmax active "
                                    "(arch=%s, M=%d, N=%d, valid_n=%d, K=%d, tp=%d)",
                                    _arch_for(hidden_states.device),
                                    m,
                                    n,
                                    valid_n,
                                    k,
                                    tp_size,
                                )
                            local_vals, global_idxs = (
                                torch.ops.hcu_das_lm_head.skinny_bf16_gemm_argmax(
                                    hidden_states, weight, valid_n, vocab_start
                                )
                            )
                            out_shape = hidden_states.shape[:-1]
                            if tp_size == 1:
                                return global_idxs.reshape(out_shape)
                            local_pair = torch.stack(
                                [local_vals.float(), global_idxs.float()], dim=-1
                            )
                            gathered = lp_mod.tensor_model_parallel_all_gather(
                                local_pair, dim=-1
                            )
                            gathered = gathered.view(m, tp_size, 2)
                            max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
                            top_tokens = gathered[:, :, 1].gather(
                                dim=-1, index=max_rank_idx
                            )
                            return top_tokens.squeeze(-1).to(torch.int64).reshape(out_shape)
            return orig_get_top_tokens(self, lm_head, hidden_states, embedding_bias)

        patched_get_top_tokens._hcu_skinny_lm_head = True
        lp_cls.get_top_tokens = patched_get_top_tokens

    return True
