# SPDX-License-Identifier: Apache-2.0
"""Pure-HIP gfx936 skinny BF16 LM Head & fused Draft LM Head + Argmax for Qwen4."""

from __future__ import annotations

import ctypes
import functools
import logging
import os
import subprocess
from pathlib import Path

import torch

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)


def _default_lib_path() -> Path:
    return Path(
        os.environ.get(
            "VLLM_HCU_SKINNY_LM_HEAD_LIB",
            "~/.local/lib/vllm-hcu/libskinny_lm_head_v1.so",
        )
    ).expanduser()


@functools.lru_cache(maxsize=1)
def _load_skinny_lm_head_lib():
    if os.environ.get("VLLM_HCU_SKINNY_LM_HEAD", "1") == "0":
        return None
    lib_path = _default_lib_path()
    if not lib_path.is_file():
        build_sh = Path(__file__).resolve().parent / "csrc" / "skinny_lm_head" / "build.sh"
        if build_sh.is_file():
            try:
                subprocess.run(
                    ["bash", str(build_sh), str(lib_path)],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            except Exception as exc:
                logger.warning("Failed to build skinny_lm_head (%s): %s", build_sh, exc)
                return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        gemm_fn = lib.skinny_mmac_bk128_gemm_launch
        gemm_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        gemm_fn.restype = ctypes.c_int

        argmax_fn = lib.skinny_mmac_bk128_argmax_launch
        argmax_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        argmax_fn.restype = ctypes.c_int
    except (OSError, AttributeError) as exc:
        logger.warning("Failed to load skinny_lm_head (%s): %s", lib_path, exc)
        return None

    logger.info("Qwen4 enabled pure-HIP skinny_lm_head + fused argmax (%s)", lib_path)
    return gemm_fn, argmax_fn


def _select_gemm_variant(M: int, N: int) -> int:
    """Return HIP BK=128 variant (>0) when pure-HIP beats hipBLASLt, else 0."""
    # Measured on Hygon BW (gfx936), K=2048:
    # - N <= 160000 (e.g. TP=2 N=124160): HIP wins across M=1..64 (440-500us vs 612-645us).
    # - N > 160000 (e.g. TP=1 N=248320): hipBLASLt hits 741-875us for M<=16 & M==32,
    #   but hits 2x/3x cliffs (1684-2581us) at M in [17..31] and [33..80] where HIP hits 914-987us!
    if N <= 160000:
        if M <= 16:
            return 1  # BM=16, BN=64 (440-456us vs 612-621us)
        if M <= 32:
            return 3  # BM=32, BN=64 (462-474us vs 623-631us)
        if M <= 48:
            return 5  # BM=48, BN=64 (489-498us vs 634-637us)
        return 0
    else:
        if 17 <= M <= 31:
            return 4  # BM=32, BN=128 (914us vs 1684us)
        if 33 <= M <= 48:
            return 5  # BM=48, BN=64 (968us vs 1735us)
        if 49 <= M <= 64:
            return 7  # BM=64, BN=64 (vs 1734us)
        if 65 <= M <= 80:
            return 9  # BM=80, BN=64 (1746us vs 2581us)
        return 0


def _select_argmax_cfg(M: int, N: int) -> tuple[int, int]:
    """Return (variant, G) when fused HIP argmax beats F.linear+max, else (0, 0)."""
    if N <= 160000:
        if M <= 16:
            return 1, 128
        if M <= 32:
            return 3, 128
        if M <= 48:
            return 5, 512
        return 0, 0
    else:
        if 6 <= M <= 16:
            return 1, 128  # 862us vs 903-921us
        if 17 <= M <= 32:
            return 3, 128  # 883us vs 982-1760us
        if 33 <= M <= 48:
            return 5, 512  # 981us vs 1866-1896us
        return 0, 0


def _register_custom_ops(gemm_fn, argmax_fn) -> None:
    if not hasattr(torch.ops, "hcu_das_qwen4") or not hasattr(
        torch.ops.hcu_das_qwen4, "skinny_lm_head_gemm"
    ):

        @torch.library.custom_op(
            "hcu_das_qwen4::skinny_lm_head_gemm",
            mutates_args=(),
        )
        def _skinny_lm_head_gemm(
            x: torch.Tensor,
            weight: torch.Tensor,
            variant: int,
        ) -> torch.Tensor:
            orig_shape = x.shape
            K = weight.shape[1]
            N = weight.shape[0]
            x2 = x.reshape(-1, K).contiguous()
            M = x2.shape[0]
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            rc = gemm_fn(
                x2.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                M,
                N,
                K,
                variant,
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"skinny_mmac_bk128_gemm_launch failed: rc={rc}")
            return out.reshape(*orig_shape[:-1], N)

        @_skinny_lm_head_gemm.register_fake
        def _skinny_lm_head_gemm_fake(
            x: torch.Tensor,
            weight: torch.Tensor,
            variant: int,
        ) -> torch.Tensor:
            return x.new_empty((*x.shape[:-1], weight.shape[0]))

    if not hasattr(torch.ops, "hcu_das_qwen4") or not hasattr(
        torch.ops.hcu_das_qwen4, "skinny_lm_head_argmax"
    ):

        @torch.library.custom_op(
            "hcu_das_qwen4::skinny_lm_head_argmax",
            mutates_args=(),
        )
        def _skinny_lm_head_argmax(
            x: torch.Tensor,
            weight: torch.Tensor,
            valid_n: int,
            vocab_start: int,
            variant: int,
            grid_g: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            K = weight.shape[1]
            x2 = x.reshape(-1, K).contiguous()
            M = x2.shape[0]
            part_vals = torch.empty((M, grid_g), dtype=torch.float32, device=x.device)
            part_idxs = torch.empty((M, grid_g), dtype=torch.int32, device=x.device)
            out_vals = torch.empty((M,), dtype=torch.float32, device=x.device)
            out_idxs = torch.empty((M,), dtype=torch.int64, device=x.device)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            rc = argmax_fn(
                x2.data_ptr(),
                weight.data_ptr(),
                part_vals.data_ptr(),
                part_idxs.data_ptr(),
                out_vals.data_ptr(),
                out_idxs.data_ptr(),
                M,
                valid_n,
                K,
                grid_g,
                vocab_start,
                variant,
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"skinny_mmac_bk128_argmax_launch failed: rc={rc}")
            return out_vals, out_idxs

        @_skinny_lm_head_argmax.register_fake
        def _skinny_lm_head_argmax_fake(
            x: torch.Tensor,
            weight: torch.Tensor,
            valid_n: int,
            vocab_start: int,
            variant: int,
            grid_g: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            M = x.numel() // weight.shape[1]
            return (
                x.new_empty((M,), dtype=torch.float32),
                x.new_empty((M,), dtype=torch.int64),
            )


def _is_eligible_bf16_lm_head(
    logits_processor,
    lm_head,
    hidden_states: torch.Tensor,
    embedding_bias: torch.Tensor | None,
) -> bool:
    if embedding_bias is not None:
        return False
    if (
        logits_processor.head_dtype is not None
        and logits_processor.head_dtype != hidden_states.dtype
    ):
        return False
    weight = getattr(lm_head, "weight", None)
    if (
        weight is None
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or not weight.is_contiguous()
    ):
        return False
    N, K = weight.shape
    return (
        N >= 65536
        and hidden_states.shape[-1] == K
        and K % 128 == 0
    )


def install_skinny_lm_head() -> None:
    """Patch LogitsProcessor._apply_head and .get_top_tokens with pure-HIP MMAC kernels."""
    if os.environ.get("VLLM_HCU_SKINNY_LM_HEAD", "1") == "0":
        return
    loaded = _load_skinny_lm_head_lib()
    if loaded is None:
        return
    gemm_fn, argmax_fn = loaded
    _register_custom_ops(gemm_fn, argmax_fn)

    from vllm.distributed import tensor_model_parallel_all_gather
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    if getattr(LogitsProcessor._apply_head, "_hcu_skinny_lm_head", False):
        return

    orig_apply_head = LogitsProcessor._apply_head
    orig_get_top_tokens = LogitsProcessor.get_top_tokens

    @functools.wraps(orig_apply_head)
    def patched_apply_head(self, lm_head, hidden_states, embedding_bias):
        if _is_eligible_bf16_lm_head(self, lm_head, hidden_states, embedding_bias):
            weight = lm_head.weight
            M = hidden_states.numel() // weight.shape[1]
            variant = _select_gemm_variant(M, weight.shape[0])
            if variant > 0:
                return torch.ops.hcu_das_qwen4.skinny_lm_head_gemm(
                    hidden_states, weight, variant
                )
        return orig_apply_head(self, lm_head, hidden_states, embedding_bias)

    @functools.wraps(orig_get_top_tokens)
    def patched_get_top_tokens(
        self,
        lm_head,
        hidden_states,
        embedding_bias=None,
    ):
        if (
            self.soft_cap is None
            and self.scale == 1.0
            and _is_eligible_bf16_lm_head(self, lm_head, hidden_states, embedding_bias)
        ):
            weight = lm_head.weight
            N, K = weight.shape
            M = hidden_states.numel() // K
            variant, grid_g = _select_argmax_cfg(M, N)
            if variant > 0:
                num_pad = lm_head.shard_indices.num_org_vocab_padding
                valid_n = N - num_pad
                vocab_start = lm_head.shard_indices.org_vocab_start_index
                local_max_vals, global_indices = (
                    torch.ops.hcu_das_qwen4.skinny_lm_head_argmax(
                        hidden_states, weight, valid_n, vocab_start, variant, grid_g
                    )
                )
                tp_size = lm_head.tp_size
                if tp_size == 1:
                    return global_indices
                local_pair = torch.stack(
                    [local_max_vals, global_indices.float()], dim=-1
                )
                gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
                gathered = gathered.view(M, tp_size, 2)
                max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
                top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
                return top_tokens.squeeze(-1).to(torch.int64)
        return orig_get_top_tokens(self, lm_head, hidden_states, embedding_bias)

    patched_apply_head._hcu_skinny_lm_head = True
    patched_get_top_tokens._hcu_skinny_lm_head = True
    LogitsProcessor._apply_head = patched_apply_head
    LogitsProcessor.get_top_tokens = patched_get_top_tokens
    logger.info("Qwen4 patched LogitsProcessor.{_apply_head,get_top_tokens} -> pure-HIP skinny_lm_head")
