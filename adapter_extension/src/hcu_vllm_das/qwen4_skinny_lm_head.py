# SPDX-License-Identifier: Apache-2.0
"""Pure-HIP gfx936 skinny BF16 LM Head & fused Draft LM Head + Argmax for Qwen4."""

from __future__ import annotations

import atexit
import ctypes
import functools
import logging
import os
import subprocess
import threading
from pathlib import Path

import torch

from .environment import qwen4_optional_ops_enabled

logger = logging.getLogger("vllm.hcu_das_skinny_lm_head")

_TLS = threading.local()
_DP2_LM_HEAD_COMM = None
_DP2_LM_HEAD_INIT_ATTEMPTED = False
_DP2_LM_HEAD_HIT_LOGGED = False


def _default_lib_path() -> Path:
    return Path(
        os.environ.get(
            "VLLM_HCU_SKINNY_LM_HEAD_LIB",
            "~/.local/lib/vllm-hcu/libskinny_lm_head_v1.so",
        )
    ).expanduser()


@functools.lru_cache(maxsize=1)
def _load_aiter_skinny_lm_head():
    """Prefer the aiter gfx936 skinny LM-head ops shipped by the image.

    An explicit ``VLLM_HCU_SKINNY_LM_HEAD_LIB`` keeps the old ctypes loader
    (and is the rollback switch for images without the aiter module).
    """
    if not qwen4_optional_ops_enabled():
        return None
    if os.environ.get("VLLM_HCU_SKINNY_LM_HEAD", "1") == "0":
        return None
    if os.environ.get("VLLM_HCU_SKINNY_LM_HEAD_AITER", "1") == "0":
        return None
    if os.environ.get("VLLM_HCU_SKINNY_LM_HEAD_LIB"):
        return None
    try:
        import aiter

        root = Path(aiter.__file__).resolve().parent
        module_path = root / "jit" / "module_skinny_lm_head.so"
        if not module_path.is_file():
            return None
        from aiter.ops import skinny_lm_head as aiter_skinny

        gemm_fn = getattr(aiter_skinny, "skinny_bf16_gemm", None)
        argmax_fn = getattr(aiter_skinny, "skinny_bf16_gemm_argmax", None)
        if not (callable(gemm_fn) and callable(argmax_fn)):
            return None
        logger.info(
            "Qwen4 enabled aiter skinny_lm_head + fused argmax (%s)",
            module_path,
        )
        return gemm_fn, argmax_fn, aiter_skinny
    except Exception as exc:
        logger.warning(
            "Failed to load aiter skinny_lm_head (%s); falling back to ctypes",
            exc,
        )
        return None


@functools.lru_cache(maxsize=1)
def _load_skinny_lm_head_lib():
    if not qwen4_optional_ops_enabled():
        return None
    if os.environ.get("VLLM_HCU_SKINNY_LM_HEAD", "1") == "0":
        return None
    aiter_skinny = _load_aiter_skinny_lm_head()
    if aiter_skinny is not None:
        return aiter_skinny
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
    return gemm_fn, argmax_fn, None


def _select_gemm_variant(M: int, N: int) -> int:
    """Return HIP BK=128 variant (>0) when pure-HIP beats hipBLASLt, else 0."""
    if M <= 0:
        return 0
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
    if M <= 0:
        return 0, 0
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


def _register_custom_ops(gemm_fn, argmax_fn, aiter_skinny=None) -> None:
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
            if aiter_skinny is not None:
                out = gemm_fn(x2, weight, None, variant)
                return out.reshape(*orig_shape[:-1], N)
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
            if aiter_skinny is not None:
                out_vals, out_idxs = argmax_fn(
                    x2,
                    weight,
                    valid_n=valid_n,
                    vocab_start=vocab_start,
                    variant=variant,
                    grid_g=grid_g,
                )
                return out_vals, out_idxs.to(torch.int64)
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
    from vllm import envs
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    # Core owns invariant projection for both logits and token selection.
    if (
        envs.VLLM_BATCH_INVARIANT
        or embedding_bias is not None
        or hidden_states.numel() == 0
        or type(getattr(lm_head, "quant_method", None)) is not UnquantizedEmbeddingMethod
    ):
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
        N in (124160, 248320)
        and hidden_states.shape[-1] == K
        and K == 2048
    )


def _can_split_vocab(valid_n: int) -> bool:
    return valid_n >= 131072 and valid_n % 256 == 0


def _can_init_dp2_lm_head_comm(speculator) -> bool:
    """Use only rank-uniform model/config facts before collective IPC setup."""
    from vllm import envs
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    model = getattr(speculator, "model", None)
    processor = getattr(model, "logits_processor", None)
    head = getattr(model, "lm_head", None)
    if (
        not getattr(speculator, "use_local_argmax_reduction", False)
        or getattr(speculator, "dp_size", 1) != 2
        or envs.VLLM_BATCH_INVARIANT
        or os.getenv("VLLM_HCU_DP_VOCAB_SPLIT_LM_HEAD", "1") == "0"
        or os.getenv("VLLM_HCU_IPC_AGRS", "1") == "0"
        or not getattr(processor, "_hcu_skinny_lm_head", False)
        or getattr(head, "tp_size", None) != 1
        or type(getattr(head, "quant_method", None)) is not UnquantizedEmbeddingMethod
        or processor.soft_cap is not None
        or processor.scale != 1.0
        or processor.head_dtype not in (None, torch.bfloat16)
    ):
        return False
    weight = getattr(head, "weight", None)
    if weight is None or weight.dtype != torch.bfloat16 or weight.shape != (248320, 2048):
        return False
    valid_n = weight.shape[0] - head.shard_indices.num_org_vocab_padding
    return _can_split_vocab(valid_n)


def _init_dp2_lm_head_comm(device: torch.device):
    """Pre-initialize a dedicated 2-GPU HSW IPC comm on the DP group before graph capture."""
    global _DP2_LM_HEAD_COMM, _DP2_LM_HEAD_INIT_ATTEMPTED
    if _DP2_LM_HEAD_INIT_ATTEMPTED:
        return _DP2_LM_HEAD_COMM
    _DP2_LM_HEAD_INIT_ATTEMPTED = True

    if os.environ.get("VLLM_HCU_DP_VOCAB_SPLIT_LM_HEAD", "1") == "0":
        return None
    if os.environ.get("VLLM_HCU_IPC_AGRS", "1") == "0":
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    try:
        from vllm.distributed.parallel_state import (
            get_dp_group,
            in_the_same_node_as,
        )
        from .qwen4_ipc_agrs import IpcAgRs2Gpu, _load_ipc_agrs_lib

        dp_group = get_dp_group()
        if dp_group.world_size != 2:
            return None
        if not all(in_the_same_node_as(dp_group.cpu_group, source_rank=0)):
            return None
        ipc_lib = _load_ipc_agrs_lib()
        if ipc_lib is None:
            return None
        comm = IpcAgRs2Gpu(
            ipc_lib,
            dp_group.cpu_group,
            device,
            region_bytes=2 * 1024 * 1024,
        )
    except Exception as exc:
        logger.warning("Failed to init DP2 HSW IPC vocab-split lm_head comm: %s", exc)
        return None

    _DP2_LM_HEAD_COMM = comm
    atexit.register(comm.close)
    logger.info(
        "Qwen4 enabled DP2 HSW IPC vocab-split Draft lm_head (rank=%d, region=2 MB)",
        comm.rank,
    )
    return comm


def _install_dp2_draft_lockstep_hooks() -> None:
    """Mark lockstep FULL-graph scopes without overriding Core's sampling policy."""
    try:
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
            TargetDependentARSpeculator,
        )
    except Exception as exc:
        logger.debug("Skipping DP2 draft vocab-split hooks: %s", exc)
        return

    if getattr(TargetDependentARSpeculator.capture, "_hcu_dp2_lm_head", False):
        return

    orig_capture = TargetDependentARSpeculator.capture
    orig_prefill = TargetDependentARSpeculator._prefill
    orig_generate_draft = TargetDependentARSpeculator._generate_draft

    @functools.wraps(orig_capture)
    def patched_capture(self, *args, **kwargs):
        # Local argmax bypasses Core's confidence update for adaptive verification.
        if _can_init_dp2_lm_head_comm(self):
            _init_dp2_lm_head_comm(self.device)
        return orig_capture(self, *args, **kwargs)

    @functools.wraps(orig_prefill)
    def patched_prefill(
        self,
        num_reqs,
        num_tokens,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        mm_inputs=None,
        skip_sample=False,
    ):
        # Note: SpeculatorCudaGraphManager.capture calls forward_fn(CUDAGraphMode.NONE)
        # inside `with torch.cuda.graph(...)` for FULL graph capture, whereas PIECEWISE
        # capture only captures compiled regions inside `_run_model` (never `sample_draft`).
        # Therefore `torch.cuda.is_current_stream_capturing()` uniquely identifies lockstep
        # FULL-graph capture of `_prefill` / `_generate_draft`.
        enable = (
            torch.cuda.is_current_stream_capturing()
            and not skip_sample
            and _DP2_LM_HEAD_COMM is not None
        )
        if not enable:
            return orig_prefill(
                self,
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                mm_inputs,
                skip_sample,
            )
        prev = getattr(_TLS, "dp2_lockstep_draft_full", False)
        _TLS.dp2_lockstep_draft_full = True
        try:
            return orig_prefill(
                self,
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                mm_inputs,
                skip_sample,
            )
        finally:
            _TLS.dp2_lockstep_draft_full = prev

    @functools.wraps(orig_generate_draft)
    def patched_generate_draft(
        self,
        num_reqs,
        num_tokens_padded,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode,
        num_speculative_steps,
    ):
        enable = (
            torch.cuda.is_current_stream_capturing()
            and _DP2_LM_HEAD_COMM is not None
        )
        if not enable:
            return orig_generate_draft(
                self,
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                num_speculative_steps,
            )
        prev = getattr(_TLS, "dp2_lockstep_draft_full", False)
        _TLS.dp2_lockstep_draft_full = True
        try:
            return orig_generate_draft(
                self,
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                num_speculative_steps,
            )
        finally:
            _TLS.dp2_lockstep_draft_full = prev

    patched_capture._hcu_dp2_lm_head = True
    TargetDependentARSpeculator.capture = patched_capture
    TargetDependentARSpeculator._prefill = patched_prefill
    TargetDependentARSpeculator._generate_draft = patched_generate_draft


def _bind_qwen4_processor(model_cls, processor_cls, apply_head, get_top_tokens):
    init = model_cls.__init__
    if getattr(init, "_hcu_skinny_lm_head", False):
        return

    @functools.wraps(init)
    def init_with_skinny(self, *args, **kwargs):
        init(self, *args, **kwargs)
        processor = getattr(self, "logits_processor", None)
        if type(processor) is processor_cls:
            processor._apply_head = apply_head.__get__(processor)
            processor.get_top_tokens = get_top_tokens.__get__(processor)
            processor._hcu_skinny_lm_head = True

    init_with_skinny._hcu_skinny_lm_head = True
    model_cls.__init__ = init_with_skinny


def install_skinny_lm_head() -> None:
    """Patch LogitsProcessor._apply_head and .get_top_tokens with pure-HIP MMAC kernels."""
    if os.environ.get("VLLM_HCU_SKINNY_LM_HEAD", "1") == "0":
        return
    loaded = _load_skinny_lm_head_lib()
    if loaded is None:
        return
    gemm_fn, argmax_fn, aiter_skinny = loaded
    global _select_gemm_variant, _select_argmax_cfg
    if aiter_skinny is not None:
        _select_gemm_variant = getattr(
            aiter_skinny, "select_skinny_gemm_variant", _select_gemm_variant
        )
        _select_argmax_cfg = getattr(
            aiter_skinny, "select_skinny_argmax_cfg", _select_argmax_cfg
        )
    _register_custom_ops(gemm_fn, argmax_fn, aiter_skinny)

    from vllm.distributed import tensor_model_parallel_all_gather
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from vllm.models.qwen4_exp.amd.model import Qwen4ExpForCausalLM
    from vllm.models.qwen4_exp.amd.mtp import Qwen4ExpMTP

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
            num_pad = lm_head.shard_indices.num_org_vocab_padding
            valid_n = N - num_pad
            vocab_start = lm_head.shard_indices.org_vocab_start_index
            tp_size = lm_head.tp_size

            # DP2 lockstep FULL-graph Draft lm_head: split vocab across both DP ranks
            # via 2-GPU HSW IPC AG (~480us vs ~862us, 100% bit-exact, -1.14ms/step for MTP3).
            if (
                tp_size == 1
                and _DP2_LM_HEAD_COMM is not None
                and getattr(_TLS, "dp2_lockstep_draft_full", False)
                and _can_split_vocab(valid_n)
                and 1 <= M <= 24
            ):
                half = valid_n // 2
                m_all = 2 * M
                dp_variant, dp_grid_g = _select_argmax_cfg(m_all, half)
                if dp_variant > 0:
                    x2 = hidden_states.reshape(M, K)
                    comm = _DP2_LM_HEAD_COMM
                    if comm.can_all_gather([x2], [M, M]):
                        global _DP2_LM_HEAD_HIT_LOGGED
                        if not _DP2_LM_HEAD_HIT_LOGGED:
                            logger.info(
                                "Qwen4 DP2 vocab-split Draft lm_head HIT (M_local=%d, M_all=%d, half_N=%d, variant=%d, capturing=%s)",
                                M,
                                m_all,
                                half,
                                dp_variant,
                                torch.cuda.is_current_stream_capturing(),
                            )
                            _DP2_LM_HEAD_HIT_LOGGED = True
                        x_all = comm.all_gatherv([x2], [M, M])[0]
                        local_offset = 0 if comm.rank == 0 else half
                        w_half = weight.narrow(0, local_offset, half)
                        ov, oi = torch.ops.hcu_das_qwen4.skinny_lm_head_argmax(
                            x_all,
                            w_half,
                            half,
                            vocab_start + local_offset,
                            dp_variant,
                            dp_grid_g,
                        )
                        va, ia = comm.all_gatherv(
                            [
                                ov.view(m_all, 1),
                                oi.to(torch.int32).view(m_all, 1),
                            ],
                            [m_all, m_all],
                        )
                        s0 = comm.rank * M
                        s1 = m_all + s0
                        v0, i0 = va[s0 : s0 + M, 0], ia[s0 : s0 + M, 0]
                        v1, i1 = va[s1 : s1 + M, 0], ia[s1 : s1 + M, 0]
                        return torch.where(v0 >= v1, i0, i1).to(torch.int64)

            variant, grid_g = _select_argmax_cfg(M, N)
            if variant > 0:
                local_max_vals, global_indices = (
                    torch.ops.hcu_das_qwen4.skinny_lm_head_argmax(
                        hidden_states, weight, valid_n, vocab_start, variant, grid_g
                    )
                )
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

    for cls in (Qwen4ExpForCausalLM, Qwen4ExpMTP):
        _bind_qwen4_processor(
            cls, LogitsProcessor, patched_apply_head, patched_get_top_tokens
        )
    _install_dp2_draft_lockstep_hooks()
    logger.info("Enabled skinny_lm_head for Qwen4 target and MTP instances")
