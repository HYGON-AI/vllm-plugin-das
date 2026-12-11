# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU n-gram integration for the qualified legacy Qwen3-VL V2 worker."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import functools
import os

import torch

from vllm.config import VllmConfig
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.version import __version__
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

if TYPE_CHECKING:
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.states import RequestState


@triton.jit
def _ngram_scan_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int64  [B]  batch_idx -> req_state_idx
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride]  (output)
    scratch_stride,
    L,  # int64 scalar (= max_model_len)
    MIN_N: tl.constexpr,
    MAX_N: tl.constexpr,
    MAX_N_PO2: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    Lp1 = tl.cast(L, tl.int64) + 1

    req_state_idx = tl.load(idx_mapping_ptr + b).to(tl.int64)
    seq_len = tl.load(total_len_ptr + req_state_idx).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    eligible_row = (num_sampled > 0) & (seq_len >= MIN_N)

    scratch_off = b * scratch_stride + blk

    # Ineligible rows, and blocks fully past the last candidate match
    # position, write 0 and exit.
    if not (eligible_row & (blk * BLOCK_L <= seq_len - MIN_N - 1)):
        tl.store(scratch_ptr + scratch_off, tl.zeros((), tl.int64))
        return

    row_off = req_state_idx * token_ids_stride

    # Load the length-MAX_N suffix once into registers.
    suf_iota = tl.arange(0, MAX_N_PO2).to(tl.int64)
    suf_pos = seq_len - MAX_N + suf_iota
    suf_in_range = (suf_iota < MAX_N) & (suf_pos >= 0) & (suf_pos < seq_len)
    suffix = tl.load(
        token_ids_ptr + row_off + suf_pos,
        mask=suf_in_range,
        other=-1,
    ).to(tl.int32)

    pos_iota = tl.arange(0, BLOCK_L).to(tl.int64)
    pos = blk * BLOCK_L + pos_iota  # ascending

    best_score = tl.zeros([BLOCK_L], dtype=tl.int64)

    for n_iter in tl.static_range(MIN_N, MAX_N + 1):
        max_pos_n = seq_len - n_iter - 1
        match = (pos >= 0) & (pos <= max_pos_n)
        for j in tl.static_range(0, n_iter):
            tok = tl.load(
                token_ids_ptr + row_off + (pos + j),
                mask=match,
                other=0,
            ).to(tl.int32)
            suf_idx = (MAX_N - n_iter) + j
            suf_val = tl.sum(tl.where(suf_iota == suf_idx, suffix, 0))
            match = match & (tok == suf_val)

        # Pack (n, pos) so a single max yields longest-n, rightmost-pos.
        cand = n_iter * Lp1 + pos + 1
        best_score = tl.where(match, cand, best_score)

    block_best = tl.max(best_score, axis=0)
    tl.store(scratch_ptr + scratch_off, block_best)


@triton.jit
def _ngram_finalize_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int64  [B]
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    last_sampled_ptr,  # *int64  [max_num_reqs]
    scratch_ptr,  # *int64  [B, scratch_stride]
    scratch_stride,
    drafts_ptr,  # *int64  [B, K]  (output)
    L,
    N_BLOCKS,
    K: tl.constexpr,
    K_PO2: tl.constexpr,
    N_BLOCKS_PO2: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    Lp1 = tl.cast(L, tl.int64) + 1
    NB = tl.cast(N_BLOCKS, tl.int64)

    req_state_idx = tl.load(idx_mapping_ptr + b).to(tl.int64)

    nb_iota = tl.arange(0, N_BLOCKS_PO2).to(tl.int64)
    nb_in_range = nb_iota < NB
    block_scores = tl.load(
        scratch_ptr + b * scratch_stride + nb_iota,
        mask=nb_in_range,
        other=0,
    )
    score = tl.max(block_scores, axis=0)

    seq_len = tl.load(total_len_ptr + req_state_idx).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    last_tok = tl.load(last_sampled_ptr + req_state_idx)

    has_match = score > 0
    s1 = score - 1
    best_n = tl.where(has_match, s1 // Lp1, tl.zeros_like(s1))
    best_pos = tl.where(has_match, s1 - best_n * Lp1, tl.zeros_like(s1))
    draft_start = tl.where(has_match, best_pos + best_n, tl.zeros_like(s1))

    tokens_avail = tl.maximum(seq_len - draft_start, 0)
    write_ok = (num_sampled > 0) & has_match

    row_off = req_state_idx * token_ids_stride
    k_iota = tl.arange(0, K_PO2).to(tl.int64)
    k_in_range = k_iota < K
    gather_idx = tl.minimum(draft_start + k_iota, tl.cast(L, tl.int64) - 1)
    slot_valid = (k_iota < tokens_avail) & write_ok & k_in_range
    gathered = tl.load(
        token_ids_ptr + row_off + gather_idx,
        mask=slot_valid,
        other=0,
    ).to(tl.int64)
    # Invalid slots fall back to the last sampled token; they are verified as
    # ordinary (rejectable) drafts, so the fill value only affects efficiency.
    out = tl.where(slot_valid, gathered, last_tok)
    tl.store(drafts_ptr + b * K + k_iota, out, mask=k_in_range)


class NgramGPUSpeculator(BaseSpeculator):
    """V2-compatible GPU n-gram speculator."""

    supports_mm_inputs = False
    draft_logits = None
    draft_token_confidence_probs = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        if not HAS_TRITON:
            raise RuntimeError("ngram_gpu speculative decoding requires Triton.")
        spec = vllm_config.speculative_config
        assert spec is not None
        assert spec.prompt_lookup_min is not None, (
            "prompt_lookup_min must be configured for ngram_gpu"
        )
        assert spec.prompt_lookup_max is not None, (
            "prompt_lookup_max must be configured for ngram_gpu"
        )
        assert 1 <= spec.prompt_lookup_min <= spec.prompt_lookup_max

        self.vllm_config = vllm_config
        self.device = device
        self.req_states: RequestState | None = None
        self.speculative_config = spec
        self.num_speculative_steps: int = spec.num_speculative_tokens

        self.min_n: int = spec.prompt_lookup_min
        self.max_n: int = spec.prompt_lookup_max

        self.max_num_reqs: int = vllm_config.scheduler_config.max_num_seqs
        self.max_model_len: int = vllm_config.model_config.max_model_len

        L = self.max_model_len
        if L >= 1024:
            self.block_l = 256
        elif L >= 256:
            self.block_l = 128
        elif L >= 64:
            self.block_l = 64
        else:
            self.block_l = max(16, triton.next_power_of_2(max(L, 1)))
        self.n_blocks = triton.cdiv(L, self.block_l)

        self.scratch = torch.zeros(
            (self.max_num_reqs, self.n_blocks), dtype=torch.int64, device=device
        )
        # Batch-ordered draft output, scattered into RequestState.draft_tokens
        # by the model runner (same contract as the model-based speculators).
        self.drafts = torch.zeros(
            (self.max_num_reqs, self.num_speculative_steps),
            dtype=torch.int64,
            device=device,
        )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        del cudagraph_mode

    def capture(self) -> None:
        return None

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        if dummy_run:
            return self.drafts[:num_reqs]

        req_states = self.req_states
        assert req_states is not None
        token_ids = req_states.all_token_ids.gpu
        idx_mapping = input_batch.idx_mapping

        _ngram_scan_kernel[(num_reqs, self.n_blocks)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            req_states.total_len.gpu,
            num_sampled,
            self.scratch,
            self.scratch.stride(0),
            self.max_model_len,
            self.min_n,
            self.max_n,
            max(1, triton.next_power_of_2(self.max_n)),
            self.block_l,
            num_warps=4,
            num_stages=2,
        )

        _ngram_finalize_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            req_states.total_len.gpu,
            num_sampled,
            last_sampled.view(-1),
            self.scratch,
            self.scratch.stride(0),
            self.drafts,
            self.max_model_len,
            self.n_blocks,
            self.num_speculative_steps,
            max(1, triton.next_power_of_2(self.num_speculative_steps)),
            max(1, triton.next_power_of_2(self.n_blocks)),
            num_warps=2,
            num_stages=1,
        )
        return self.drafts[:num_reqs]



_QUALIFIED_CORE = "0.28.1+das.29071fe.dtk2610"
_QUALIFIED_BINARY = "ba32c8acf571613fc96c76e4cb23ba8bfe8eabd94d87ff723db86897bfb5cd70"
_WORKER_PATH = "vllm_hcu.models.qwen3_vl_worker.Qwen3VLWorker"
_SCHEDULER_PATH = "vllm_hcu.models.qwen3_vl_scheduler.PhaseGatedNgramScheduler"


def _gfx946_profile():
    from vllm_hcu.v1.attention.backends.qwen3_vl_gfx946 import opted_in

    return opted_in() and __version__ in {
        "0.28.1+das.b95ba2d.dtk2704",
        "0.28.1+dtk2704.torch2130.2612021820.gb95ba2",
    }


def requested(config) -> bool:
    if os.getenv("VLLM_HCU_QWEN3_VL_NGRAM_V2") != "1":
        return False
    gfx946 = _gfx946_profile()
    if not gfx946 and __version__ != _QUALIFIED_CORE:
        return False
    spec = getattr(config, "speculative_config", None)
    if getattr(spec, "method", None) != "ngram_gpu":
        return False
    model = config.model_config
    target_model = getattr(spec, "target_model_config", None)
    model_type = getattr(model.hf_config, "model_type", None)
    root_type = getattr(getattr(target_model, "hf_config", None), "model_type", None)
    # Core rebuilds VllmConfig around the VL text subconfig before its
    # architectures are populated. Derive the validated geometry from
    # the original speculative target in that nested construction.
    geometry = target_model if model_type == "qwen3_vl_text" else model
    parallel = config.parallel_config
    return (
        (model_type == "qwen3_vl"
         or (model_type == "qwen3_vl_text" and root_type == "qwen3_vl"))
        and model.dtype == torch.bfloat16
        and not getattr(model, "enable_sleep_mode", False)
        and (geometry.get_num_attention_heads(parallel), geometry.get_num_kv_heads(parallel),
             geometry.get_head_size()) == (32, 8, 128)
        and 0 < model.max_model_len <= 8192
        and 1 <= config.scheduler_config.max_num_seqs <= 256
        and config.scheduler_config.scheduler_cls == _SCHEDULER_PATH
        and parallel.worker_cls == _WORKER_PATH
        and getattr(config.attention_config.backend, "name", None) == "FLASH_ATTN"
        and 1 <= spec.num_speculative_tokens <= (3 if gfx946 else 1)
        and 1 <= spec.prompt_lookup_min <= spec.prompt_lookup_max <= 5
        and getattr(spec, "rejection_sample_method", "standard") == "standard"
        and not getattr(spec, "enable_adaptive_verification", False)
        and config.cache_config.cache_dtype == "fp8_e4m3"
        and not getattr(config.cache_config, "calculate_kv_scales", False)
        and parallel.tensor_parallel_size == parallel.pipeline_parallel_size
        == parallel.data_parallel_size == parallel.prefill_context_parallel_size
        == parallel.decode_context_parallel_size == 1
        and os.getenv("VLLM_KV_CACHE_LAYOUT") in ("HND", "LBHNC")
        and os.getenv("VLLM_HCU_USE_FLASH_ATTN_VARLEN") == "1"
        and os.getenv("VLLM_HCU_E4M3_SEGMENTED_PREFILL") == "1"
        and os.getenv("HCU_VLLM_QWEN3_VL_NATIVE_LOOKAHEAD") == "1"
        and (
            getattr(config.cache_config, "block_size", None) == 128 if gfx946 else (
                os.getenv("HCU_VLLM_QWEN3_VL_PADDED_DECODE") != "1"
                and os.getenv("PA_PARTITION_SIZE") == "512"
                and os.getenv("PA_REFACTORING_DISABLE", "0") == "0"
                and os.getenv("HCU_VLLM_QWEN3_VL_E4M3_64BIT_PA_BINARY") == _QUALIFIED_BINARY
            )
        )
    )


def install_factory():
    from vllm.v1.worker.gpu import model_runner

    original = model_runner.init_speculator
    if getattr(original, "_hcu_qwen3_vl_ngram", False):
        return

    @functools.wraps(original)
    def factory(config, device):
        if requested(config):
            if _gfx946_profile():
                from vllm_hcu.v1.attention.backends.qwen3_vl_gfx946 import native_binary

                if not native_binary():
                    raise RuntimeError("Qwen3-VL V2 n-gram requires the pinned gfx946 FlashAttention")
            else:
                from vllm_hcu.v1.attention.backends.qwen3_vl_e4m3 import is_gfx938, native_binary

                if not is_gfx938() or not native_binary():
                    raise RuntimeError("Qwen3-VL V2 n-gram requires the qualified gfx938 FlashAttention")
            return NgramGPUSpeculator(config, device)
        return original(config, device)

    factory._hcu_qwen3_vl_ngram = True
    model_runner.init_speculator = factory


def bind_request_state(speculator, state):
    from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor

    if not isinstance(speculator, NgramGPUSpeculator):
        raise RuntimeError("The qualified legacy GPU n-gram factory was not installed")
    if not _gfx946_profile():
        state.all_token_ids = StagedWriteTensor(
            (state.max_num_reqs, state.max_model_len), dtype=torch.int32, device=state.device,
        )
    elif getattr(getattr(state, "all_token_ids", None), "gpu", None) is None:
        raise RuntimeError("Qwen3-VL gfx946 V2 n-gram requires Core's resident token history")
    speculator.req_states = state



def verify_model_attention(model):
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backend import AttentionType

    layers = [
        layer for layer in model.modules()
        if isinstance(layer, Attention) and layer.attn_type == AttentionType.DECODER
    ]
    if not layers:
        raise RuntimeError("Qwen3-VL Q1-probability verification requires decoder attention")
    gfx946 = _gfx946_profile()
    backend_flag = "_qwen3_vl_gfx946" if gfx946 else "_qwen3_vl_q1_verification"
    scales = []
    for layer in layers:
        if not getattr(layer.impl, backend_flag, False):
            raise RuntimeError("Qwen3-VL n-gram requires the configured E4M3 backend")
        layer_scales = (layer._q_scale, layer._k_scale, layer._v_scale) if gfx946 else (
            layer._k_scale, layer._v_scale,
        )
        for scale in layer_scales:
            if scale.dtype != torch.float32 or scale.device.type != "cuda" or scale.numel() != 1:
                raise RuntimeError("Qwen3-VL n-gram requires scalar FP32 CUDA attention scales")
            scales.append(scale.reshape(()))
    values = torch.stack(scales)
    valid = torch.isfinite(values) & (values > 0) if gfx946 else values == 1.0
    if not valid.all().item():
        raise RuntimeError("Qwen3-VL n-gram received invalid attention scales")
