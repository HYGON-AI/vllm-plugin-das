# SPDX-License-Identifier: Apache-2.0
"""Pure-HIP pre-graph CPU metadata acceleration for Qwen4-35B-A3B."""

from __future__ import annotations

import ctypes
import functools
import logging
import os
import subprocess
from pathlib import Path

import torch

from .environment import qwen4_optional_ops_enabled

logger = logging.getLogger("vllm.hcu_das_fast_metadata")


def _default_lib_path() -> Path:
    return Path(
        os.environ.get(
            "VLLM_HCU_FAST_METADATA_LIB",
            "~/.local/lib/vllm-hcu/libfast_metadata_v1.so",
        )
    ).expanduser()


@functools.lru_cache(maxsize=1)
def _load_fast_metadata_lib():
    if not qwen4_optional_ops_enabled():
        return None
    if os.environ.get("VLLM_HCU_FAST_METADATA", "1") == "0":
        return None
    lib_path = _default_lib_path()
    if not lib_path.is_file():
        build_sh = Path(__file__).resolve().parent / "csrc" / "fast_metadata" / "build.sh"
        if build_sh.is_file():
            try:
                subprocess.run(
                    ["bash", str(build_sh), str(lib_path)],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            except Exception as exc:
                logger.warning("Failed to build fast_metadata (%s): %s", build_sh, exc)
                return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.prepare_ngram_context_launch.argtypes = (
            [ctypes.c_void_p, ctypes.c_int32]
            + [ctypes.c_void_p] * 5
            + [ctypes.c_int32] * 4
            + [ctypes.c_int64, ctypes.c_void_p]
        )
        lib.prepare_ngram_context_launch.restype = ctypes.c_int

        lib.build_qsa_metadata_hip_launch.argtypes = (
            [ctypes.c_void_p] * 9
            + [ctypes.c_int64] * 2
            + [ctypes.c_int32] * 8
            + [ctypes.c_void_p]
        )
        lib.build_qsa_metadata_hip_launch.restype = ctypes.c_int

        lib.fill_short_conv_spec_metadata_launch.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_int64] * 2
            + [ctypes.c_int32] * 5
            + [ctypes.c_void_p]
        )
        lib.fill_short_conv_spec_metadata_launch.restype = ctypes.c_int
    except (OSError, AttributeError) as exc:
        logger.warning("Failed to load fast_metadata (%s): %s", lib_path, exc)
        return None

    logger.info("Qwen4 loaded pure-HIP fast_metadata kernels (%s)", lib_path)
    return lib


def install_fast_metadata() -> None:
    """Install all three pre-graph pure-HIP metadata patches."""
    if os.environ.get("VLLM_HCU_FAST_METADATA", "1") == "0":
        return
    lib = _load_fast_metadata_lib()
    if lib is None:
        return

    _install_fast_ngram_context(lib)
    _install_fast_qsa_metadata(lib)
    _install_fast_short_conv_metadata(lib)


def install_ple_graph_boundaries() -> None:
    """Keep PLE's persistent request boundaries valid across graph replays."""
    from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState

    prepare = Qwen4ExpModelState.prepare_inputs
    if getattr(prepare, "_hcu_ple_graph_boundaries", False):
        return

    @functools.wraps(prepare)
    def prepare_inputs(self, input_batch, req_states):
        inputs = prepare(self, input_batch, req_states)
        if self.uses_ngram_embedding:
            # A piecewise graph captured with more requests binary-searches
            # the full captured extent. Make unused requests zero-length.
            # Broadcast the device value without synchronizing to the host.
            loc = self.ple_query_start_loc
            end = input_batch.num_reqs_after_padding
            if end + 1 < loc.shape[0]:
                loc[end + 1 :].copy_(loc[end : end + 1])
        return inputs

    prepare_inputs._hcu_ple_graph_boundaries = True
    Qwen4ExpModelState.prepare_inputs = prepare_inputs


def _install_fast_ngram_context(lib) -> None:
    from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState

    if getattr(Qwen4ExpModelState.prepare_inputs, "_hcu_fast_metadata", False):
        return
    orig_prepare = Qwen4ExpModelState.prepare_inputs

    @functools.wraps(orig_prepare)
    def patched_prepare_inputs(self, input_batch, req_states):
        model_inputs = super(Qwen4ExpModelState, self).prepare_inputs(
            input_batch, req_states
        )
        if not self.uses_ngram_embedding:
            return model_inputs

        num_reqs = input_batch.num_reqs
        num_reqs_padded = input_batch.num_reqs_after_padding
        query_start_loc = self.ple_query_start_loc[: num_reqs_padded + 1]
        context = self.ngram_context[:num_reqs_padded]

        idx_mapping = input_batch.idx_mapping
        num_computed = req_states.num_computed_tokens.gpu
        all_tok = req_states.all_token_ids.gpu
        in_qsl = input_batch.query_start_loc

        if (
            idx_mapping.dtype in (torch.int32, torch.int64)
            and num_computed.dtype == torch.int32
            and all_tok.dtype == torch.int32
            and in_qsl.dtype == torch.int32
            and context.is_contiguous()
            and query_start_loc.is_contiguous()
            and idx_mapping.is_contiguous()
            and num_computed.is_contiguous()
            and all_tok.is_contiguous()
            and in_qsl.is_contiguous()
        ):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            rc = lib.prepare_ngram_context_launch(
                idx_mapping.data_ptr(),
                1 if idx_mapping.dtype == torch.int64 else 0,
                num_computed.data_ptr(),
                all_tok.data_ptr(),
                in_qsl.data_ptr(),
                context.data_ptr(),
                query_start_loc.data_ptr(),
                num_reqs,
                num_reqs_padded,
                self.ngram_context_len,
                self.ngram_eos_token_id,
                all_tok.stride(0),
                stream,
            )
            if rc == 0:
                if not getattr(patched_prepare_inputs, "_hit_logged", False):
                    patched_prepare_inputs._hit_logged = True
                    logger.info(
                        "Qwen4 fast_metadata prepare_ngram_context HIT (idx_dtype=%s, num_reqs=%d)",
                        idx_mapping.dtype,
                        num_reqs,
                    )
                model_inputs.update(
                    query_start_loc=query_start_loc,
                    ngram_context=context,
                )
                return model_inputs
        return orig_prepare(self, input_batch, req_states)

    patched_prepare_inputs._hcu_fast_metadata = True
    Qwen4ExpModelState.prepare_inputs = patched_prepare_inputs
    logger.info("Qwen4 patched Qwen4ExpModelState.prepare_inputs -> pure-HIP fast_metadata")


def _install_fast_qsa_metadata(lib) -> None:
    import vllm.models.qwen4_exp.common.qsa_cache as qsa_cache_mod

    if getattr(qsa_cache_mod.build_qsa_metadata, "_hcu_fast_metadata", False):
        return
    orig_build = qsa_cache_mod.build_qsa_metadata

    @functools.wraps(orig_build)
    def patched_build_qsa_metadata(
        common_attn_metadata,
        token_to_req_buffer: torch.Tensor,
        logical_positions_buffer: torch.Tensor,
        visible_blocks_buffer: torch.Tensor,
        slot_mapping_buffer: torch.Tensor,
        *,
        storage_block_size: int,
        compress_ratio: int,
        circular_buffer_size: int = 0,
        k_work_metadata_buffer: torch.Tensor | None = None,
        request_capacity: int | None = None,
    ):
        num_tokens = common_attn_metadata.num_actual_tokens
        num_reqs = common_attn_metadata.query_start_loc.shape[0] - 1
        qsl = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        common_slot = common_attn_metadata.slot_mapping
        block_table = common_attn_metadata.block_table_tensor

        if (
            0 < num_reqs <= 1024
            and qsl.is_cuda
            and qsl.dtype == torch.int32
            and seq_lens.dtype == torch.int32
            and block_table.dtype == torch.int32
            and common_slot.dtype == torch.int64
            and token_to_req_buffer.dtype == torch.int32
            and logical_positions_buffer.dtype == torch.int64
            and visible_blocks_buffer.dtype == torch.int32
            and slot_mapping_buffer.dtype == torch.int64
            and qsl.is_contiguous()
            and seq_lens.is_contiguous()
            and common_slot.is_contiguous()
            and token_to_req_buffer.is_contiguous()
            and logical_positions_buffer.is_contiguous()
            and visible_blocks_buffer.is_contiguous()
            and slot_mapping_buffer.is_contiguous()
            and (
                k_work_metadata_buffer is None
                or (
                    k_work_metadata_buffer.is_contiguous()
                    and k_work_metadata_buffer.dtype == torch.int32
                )
            )
        ):
            num_mapped_tokens = int(common_attn_metadata.query_start_loc_cpu[-1])
            token_to_req = token_to_req_buffer[:num_tokens]
            logical_positions = logical_positions_buffer[:num_tokens]
            visible_blocks = visible_blocks_buffer[:num_tokens]
            slot_mapping = slot_mapping_buffer[:num_tokens]
            max_num_work = (
                k_work_metadata_buffer.shape[0]
                if k_work_metadata_buffer is not None
                else 0
            )
            if num_tokens == 0 and k_work_metadata_buffer is None:
                return token_to_req, logical_positions, visible_blocks, slot_mapping

            stream = torch.cuda.current_stream(qsl.device).cuda_stream
            rc = lib.build_qsa_metadata_hip_launch(
                qsl.data_ptr(),
                seq_lens.data_ptr(),
                common_slot.data_ptr(),
                block_table.data_ptr(),
                token_to_req.data_ptr(),
                logical_positions.data_ptr(),
                visible_blocks.data_ptr(),
                slot_mapping.data_ptr(),
                k_work_metadata_buffer.data_ptr()
                if k_work_metadata_buffer is not None
                else 0,
                block_table.stride(0),
                block_table.stride(1),
                num_reqs,
                num_mapped_tokens,
                num_tokens,
                max_num_work,
                storage_block_size,
                compress_ratio,
                circular_buffer_size,
                block_table.shape[1],
                stream,
            )
            if rc == 0:
                if circular_buffer_size == 0 and compress_ratio == 1:
                    slot_mapping = common_slot[:num_tokens]
                return token_to_req, logical_positions, visible_blocks, slot_mapping

        return orig_build(
            common_attn_metadata,
            token_to_req_buffer,
            logical_positions_buffer,
            visible_blocks_buffer,
            slot_mapping_buffer,
            storage_block_size=storage_block_size,
            compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,
            k_work_metadata_buffer=k_work_metadata_buffer,
            request_capacity=request_capacity,
        )

    patched_build_qsa_metadata._hcu_fast_metadata = True
    qsa_cache_mod.build_qsa_metadata = patched_build_qsa_metadata
    qsa_cache_mod.build_qsa_metadata_triton = patched_build_qsa_metadata
    logger.info("Qwen4 patched qsa_cache.build_qsa_metadata -> pure-HIP fast_metadata")


def _install_fast_short_conv_metadata(lib) -> None:
    from vllm.v1.attention.backends.short_conv_attn import (
        NULL_BLOCK_ID,
        PleShortConvAttentionMetadata,
        PleShortConvAttentionMetadataBuilder,
    )

    if getattr(PleShortConvAttentionMetadataBuilder.build, "_hcu_fast_metadata", False):
        return
    orig_build = PleShortConvAttentionMetadataBuilder.build

    @functools.wraps(orig_build)
    def patched_build(
        self,
        common_prefix_len: int,
        common_attn_metadata,
        fast_build: bool = False,
        *,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        **kwargs,
    ):
        m = common_attn_metadata
        if (
            self.use_spec_decode
            and self.use_full_cuda_graph
            and num_decode_draft_tokens_cpu is not None
            and num_accepted_tokens is not None
            and m.query_start_loc.is_cuda
            and m.num_reqs > 0
        ):
            batch_size = m.num_reqs
            # Pure spec-decode fast check on CPU (zero GPU sync!):
            draft_slice = num_decode_draft_tokens_cpu[:batch_size]
            spec_mask_cpu = draft_slice >= 0
            # Require contiguous leading spec requests and zero non-spec active tokens
            num_spec_decodes = int(spec_mask_cpu.sum().item())
            if (
                num_spec_decodes > 0
                and num_spec_decodes <= self.decode_cudagraph_max_bs
                and bool(spec_mask_cpu[:num_spec_decodes].all().item())
            ):
                qsl_cpu = m.query_start_loc_cpu
                spec_num_query_tokens = int(qsl_cpu[num_spec_decodes].item())
                total_tokens_cpu = int(qsl_cpu[batch_size].item())
                if (
                    spec_num_query_tokens == total_tokens_cpu
                    and spec_num_query_tokens <= self.decode_cudagraph_max_tokens
                ):
                    mamba_mode = self.vllm_config.cache_config.mamba_cache_mode
                    align_bs = (
                        0
                        if mamba_mode == "none"
                        else int(self.kv_cache_spec.block_size)
                    )
                    bt = m.block_table_tensor
                    stream = torch.cuda.current_stream(m.query_start_loc.device).cuda_stream
                    rc = lib.fill_short_conv_spec_metadata_launch(
                        bt.data_ptr(),
                        m.seq_lens.data_ptr(),
                        m.query_start_loc.data_ptr(),
                        num_accepted_tokens.data_ptr(),
                        self.spec_state_indices_tensor.data_ptr(),
                        self.spec_sequence_masks.data_ptr(),
                        self.spec_query_start_loc.data_ptr(),
                        self.num_accepted_tokens.data_ptr(),
                        bt.stride(0),
                        bt.stride(1),
                        num_spec_decodes,
                        batch_size,
                        spec_num_query_tokens,
                        align_bs,
                        int(NULL_BLOCK_ID),
                        stream,
                    )
                    if rc == 0:
                        return PleShortConvAttentionMetadata(
                            num_prefills=0,
                            num_prefill_tokens=0,
                            num_decodes=0,
                            num_decode_tokens=0,
                            num_reqs=m.num_reqs,
                            num_spec_decodes=num_spec_decodes,
                            num_spec_decode_tokens=spec_num_query_tokens,
                            num_actual_tokens=m.num_actual_tokens,
                            spec_query_len=self.num_spec + 1,
                            max_prefill_query_len=0,
                            query_start_loc=m.query_start_loc,
                            state_indices_tensor=bt[:0, 0],
                            has_initial_states_p=None,
                            has_initial_states_d=None,
                            non_spec_query_start_loc=None,
                            spec_query_start_loc=self.spec_query_start_loc[: batch_size + 1],
                            spec_state_indices_tensor=self.spec_state_indices_tensor[:batch_size],
                            spec_sequence_masks=self.spec_sequence_masks[:batch_size],
                            spec_token_indx=None,
                            non_spec_token_indx=None,
                            num_accepted_tokens=self.num_accepted_tokens[:batch_size],
                            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
                            query_start_loc_p=None,
                            query_start_loc_d=None,
                            state_indices_tensor_p=None,
                            state_indices_tensor_d=None,
                            seq_lens=m.seq_lens,
                            checkpoint=None,
                        )

        return orig_build(
            self,
            common_prefix_len,
            common_attn_metadata,
            fast_build=fast_build,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            **kwargs,
        )

    patched_build._hcu_fast_metadata = True
    PleShortConvAttentionMetadataBuilder.build = patched_build
    logger.info(
        "Qwen4 patched PleShortConvAttentionMetadataBuilder.build -> pure-HIP fast_metadata"
    )
