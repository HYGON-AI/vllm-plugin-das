# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal window indexing over engine-managed sliding MLA pages."""

from typing import Any

import torch
from torch import nn

from vllm.forward_context import get_forward_context
from .sparse_backend import CompactPrefillMetadataBuilder, FlashSparseKernelBackend
from vllm.v1.attention.backend import AttentionCGSupport, max_decode_query_len
from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder
from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseMetadata
from .runtime import is_hcu_platform
from .flashmla_ops import get_flashmla_ops


class FlashWindowIndexGroupBuilder(SparseMLAIndexGroupBuilder):
    """Keep window-managed KV out of HiSparse's host/hot-cache ownership.

    Fixed Core still registers sliding layers with the global HiSparse config.
    Suppress it only at this window-owned builder's registration boundary;
    non-window attention retains Core's default builder and HiSparse config.
    """

    def register_layer(self, is_index_producing_layer, vllm_config=None, **kwargs):
        return super().register_layer(is_index_producing_layer, None, **kwargs)


class FlashSparseMetadataBuilder(CompactPrefillMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    _window_owned_kv = False

    @classmethod
    def get_varlen_cudagraph_max_query_len(cls, vllm_config, kv_cache_spec):
        spec = vllm_config.speculative_config
        if spec is not None and spec.method == "dfly" and spec.enable_adaptive_verification:
            return max_decode_query_len(vllm_config)
        return None

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        if self.get_varlen_cudagraph_max_query_len(vllm_config, kv_cache_spec) is not None:
            # Decode request indices are built from the device query offsets.
            self.require_uniform_decodes = False
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # SWA owns device pages. DSA with host backing must keep Core's
        # separate prefill/decode metadata so it resolves the hot view first.
        if self._window_owned_kv or not self.use_hisparse:
            self.fp8_use_mixed_batch = True
        self._hcu_ops = get_flashmla_ops() if is_hcu_platform() else None
        self._hcu_hisparse_fp8_metadata = None
        if not self.fp8_use_mixed_batch and self._hcu_ops is not None:
            from .hisparse_fp8_prefill import bind_hisparse_fp8_metadata_builder

            self._hcu_hisparse_fp8_metadata = bind_hisparse_fp8_metadata_builder(
                self._hcu_ops.get_metadata
            )

    def _build_fp8_separate_prefill_decode(self, common_attn_metadata, metadata):
        if self._hcu_hisparse_fp8_metadata is not None:
            return self._hcu_hisparse_fp8_metadata(self, common_attn_metadata, metadata)
        return super()._build_fp8_separate_prefill_decode(common_attn_metadata, metadata)

    def _build_fp8_mixed_decode_prefill(self):
        if not is_hcu_platform():
            return super()._build_fp8_mixed_decode_prefill()
        # Core's imported factory belongs to the NVIDIA extension. Pair the
        # HCU kernel with its own scheduler object without rebinding Core.
        scheduler, _ = self._hcu_ops.get_metadata()
        return FlashMLASparseMetadata.FP8KernelMetadata(
            scheduler_metadata=scheduler,
            cache_lens=self.max_model_len_tensor[:1],
            dummy_block_table=self.dummy_block_table[:1],
        )


class FlashSWAMetadataBuilder(FlashSparseMetadataBuilder):
    _window_owned_kv = True


class FlashSparseBackend(FlashSparseKernelBackend):
    @staticmethod
    def get_builder_cls():
        return FlashSparseMetadataBuilder

    @classmethod
    def supports_pcp(cls):
        return False

    @classmethod
    def supports_dcp(cls):
        return False


class FlashSWABackend(FlashSparseBackend):
    @staticmethod
    def get_builder_cls():
        return FlashSWAMetadataBuilder

    @classmethod
    def supports_sliding_window(cls):
        return True


def window_indices(positions: torch.Tensor, window: int, width: int) -> torch.Tensor:
    if window < 1 or width < window:
        raise ValueError("SWA index width must cover its causal window")
    offsets = torch.arange(1 - window, 1, device=positions.device)
    # A padded position of -1 produces a row of -1, even for a short prefix.
    indices = (positions[:, None] + offsets).clamp_min_(-1).int()
    if width == window:
        return indices
    return torch.nn.functional.pad(indices, (0, width - window), value=-1)


def _logical_window(context, meta, count, window):
    """Share only the compact logical prefix within this forward and stream."""
    starts, lengths = meta.query_start_loc, meta.seq_lens
    device = starts.device
    cache = getattr(context, "additional_kwargs", None)
    stream = None
    if device.type == "cuda" and torch.cuda.is_available():
        # A full graph must record the producer, even after an eager warmup
        # using the same buffers. Piecewise runs this leaf outside capture.
        if torch.cuda.is_current_stream_capturing():
            cache = None
        else:
            stream = torch.cuda.current_stream(device).cuda_stream
    if cache is not None:
        # At most one plan per stream, even for distinct cache groups. The
        # source references keep identities unambiguous until replacement.
        plans = cache.setdefault("hcu_hyv4_swa_windows", {})
        key = (meta.num_actual_tokens, count, window)
        plan = plans.get(stream)
        if (plan is not None and plan[0] is starts and plan[1] is lengths
                and plan[2] == key):
            return plan[3]

    rows = torch.arange(count, device=device)
    requests = torch.searchsorted(starts[1:], rows, right=True)
    requests.clamp_max_(starts.numel() - 2)
    logical = lengths[requests] - starts[requests + 1] + rows
    live = (rows < meta.num_actual_tokens) & (rows < starts[-1])
    indices = window_indices(torch.where(live, logical, -1), window, window)
    if cache is not None:
        plans[stream] = (starts, lengths, key, indices)
    return indices


class FlashWindowIndexer(nn.Module):
    def __init__(self, window: int, topk_indices_buffer, attention_prefix: str):
        super().__init__()
        from ...environment import fp8_fusions_enabled

        self._use_window_rows = fp8_fusions_enabled()
        self.window = window
        self.topk_indices_buffer = topk_indices_buffer
        self.attention_prefix = attention_prefix
        if topk_indices_buffer.shape[1] < window:
            raise ValueError("SWA index width must cover its causal window")

    def forward(self, hidden_states, q_c, positions, rope=None):
        output = self.topk_indices_buffer[: hidden_states.shape[0]]
        context = get_forward_context()
        metadata = context.attn_metadata
        if metadata is None:
            return output.fill_(-1)
        if not isinstance(metadata, dict):
            raise TypeError("Flash SWA requires per-layer metadata")
        meta: Any = metadata[self.attention_prefix]
        if meta.num_actual_tokens == 0 or meta.seq_lens.numel() == 0:
            return output.fill_(-1)
        starts = meta.query_start_loc
        if (
            self._use_window_rows
            and self.window == 512 and output.ndim == 2 and output.shape[1] == 2048
            and 0 < output.shape[0] <= 8192 and output.dtype == torch.int32
            and output.is_cuda and output.is_contiguous()
            and starts.device == meta.seq_lens.device == output.device
            and starts.ndim == meta.seq_lens.ndim == 1
            and starts.dtype == meta.seq_lens.dtype == torch.int32
            and starts.is_contiguous() and meta.seq_lens.is_contiguous()
            and 1 <= starts.numel() - 1 <= min(128, meta.seq_lens.numel())
            and is_hcu_platform()
            and torch.cuda.get_device_properties(output.device).gcnArchName.split(':')[0] == 'gfx936'
        ):
            from .window_rows import write_window_rows

            write_window_rows(output, meta.seq_lens, starts, meta.num_actual_tokens)
            return output
        # Replay cannot share an eager plan. Pre-compile the Triton writer
        # outside capture so the first capture never triggers cold JIT, and
        # invoke it during capture to rebuild both prefix and invalid suffix.
        if self._use_window_rows and output.is_cuda and torch.cuda.is_available() and is_hcu_platform():
            from .swa_graph import precompile_write_window, write_window

            if torch.cuda.is_current_stream_capturing():
                if write_window(output, meta, self.window):
                    return output
            else:
                precompile_write_window(output, self.window)
        indices = _logical_window(context, meta, output.shape[0], self.window)
        # IndexPool and remapping can overwrite this buffer between layers.
        # Always restore the logical window and the complete invalid suffix.
        output[:, : self.window].copy_(indices)
        if output.shape[1] > self.window:
            output[:, self.window :].fill_(-1)
        return output
