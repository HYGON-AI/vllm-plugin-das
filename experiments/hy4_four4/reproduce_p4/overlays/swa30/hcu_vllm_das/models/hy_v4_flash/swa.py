# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal window indexing over engine-managed sliding MLA pages."""

import os
from typing import Any

import torch
from torch import nn

from vllm.config import get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context
from .sparse_backend import CompactPrefillMetadataBuilder, FlashSparseKernelBackend
from vllm.v1.attention.backend import AttentionCGSupport, max_decode_query_len
from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder
from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseMetadata
from .runtime import is_hcu_platform
from . import swa_step_reuse
from .flashmla_ops import get_flashmla_ops
from .indexpool_dynamic_gate import small_producer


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
        if (not self._hcu_pcp_bf16_prefill
                and (self._window_owned_kv or not self.use_hisparse)):
            self.fp8_use_mixed_batch = True
        self._hcu_ops = get_flashmla_ops() if is_hcu_platform() else None
        self._hcu_pcp_workspace_dedup = False
        if self._hcu_pcp_bf16_prefill:
            mode = os.environ.get('VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP', '0')
            if mode not in ('0', '1'):
                raise ValueError('VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP must be 0 or 1')
            if mode == '1':
                from hcu_adapter.infra.kill_switch import op_disabled

                self._hcu_pcp_workspace_dedup = not op_disabled('hy4_prefill_workspace')
                if self._hcu_pcp_workspace_dedup:
                    properties = torch.cuda.get_device_properties(device)
                    self._hcu_workspace_l2_bytes = max(
                        0, int(getattr(properties, 'L2_cache_size', 0) or 0)
                    )
        self._hcu_hisparse_fp8_metadata = None
        if not self.fp8_use_mixed_batch and self._hcu_ops is not None:
            from .hisparse_fp8_prefill import bind_hisparse_fp8_metadata_builder

            self._hcu_hisparse_fp8_metadata = bind_hisparse_fp8_metadata_builder(
                self._hcu_ops.get_metadata
            )
        self._hcu_swa_origins_buffer = None
        window_workspace = os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_SWA_WINDOW_WORKSPACE', '0')
        if window_workspace not in ('0', '1'):
            raise ValueError('SWA_WINDOW_WORKSPACE must be 0 or 1')
        if window_workspace == '1' and self._window_owned_kv:
            from ...hy4_swa_workspace import configure_window_workspace

            configure_window_workspace(self, kv_cache_spec, vllm_config, device, layer_names=layer_names)

        from .indexpool_dynamic_gate import ep4_producer

        skip_dense = os.environ.get("HCU_HY4_FLASH_SKIP_DENSE_META", "0")
        if skip_dense not in ("0", "1"):
            raise ValueError("HCU_HY4_FLASH_SKIP_DENSE_META must be 0 or 1")
        self._hcu_skip_dense_meta = (
            skip_dense == "1"
            and self._hcu_pcp_bf16_prefill
            and ep4_producer(vllm_config)
            and self.use_pcp
            and self.dcp_world_size == 1
            and self.use_fp8_kv_cache
            and vllm_config.cache_config.cache_dtype == "fp8_ds_mla"
            and vllm_config.speculative_config is None
            and vllm_config.attention_config.hisparse_config is None
            and not self.use_hisparse
            and not self.fp8_use_mixed_batch
        )
        self._hcu_skip_dense_reported = False

    def _build_chunked_context_fields(
        self, common_attn_metadata, num_decodes, num_prefills, prefill_query_lens_cpu
    ):
        # Core uses this field only for dense / masked MHA. Its dense decision
        # takes max(seq_lens) over the same prefill slice. Masked MHA requires
        # a mask workspace. Sparse BF16 prefill uses fp8_extra_metadata, which
        # must still be built independently for every step.
        if (self._hcu_skip_dense_meta and self.topk_mask_workspace is None
                and num_decodes == 0 and num_prefills > 0
                and prefill_query_lens_cpu is not None):
            lengths = common_attn_metadata.seq_lens_cpu_upper_bound
            if lengths is not None and len(lengths) >= num_prefills:
                max_len = int(lengths[:num_prefills].max().item())
                if max_len > self.topk_tokens:
                    if not self._hcu_skip_dense_reported:
                        print(f"HY4 P4 skip dense MHA metadata pid={os.getpid()} "
                              f"builder={type(self).__name__} "
                              f"prefills={num_prefills} max_len={max_len} "
                              f"topk={self.topk_tokens}", flush=True)
                        self._hcu_skip_dense_reported = True
                    return None
        return super()._build_chunked_context_fields(
            common_attn_metadata, num_decodes, num_prefills, prefill_query_lens_cpu
        )

    def _build_fp8_separate_prefill_decode(self, common_attn_metadata, metadata):
        from ...hy4_swa_workspace import build_window_pure_prefill, publish_window_origins

        def finish(extra):
            return publish_window_origins(self, common_attn_metadata, extra)

        if getattr(self, '_hcu_swa_origins_buffer', None) is not None:
            bounded = build_window_pure_prefill(self, common_attn_metadata, metadata,
                block_size=self._hcu_swa_workspace_block_size)
            if bounded is not None:
                if not getattr(self, '_hcu_swa_window_reported', False):
                    print(f'HY4 SWA bounded workspace pid={os.getpid()} '
                          f'block={self._hcu_swa_workspace_block_size} '
                          f'segments={metadata.num_prefills} '
                          f'query_rows={common_attn_metadata.num_actual_tokens} '
                          f'workspace_rows={sum(c.chunk_tot_seqlen for c in bounded.prefill.chunks)}',
                          flush=True)
                    self._hcu_swa_window_reported = True
                if swa_step_reuse.MODE != "0":
                    bounded._swa30 = swa_step_reuse.Window()
                return finish(bounded)
        if self._hcu_hisparse_fp8_metadata is not None:
            native = self._hcu_hisparse_fp8_metadata(self, common_attn_metadata, metadata)
        else:
            native = super()._build_fp8_separate_prefill_decode(common_attn_metadata, metadata)
        if self._hcu_pcp_workspace_dedup:
            from ...hy4_prefill_workspace import coalesce_prefill

            # Reuse only adjacent segments owned by the same logical request.
            # Decode/padding row counts and all native cache/index semantics
            # remain governed by Core's metadata and the shared helper.
            return finish(coalesce_prefill(
                self, common_attn_metadata, native,
                num_decode_rows=metadata.num_decodes,
            ))
        return finish(native)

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
        return True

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
    columns = torch.arange(width, device=positions.device)
    indices = positions[:, None] - window + 1 + columns
    live = (positions[:, None] >= 0) & (columns < window) & (indices >= 0)
    return torch.where(live, indices, -1).int()


def _fused_swa_enabled(config):
    extra = getattr(config, "additional_config", None) or {}
    if (os.environ.get("HCU_HY4_FLASH_D_FUSED_SWA") == "1"
            and extra.get("hy4_flash_supernode16") is True
            and getattr(config.kv_transfer_config, "kv_role", None) == "kv_consumer"):
        parallel = config.parallel_config
        spec = config.speculative_config
        if (is_hcu_platform() and parallel.tensor_parallel_size == 1
                and parallel.pipeline_parallel_size == 1
                and parallel.enable_expert_parallel is True
                and parallel.data_parallel_size == 16
                and parallel.prefill_context_parallel_size == 1
                and parallel.decode_context_parallel_size == 1
                and getattr(spec, "method", None) == "dfly"
                and getattr(spec, "num_speculative_tokens", None) == 5
                and config.attention_config.hisparse_config is None
                and config.cache_config.cache_dtype == "fp8_ds_mla"
                and torch.cuda.is_available()):
            prop = torch.cuda.get_device_properties(torch.cuda.current_device())
            return (prop.gcnArchName.split(":")[0] == "gfx938"
                    and prop.multi_processor_count == 64)
    if extra.get("hyv4_flash_fused_swa", False) is not True:
        return False
    parallel = config.parallel_config
    return (
        is_hcu_platform()
        and getattr(config.kv_transfer_config, "kv_role", None) == "kv_producer"
        and parallel.tensor_parallel_size == 1
        and (parallel.prefill_context_parallel_size == 16
             or small_producer(config))
        and parallel.enable_expert_parallel is True
        and parallel.data_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
    )


class FlashWindowIndexer(nn.Module):
    def __init__(self, window: int, topk_indices_buffer, attention_prefix: str):
        super().__init__()
        self.window = window
        self.topk_indices_buffer = topk_indices_buffer
        self.attention_prefix = attention_prefix
        if topk_indices_buffer.shape[1] < window:
            raise ValueError("SWA index width must cover its causal window")
        self._fill_window = None
        if _fused_swa_enabled(get_current_vllm_config_or_none()):
            from .fused_swa import try_fill_window_indices

            self._fill_window = try_fill_window_indices

    def forward(self, hidden_states, q_c, positions, rope=None):
        output = self.topk_indices_buffer[: hidden_states.shape[0]]
        metadata = get_forward_context().attn_metadata
        if metadata is None:
            return output.fill_(-1)
        if not isinstance(metadata, dict):
            raise TypeError("Flash SWA requires per-layer metadata")
        meta: Any = metadata[self.attention_prefix]
        if meta.num_actual_tokens == 0 or meta.seq_lens.numel() == 0:
            return output.fill_(-1)
        origins = getattr(getattr(meta, 'fp8_extra_metadata', None),
                          'hcu_swa_workspace_origins', None)
        # Only publish this layer's original output slice. Other indexers
        # own the same storage between layers, so regenerate it each time.
        if self._fill_window is not None and self._fill_window(
            output, meta.query_start_loc, meta.seq_lens, meta.num_actual_tokens,
            self.window, origins=origins,
        ):
            if swa_step_reuse.MODE != "0":
                swa_step_reuse.publish(meta, self, output)
            return output
        rows = torch.arange(output.shape[0], device=output.device)
        starts = meta.query_start_loc
        requests = torch.searchsorted(starts[1:], rows, right=True)
        requests = requests.clamp_max(starts.numel() - 2).long()
        logical = meta.seq_lens[requests] - (starts[requests + 1] - starts[requests])
        logical = logical + rows - starts[requests]
        live = (rows < meta.num_actual_tokens) & (rows < starts[-1])
        indices = window_indices(torch.where(live, logical, -1), self.window, output.shape[1])
        if origins is not None:
            indices = torch.where(indices >= 0, indices - origins[requests, None], -1)
        output.copy_(indices)
        return output
