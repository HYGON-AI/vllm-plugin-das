# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU kernel leaves on the actual Core033 sink-aware sparse MLA backend."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.models.hy_v4.nvidia.flashmla_sparse import (
    HYV4FlashMLASparseBackend as CoreSinkBackend,
    HYV4FlashMLASparseImpl as CoreSinkImpl,
)
from vllm.logger import init_logger
from vllm.v1.attention.backends.mla.flashmla_sparse import (
    FlashMLASparseMetadata,
    FlashMLASparseMetadataBuilder,
    _fp8_kv_pages,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index,
)
from vllm.v1.worker.workspace import current_workspace_manager

from ...environment import _flag, fp8_fusions_enabled
from .compact_prefill import compact_prefill_offsets
from .hisparse_fp8_prefill import get_compact_prefill_gather as _get_compact_prefill_gather
from .hisparse_fp8_prefill import hisparse_fp8_prefill_scope
from .hisparse_runtime import (
    HiSparseBindingError,
    HiSparseRuntimeBinding,
    HiSparseReaderBinding,
    bind_hisparse_reader,
    install_hisparse_prewrite_hook,
    same_cache_layout,
)
from .flashmla_ops import get_flashmla_ops
from .runtime import is_hcu_platform

if TYPE_CHECKING:
    from .index_prefill import BatchPlan

logger = init_logger(__name__)
_GATHER_GROUP_SIZE = 512


@dataclass
class _CompactPrefill:
    starts: torch.Tensor
    slots: torch.Tensor
    lengths: torch.Tensor
    rows: int


@dataclass
class _SparseMetadata(FlashMLASparseMetadata):
    compact_prefill: _CompactPrefill | None = None
    index_prefill: "BatchPlan | None" = None


class CompactPrefillMetadataBuilder(FlashMLASparseMetadataBuilder):
    metadata_cls = _SparseMetadata

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._use_compact_prefill = False
        if (
            self.fp8_use_mixed_batch and is_hcu_platform()
            and vllm_config.cache_config.cache_dtype == "fp8_ds_mla"
            and fp8_fusions_enabled()
            and vllm_config.parallel_config.decode_context_parallel_size == 1
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
        ):
            from .fullgraph_runner import _qualified_worker_tuple

            props = torch.cuda.get_device_properties(device)
            arch = props.gcnArchName.split(":")[0]
            self._use_compact_prefill = (
                arch == "gfx936"
                and _qualified_worker_tuple(
                    vllm_config.parallel_config.tensor_parallel_size,
                    arch, props.multi_processor_count,
                )
                and _get_compact_prefill_gather() is not None
            )

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if (metadata.num_prefills and not metadata.num_decode_tokens
                and self.fp8_use_mixed_batch and self.use_fp8_kv_cache
                and not self.use_hisparse and not getattr(self, "_window_owned_kv", False)
                and getattr(self, "_hcu_ops", None) is not None):
            self._plan_index_prefill(metadata, common_attn_metadata)
        if not self._use_compact_prefill or metadata.num_prefills == 0:
            return metadata
        if metadata.block_size % 64 != 0:
            return metadata
        seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound
        if seq_lens is None:
            return metadata
        first = metadata.num_decodes
        last = first + metadata.num_prefills
        offsets = compact_prefill_offsets(
            seq_lens[first:last].tolist(),
            metadata.num_actual_tokens - metadata.num_decode_tokens,
            max_batched_tokens=self.vllm_config.scheduler_config.max_num_batched_tokens,
        )
        if offsets is None:
            return metadata
        rows = offsets[-1]
        starts = torch.tensor(offsets[:-1], dtype=torch.int32, pin_memory=True).to(
            self.device, non_blocking=True
        )
        padded_rows = ((rows + _GATHER_GROUP_SIZE - 1) // _GATHER_GROUP_SIZE) * _GATHER_GROUP_SIZE
        row = torch.arange(padded_rows, dtype=torch.int32, device=self.device)
        live = row.clamp_max(rows - 1)
        request = torch.bucketize(live, starts[1:], right=True)
        position = live - starts[request]
        block_size = metadata.block_size
        pages = metadata.block_table[first:last]
        slots = pages[request, position // block_size] * block_size + position % block_size
        slots.masked_fill_(row >= rows, -1)
        lengths = (rows - row[::_GATHER_GROUP_SIZE]).clamp_(0, _GATHER_GROUP_SIZE)
        metadata.compact_prefill = _CompactPrefill(
            starts, slots.view(-1, _GATHER_GROUP_SIZE), lengths, rows,
        )
        return metadata

    @staticmethod
    def _plan_index_prefill(metadata, common):
        upper = common.seq_lens_cpu_upper_bound
        if upper is None or upper.device.type != "cpu":
            return
        n = metadata.num_prefills
        requests = getattr(common, "req_idx", None)
        # Missing request ownership means no cross-segment reuse.
        requests = range(n) if requests is None else requests[:n]
        if isinstance(requests, torch.Tensor):
            if requests.device.type != "cpu" or requests.ndim != 1:
                return
            requests = requests.tolist()
        from .index_prefill import BatchPlan, plan_layout

        plan = plan_layout(requests, upper[:n].tolist(), metadata.num_actual_tokens)
        if plan is not None:
            metadata.index_prefill = BatchPlan(plan)


def _query_tiles(rows):
    """Balanced slices bounded by the real-head prefill operator range."""
    tiles = (rows + 1023) // 1024
    width = (rows + tiles - 1) // tiles
    for start in range(0, rows, width):
        yield slice(start, start + width)


class FlashSparseImpl(CoreSinkImpl):
    def __init__(self, *args, **kwargs):
        config = get_current_vllm_config()
        parallel = config.parallel_config
        from .pcp_runtime import enabled, require_core_contract, require_worker

        pcp = enabled(config)
        if pcp:
            require_core_contract()
            require_worker(torch.cuda.current_device())
        if (
            (parallel.prefill_context_parallel_size != 1 and not pcp)
            or parallel.decode_context_parallel_size != 1
        ):
            raise NotImplementedError("HYV4 Flash sparse attention requires PCP=DCP=1")
        super().__init__(*args, **kwargs)
        self._hcu_ops = get_flashmla_ops() if is_hcu_platform() else None
        # Qualify the current worker device once, outside compilation/capture.
        # Keep bank and real-head admission scoped to qualified worker pairs.
        self._hcu_window_device = None
        self._hcu_window_h64 = False
        self._hcu_compressed_h32_device = None
        self._hcu_d4_window = False
        self._hcu_decode_h16_device = None
        self._hcu_fp8_ds_mla_writer = False
        self._hcu_use_resident_hisparse = False
        self._hcu_small_head_device = None
        self._hcu_small_head_counts = (8, 16)
        self._hcu_fp8_grouped_batch = False
        self._hcu_query_concat_device = None
        self._hcu_query_concat_op = None
        self._hcu_query_concat_heads = self._hcu_small_head_counts
        if self._hcu_ops is not None and torch.cuda.is_available():
            device = torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(device)
            arch = properties.gcnArchName.split(":")[0]
            self._hcu_fp8_ds_mla_writer = arch == "gfx936"
            qualified_worker = arch == "gfx938"
            if arch == "gfx936":
                from .fullgraph_runner import _qualified_worker_tuple

                qualified_worker = _qualified_worker_tuple(
                    parallel.tensor_parallel_size, arch,
                    getattr(properties, "multi_processor_count", None))
            if qualified_worker:
                self._hcu_fp8_grouped_batch = (
                    arch == "gfx936"
                    and properties.multi_processor_count == 80
                    and self.num_heads == 16 and self.kv_cache_dtype == "fp8_ds_mla"
                    and get_current_vllm_config().attention_config.hisparse_config is not None
                )
                # Local H16 decode preserves the padded split-K reduction and
                # the complete index width. Grouped HiSparse uses a separate ABI.
                if arch == "gfx936":
                    self._hcu_small_head_counts = (4, 8)
                # Qualifying the worker alone does not select a window kernel.
                # Larger local heads use the dedicated paths below, including
                # their existing opt-outs. The concat copy stays independent.
                small = self.num_heads in self._hcu_small_head_counts
                if small or self._hcu_fp8_grouped_batch:
                    self._hcu_window_device = torch.device("cuda", device)
                    if fp8_fusions_enabled():
                        self._hcu_small_head_device = self._hcu_window_device
                if arch == "gfx936" and self.kv_cache_dtype == "fp8_ds_mla" and small:
                    self._hcu_query_concat_device = self._hcu_window_device
            self._hcu_query_concat_heads = self._hcu_small_head_counts
            if (arch == "gfx936" and properties.multi_processor_count == 80
                    and self.kv_cache_dtype == "fp8_ds_mla"
                    and self.num_heads in (16, 32, 64)):
                # Core's concat leaf can leave the HCU output unwritten. The
                # BF16 copy is independent of the sparse kernel choice.
                self._hcu_query_concat_device = torch.device("cuda", device)
                self._hcu_query_concat_heads = (16, 32, 64)
            # After remapping, the kernel sees local heads, pages and indices.
            # Select both window and compressed attention on every rank. Keep
            # the existing switches for users who explicitly opt out.
            if (arch == "gfx936" and self.kv_cache_dtype == "fp8_ds_mla"
                    and config.attention_config.hisparse_config is None
                    and fp8_fusions_enabled() and not envs.VLLM_BATCH_INVARIANT):
                local_device = torch.device("cuda", device)
                self._hcu_decode_cus = properties.multi_processor_count
                if self.num_heads == 64 and _flag("HCU_HY4_FLASH_PCP_SWA512", default=True):
                    self._hcu_window_device = local_device
                    self._hcu_window_h64 = True
                elif self.num_heads == 32:
                    if _flag("HCU_HY4_FLASH_PCP_MLA_H32", default=True):
                        self._hcu_compressed_h32_device = local_device
                    if _flag("HCU_HY4_FLASH_D4_SWA_H32", default=True):
                        self._hcu_window_device = local_device
                        self._hcu_d4_window = True
                        self._hcu_d4_capture_rows = set()
                        self._hcu_d4_small_window = _flag(
                            "HCU_HY4_FLASH_D4_SWA_SMALL_H32", default=True)
                        self._hcu_d4_full_width_rows = set()
                elif self.num_heads == 16 and self._hcu_small_head_device is None:
                    self._hcu_decode_h16_device = local_device
        self._install_hisparse_hook()
        if self._hcu_query_concat_device is not None:
            try:
                from lightop.kvcache import fused_concat_and_store_mla_kv_cache
            except ImportError:
                pass  # The existing ATen concat remains a valid copy fallback.
            else:
                from hcu_adapter._base import Missing

                if (callable(fused_concat_and_store_mla_kv_cache)
                        and not isinstance(fused_concat_and_store_mla_kv_cache, Missing)):
                    self._hcu_query_concat_op = fused_concat_and_store_mla_kv_cache

    def _install_hisparse_hook(self):
        # Core prepares the handle and selects write_target BEFORE calling our
        # writer. Install at construction, not lazily inside the writer.
        if self._hcu_ops is None:
            return
        from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

        if isinstance(self.index_group, HiSparseMLAIndexGroup):
            from .fullgraph_runner import _uses_hisparse_graph

            if (self._hcu_fp8_ds_mla_writer and self.kv_cache_dtype == "fp8_ds_mla"
                    and _uses_hisparse_graph(get_current_vllm_config())):
                # This path uses the Core-resident slots wired before capture.
                # The eager reader hook performs synchronous CPU validation.
                self._hcu_use_resident_hisparse = True
                if not self._hcu_fp8_grouped_batch:
                    self._hcu_small_head_device = None
                return
            self._hcu_small_head_device = None
            self._hcu_query_concat_device = None
            install_hisparse_prewrite_hook(
                self, self.index_group.cache(self.index_group_index)
            )

    def _prepare_hisparse_layer(self, metadata):
        call = self._checked_hisparse_call()
        if call is None:
            return
        binding, selected = call
        if selected is not metadata:
            raise HiSparseBindingError("HiSparse prepare metadata owner changed")
        if isinstance(binding, HiSparseReaderBinding):
            from vllm.forward_context import get_forward_context

            context = get_forward_context()
            if not isinstance(context.slot_mapping, dict):
                raise HiSparseBindingError("reader needs per-layer source slots")
            binding.prepare_query(
                metadata, context.slot_mapping.get(binding.layer.layer_name)
            )

    def _bind_hisparse_aliases(self, context, layer, cache, stream):
        binding = getattr(self, "_hcu_hisparse_binding", None)
        if binding is not None:
            if binding.cache is not cache:
                raise HiSparseBindingError("HiSparse IndexGroup cache changed")
            return binding
        layers = tuple(context.no_compile_layers.values())
        if getattr(cache, "view", None) is None:
            # DFly's allocation alias intentionally has no separate synthetic
            # resident/hot allocation. Find exactly ONE non-draft Core owner;
            # the source pointer alone never establishes a valid binding.
            owners = [candidate for candidate in layers
                      if candidate is not layer
                      and not getattr(candidate, "is_draft_layer", False)
                      and getattr(candidate, "hisparse_cache", None) is not None
                      and getattr(candidate.hisparse_cache, "view", None) is not None
                      and same_cache_layout(candidate.kv_cache, layer.kv_cache)]
            if len(owners) != 1:
                raise HiSparseBindingError("reader needs one fully allocated target")
            owner = owners[0]
            if (not getattr(layer, "is_draft_layer", False)
                    or not isinstance(owner.impl, FlashSparseImpl)):
                raise HiSparseBindingError("source-only alias is not a DFly reader")
            owner.impl._bind_hisparse_aliases(
                context, owner, owner.hisparse_cache, stream
            )
            binding = getattr(self, "_hcu_hisparse_binding", None)
            if binding is None:
                raise HiSparseBindingError("DFly reader binding was not published")
            return binding
        binding = HiSparseRuntimeBinding(cache, stream=stream)
        self._hcu_hisparse_binding = binding
        try:
            for candidate in layers:
                tensor = getattr(candidate, "kv_cache", None)
                if (candidate is layer or tensor is None or not tensor.numel()
                        or tensor.data_ptr() != layer.kv_cache.data_ptr()):
                    continue
                impl = getattr(candidate, "impl", None)
                if (not getattr(candidate, "is_draft_layer", False)
                        or not isinstance(impl, FlashSparseImpl)
                        or impl._hcu_ops is None
                        or impl.index_group.cache(impl.index_group_index)
                        is not candidate.hisparse_cache):
                    raise HiSparseBindingError("source-only alias lacks a DFly backend")
                if getattr(impl, "_hcu_hisparse_binding", None) is not None:
                    raise HiSparseBindingError("reader has another live binding")
                reader = bind_hisparse_reader(
                    binding, candidate.hisparse_cache, reader_layer=candidate,
                    stream=stream, torch=torch,
                )
                impl._hcu_hisparse_binding = reader
            return binding
        except Exception as error:
            # An incomplete discovery must not become a partially usable lease.
            binding._poison(error)
            raise

    def _checked_hisparse_call(self, layer=None):
        # No global patch or allocation hook. Ordinary KV and non-HCU execution
        # keep the inherited path exactly; Core allocates all HiSparse storage.
        if self._hcu_ops is None or self._hcu_use_resident_hisparse:
            return None
        from vllm.forward_context import get_forward_context
        from vllm.utils.torch_utils import current_stream
        from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

        group = self.index_group
        if not isinstance(group, HiSparseMLAIndexGroup):
            return None
        context = get_forward_context()
        mode = context.cudagraph_runtime_mode
        if getattr(mode, "name", None) != "NONE":
            raise HiSparseBindingError("HCU HiSparse binding is eager-only")
        if not isinstance(context.attn_metadata, dict):
            raise HiSparseBindingError("HiSparse needs per-layer metadata; no DBO")
        cache = group.cache(self.index_group_index)
        if layer is None:
            matches = [candidate for candidate in context.no_compile_layers.values()
                       if getattr(candidate, "impl", None) is self]
            if len(matches) != 1:
                raise HiSparseBindingError(
                    "HiSparse writer layer ownership is ambiguous"
                )
            layer = matches[0]
        if (getattr(layer, "impl", None) is not self
                or getattr(layer, "hisparse_cache", None) is not cache):
            raise HiSparseBindingError("layer/IndexGroup cache ownership mismatch")
        metadata = context.attn_metadata.get(layer.layer_name)
        binding = self._bind_hisparse_aliases(context, layer, cache, current_stream)
        binding.check(source=layer.kv_cache, layers=context.no_compile_layers.values())
        return binding, metadata

    def do_kv_cache_update(
        self, kv_c_normed, k_pe, kv_cache, slot_mapping,
        kv_cache_dtype, k_scale, skip_scale=False,
    ):
        call = self._checked_hisparse_call()
        core_writer = super().do_kv_cache_update

        def write():
            if (getattr(self, "_hcu_fp8_ds_mla_writer", False)
                    and kv_cache_dtype == "fp8_ds_mla"):
                from .fp8_ds_mla_cache import write_fp8_ds_mla_cache

                return write_fp8_ds_mla_cache(
                    kv_c_normed, k_pe, kv_cache, slot_mapping)
            return core_writer(kv_c_normed, k_pe, kv_cache, slot_mapping,
                               kv_cache_dtype, k_scale, skip_scale)

        if call is None:
            return write()
        binding, metadata = call
        binding.validate_batch(
            metadata, query_rows=kv_c_normed.shape[0],
            topk_width=self.topk_indices_buffer.shape[1],
        )
        return binding.write(
            write, kv_cache=kv_cache,
            slot_mapping=slot_mapping, rows=kv_c_normed.shape[0],
        )

    def _concat_query_for_mqa(self, q):
        device = self._hcu_query_concat_device
        if device is None or not isinstance(q, tuple) or len(q) != 2:
            return q
        nope, rope = q
        if not (
            nope.ndim == 3 and rope.ndim == 3
            and nope.shape[:2] == rope.shape[:2]
            and nope.shape[1] == self.num_heads and self.num_heads in self._hcu_query_concat_heads
            and nope.shape[2] == 512 and rope.shape[2] == 64
            and nope.dtype == rope.dtype == torch.bfloat16
            and nope.device == rope.device == device
            and nope.stride(-1) == rope.stride(-1) == 1
        ):
            return q
        workspace, *_ = current_workspace_manager().get_simultaneous(
            *self.workspace_specs
        )
        rows, heads = nope.shape[:2]
        if not (
            workspace.ndim == 3 and workspace.shape[0] >= rows
            and workspace.shape[1:] == (heads, 576)
            and workspace.dtype == torch.bfloat16 and workspace.device == device
            and workspace.is_contiguous()
        ):
            return q  # Never reinterpret a padded H64 or another owner's buffer.
        output = workspace[:rows]
        if rows == 0:
            return output
        if self._hcu_query_concat_op is None:
            torch.cat((nope, rope), dim=-1, out=output)
        else:
            locations = torch.arange(rows * heads, dtype=torch.int64, device=device)
            # BF16 output selects plain-copy MODE0, independently of KV FP8 format.
            self._hcu_query_concat_op(
                nope.reshape(rows * heads, 512), rope.reshape(rows * heads, 64),
                output.view(rows * heads, 1, 576), locations, "fp8_e4m3",
            )
        return output

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        call = self._checked_hisparse_call(layer)
        if call is not None:
            binding, metadata = call
            if metadata is not attn_metadata:
                raise HiSparseBindingError("HiSparse attention metadata owner changed")
            if not same_cache_layout(kv_c_and_k_pe_cache, layer.kv_cache):
                raise HiSparseBindingError("attention source differs from layer source")
            binding.validate_batch(
                metadata, query_rows=(q[0] if isinstance(q, tuple) else q).shape[0],
                topk_width=self.topk_indices_buffer.shape[1],
                allow_decode_prefix=True,
            )
        # Core still owns logical->physical conversion, swap-in, request unions,
        # spec-query reshape and BF16/FP8 selection. Our existing kernel leaves
        # consume the physical hot cache returned by that real IndexGroup path.
        reader = super().forward_mqa
        if call is None:
            if getattr(self, "_hcu_query_concat_device", None) is not None:
                q = self._concat_query_for_mqa(q)
            return reader(q, kv_c_and_k_pe_cache, attn_metadata, layer)
        return binding.read(
            lambda: reader(q, kv_c_and_k_pe_cache, attn_metadata, layer)
        )

    def _forward_fp8_kv_separate_prefill_decode(
        self, q, kv_c_and_k_pe_cache, topk_indices, attn_metadata,
    ):
        forward = super()._forward_fp8_kv_separate_prefill_decode
        if (self._hcu_use_resident_hisparse
                and q.shape[0] > attn_metadata.fp8_extra_metadata.num_decode_tokens):
            with hisparse_fp8_prefill_scope(self.index_group):
                return forward(q, kv_c_and_k_pe_cache, topk_indices, attn_metadata)
        return forward(q, kv_c_and_k_pe_cache, topk_indices, attn_metadata)

    def _packed_prefill(self, q, kv, indices):
        """Reuse the full batch's packed keys in independent query tiles.

        The sparse prefill operator reads absolute indices into kv. Each tile
        owns disjoint private index rows, including when it splits a request.
        Balance the tiles to avoid a short final query with a different split.
        """
        sinks = self._sinks_for_query(q, 1, q.shape[1])
        if sinks is not None:
            sinks = sinks.contiguous()
        rows = q.shape[0]
        if rows <= 1024:
            return self._hcu_ops.sparse_fwd(
                q.contiguous(), kv, indices, self.softmax_scale, attn_sink=sinks,
            )[0]
        results = []
        for tile in _query_tiles(rows):
            output, _, _ = self._hcu_ops.sparse_fwd(
                q[tile].contiguous(), kv, indices[tile], self.softmax_scale,
                attn_sink=sinks,
            )
            results.append(output)
        return torch.cat(results, dim=0)

    def _window_prefill(self, q, cache, logical, metadata):
        """Gather the union of neighboring SWA windows for the BF16 kernel."""
        if not (
            getattr(self, "_hcu_window_device", None) is not None
            and self.kv_cache_dtype == "fp8_ds_mla"
            and self.dcp_world_size == 1 and not self.need_to_return_lse_for_decode
            and metadata.num_prefills and not metadata.num_decode_tokens
            and q.shape[0] == logical.shape[0] == metadata.num_actual_tokens
            and q.shape[1] in (32, 64)
        ):
            return None
        pages, stride = _fp8_kv_pages(cache, metadata.block_size)
        width = self._window_fp8_width(
            q.unsqueeze(0), pages, logical.unsqueeze(0), packed_prefill=True,
        )
        if width is None or width != self._indexer.window or not pages.is_contiguous():
            return None
        owners = metadata.req_id_per_token[:q.shape[0]]
        segments = metadata.query_start_loc.numel() - 1
        needed = q.shape[0] + segments * (width - 1)
        _, workspace, *_ = current_workspace_manager().get_simultaneous(*self.workspace_specs)
        if needed > workspace.shape[0]:
            return None

        from .window_prefill import pack_windows

        table = metadata.block_table
        if (table.ndim != 2 or table.shape[0] < segments or table.stride(1) != 1
                or owners.numel() != q.shape[0] or not segments):
            return None
        kv, indices = pack_windows(
            pages, logical[:, :width], owners.contiguous(), table, segments,
            metadata.block_size, stride or metadata.block_size, workspace,
        )
        out = self._packed_prefill(q, kv, indices)
        logger.info_once("HYV4 shared sliding-window prefill active (H=%d K=%d)",
                         q.shape[1], width)
        return out

    def _paged_index_prefill(self, q, cache, logical, metadata):
        """Keep the real head count when the context is too wide to unpack.

        The paged kernel expects physical slots. Map all rows once, then
        split only queries and slots. Never split the KV or the reduction.
        """
        if not (
            getattr(self, "_hcu_compressed_h32_device", None) is not None
            and self.dcp_world_size == 1 and not self.need_to_return_lse_for_decode
            and metadata.num_prefills and not metadata.num_decode_tokens
            and q.shape[0] == logical.shape[0] == metadata.num_actual_tokens
            and q.shape[0] > 1024 and self.kv_cache_dtype == "fp8_ds_mla"
            and not self._hcu_use_resident_hisparse
        ):
            return None
        pages, stride = _fp8_kv_pages(cache, metadata.block_size)
        if not self._use_compressed_h32(
            q.unsqueeze(0), pages, logical.unsqueeze(0), packed_prefill=True,
        ):
            return None
        owners = metadata.req_id_per_token[:q.shape[0]]
        slots = triton_convert_req_index_to_global_index(
            owners, metadata.block_table, logical, BLOCK_SIZE=metadata.block_size,
            BLOCK_STRIDE_ROWS=stride, NUM_TOPK_TOKENS=logical.shape[1],
        )
        outputs = []
        for rows in _query_tiles(q.shape[0]):
            result, _ = self._fp8_flash_mla_kernel(
                q[rows].unsqueeze(0), pages, slots[rows].unsqueeze(0), None,
            )
            outputs.append(result.squeeze(0))
        logger.info_once("HYV4 compressed paged prefill query tiling active")
        return torch.cat(outputs, dim=0)

    def _forward_fp8_kv_mixed_batch(
        self, q, kv_c_and_k_pe_cache, topk_indices, attn_metadata,
        kernel_metadata=None,
    ):
        fp8_fallback = super()._forward_fp8_kv_mixed_batch
        if kernel_metadata is None:
            out = self._window_prefill(q, kv_c_and_k_pe_cache, topk_indices, attn_metadata)
            if out is not None:
                return out, None
        prefill = getattr(attn_metadata, "compact_prefill", None)
        cache = kv_c_and_k_pe_cache
        if (kernel_metadata is None
                and getattr(attn_metadata, "index_prefill", None) is not None):
            out = self._index_prefill(q, cache, topk_indices, attn_metadata)
            if out is not None:
                return out, None
        if kernel_metadata is None and prefill is None and q.shape[0] > 1024:
            out = self._paged_index_prefill(q, cache, topk_indices, attn_metadata)
            if out is not None:
                return out, None
        if not (
            prefill is not None and kernel_metadata is None
            and self._hcu_fp8_ds_mla_writer and self.kv_cache_dtype == "fp8_ds_mla"
            and q.shape[0] == attn_metadata.num_actual_tokens
            and not self.need_to_return_lse_for_decode
        ):
            return fp8_fallback(q, cache, topk_indices, attn_metadata, kernel_metadata)
        block_size = attn_metadata.block_size
        pages, block_stride_rows = _fp8_kv_pages(cache, block_size)
        if not self._use_fp8_small_heads(q.unsqueeze(0), pages, topk_indices.unsqueeze(0)):
            return fp8_fallback(q, cache, topk_indices, attn_metadata, kernel_metadata)
        gather = _get_compact_prefill_gather()
        _, workspace, *_ = current_workspace_manager().get_simultaneous(*self.workspace_specs)
        if gather is None or prefill.slots.numel() > workspace.shape[0]:
            return fp8_fallback(q, cache, topk_indices, attn_metadata, kernel_metadata)

        num_decode = attn_metadata.num_decode_tokens
        decoded = None
        if num_decode:
            decoded, _ = fp8_fallback(q[:num_decode], cache, topk_indices[:num_decode], attn_metadata)
        window = self._use_window_fp8_prefix(q.unsqueeze(0), pages, topk_indices.unsqueeze(0))
        logical = topk_indices[num_decode:, :512] if window else topk_indices[num_decode:]
        request = attn_metadata.req_id_per_token[num_decode: q.shape[0]]
        indices, counts = triton_convert_req_index_to_global_index(
            request, attn_metadata.block_table, logical,
            BLOCK_SIZE=block_size, NUM_TOPK_TOKENS=logical.shape[1],
            HAS_PREFILL_WORKSPACE=True,
            prefill_workspace_request_ids=request - attn_metadata.num_decodes,
            prefill_workspace_starts=prefill.starts, return_valid_counts=True,
        )
        slots = prefill.slots
        if block_stride_rows is not None and block_stride_rows != block_size:
            # The flattened vendor cache may include gaps between Core blocks.
            physical = slots.div(block_size, rounding_mode="floor") * block_stride_rows
            physical.add_(slots.remainder(block_size)).masked_fill_(slots < 0, -1)
            slots = physical
        remap = torch.empty_like(slots)
        gathered = workspace[:slots.numel()].view(*slots.shape, 576)
        gather(pages, slots, gathered, prefill.lengths, remap, 1)
        compact = gathered.view(-1, 576).index_select(0, remap.view(-1)[:prefill.rows])
        q_prefill = q[num_decode:].contiguous()
        sinks = self._sinks_for_query(q_prefill, 1, q_prefill.shape[1])
        if sinks is not None:
            sinks = sinks.contiguous()
        out, _, _ = self._hcu_ops.sparse_fwd(
            q_prefill, compact.unsqueeze(1), indices.unsqueeze(1), self.softmax_scale,
            attn_sink=sinks, topk_length=counts,
        )
        logger.info_once("HYV4 gfx936 compact BF16 sparse prefill active (H=%d K=%d)",
                         q_prefill.shape[1], indices.shape[1])
        return (out if decoded is None else torch.cat((decoded, out))), None

    def _bf16_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor | None = None,
        actual_num_heads: int | None = None,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._hcu_ops is None:
            return super()._bf16_flash_mla_kernel(
                q, kv_c_and_k_pe_cache, topk_indices,
                topk_length, actual_num_heads, out,
            )
        heads = q.shape[1] if actual_num_heads is None else actual_num_heads
        if not 0 < heads <= q.shape[1]:
            raise ValueError("actual_num_heads must fit the query head layout")
        kernel_heads = (heads + self.prefill_padding - 1) // self.prefill_padding * self.prefill_padding
        sinks = self._sinks_for_query(q[:, :heads], 1, kernel_heads)
        # Never expose uninitialized workspace padding to the vendor kernel.
        q = q[:, :heads]
        if heads < kernel_heads:
            q = F.pad(q, (0, 0, 0, kernel_heads - heads))
        kv = kv_c_and_k_pe_cache.view(-1, 1, kv_c_and_k_pe_cache.shape[-1])
        if out is not None and (
            out.shape != (q.shape[0], kernel_heads, 512)
            or out.device != q.device or out.dtype != q.dtype
        ):
            raise ValueError("FlashMLA out must match the padded query output layout")
        # Some vendor shapes sort indices in-place. Keep Core-owned shared
        # top-k buffers immutable at this explicit ABI boundary.
        indices = topk_indices.view(q.shape[0], 1, -1).clone()
        result, _, lse = self._hcu_ops.sparse_fwd(
            q, kv, indices, self.softmax_scale,
            attn_sink=sinks, topk_length=topk_length,
        )
        if out is not None:
            out.copy_(result)
            result = out
        return result[:, :heads], lse[:, :heads]

    def _qualified_sparse_fp8_query_batch(self, q):
        return (q.ndim == 4 and q.shape[1] > 0 and (
            q.shape[0] == 1 or (getattr(self, "_hcu_fp8_grouped_batch", False)
                                and 1 < q.shape[0] <= 4 and q.shape[1] <= 6)
        ))

    def _window_fp8_width(self, q, cache, indices, *, packed_prefill=False) -> int | None:
        # Both window and compressed attention inherit this implementation.
        # Classify the live producer: DFly may replace its shared buffer after
        # construction, and an explicit Core buffer setter clears _indexer.
        from .swa import FlashWindowIndexer

        owner = getattr(self, "_indexer", None)
        if (self._hcu_window_device is None
                or type(owner) is not FlashWindowIndexer
                or type(owner.window) is not int or owner.window != 512):
            return None
        source = owner.topk_indices_buffer
        width = 512
        if getattr(self, "_hcu_window_h64", False):
            # With fewer than 64 rows, cropping can change the split-K
            # reduction. Preserve Core's full width for those short queries.
            if (not self._qualified_sparse_fp8_query_batch(q)
                    or q.shape[0] != 1 or q.shape[1] < 64
                    or (not packed_prefill and q.shape[1] > 1024)
                    or cache.ndim != 3 or cache.shape[1:] != (64, 656)
                    or not cache.is_contiguous()):
                return None
            heads = (64,)
        elif getattr(self, "_hcu_d4_window", False):
            if (q.ndim != 4 or q.shape[0] != 1
                    or cache.ndim != 3 or cache.shape[1:] != (64, 656)
                    or not cache.is_contiguous()):
                return None
            if not 4 <= q.shape[1] <= 512:
                return None
            # Keep the full index width while the H32 kernel can split
            # across CUs. Cropping here would change reduction rounding.
            if 2 * q.shape[1] <= self._hcu_decode_cus:
                if not self._hcu_d4_small_window:
                    return None
                width = 2048
            heads = (32,)
        else:
            heads = getattr(self, "_hcu_small_head_counts", (8, 16))
            if getattr(self, "_hcu_fp8_grouped_batch", False) and q.ndim == 4 and q.shape[0] > 1:
                heads = (16,)
        valid = (
            q.device == self._hcu_window_device
            and self._qualified_sparse_fp8_query_batch(q)
            and q.shape[2] in heads
            and q.shape[3] == 576
            and q.dtype == torch.bfloat16
            and self.fp8_decode_padded_heads == 64
            and cache.device == q.device and cache.dtype == torch.uint8
            and cache.ndim == 3 and cache.shape[-1] == 656
            and source.ndim == 2 and source.shape[-1] == 2048
            and source.dtype == torch.int32 and source.device == q.device
            and indices.ndim == 3
            and indices.shape == (*q.shape[:2], 2048)
            and indices.dtype == torch.int32 and indices.device == q.device
            and indices.stride(-1) == 1
        )
        return width if valid else None

    def _use_fp8_small_heads(self, q, cache, indices):
        # The public sparse API takes the real query head count. Qualification
        # uses the local BF16 Q576 layout and the worker kernel capabilities;
        # other layouts retain Core's padding. No device/env probe during replay.
        return (
            self._hcu_small_head_device is not None
            and q.device == self._hcu_small_head_device
            and self._qualified_sparse_fp8_query_batch(q)
            and (q.shape[2] in getattr(self, "_hcu_small_head_counts", (8, 16))
                 or (getattr(self, "_hcu_fp8_grouped_batch", False)
                     and q.shape[0] > 1 and q.shape[2] == 16))
            and q.shape[3] == 576
            and q.dtype == torch.bfloat16
            and self.fp8_decode_padded_heads == 64
            and cache.device == q.device and cache.dtype == torch.uint8
            and cache.ndim == 3 and cache.shape[1:] == (64, 656)
            and (cache.is_contiguous() or (
                getattr(self, "_hcu_fp8_grouped_batch", False)
                and cache.shape[0] > 0
                and cache.stride(0) >= 64 * 656
                and cache.stride(0) % (64 * 656) == 0
                and cache.stride(1) == 656 and cache.stride(2) == 1
                and cache.storage_offset() % 16 == 0
            ))
            and indices.ndim == 3
            and indices.shape[:2] == q.shape[:2]
            and indices.shape[-1] in (512, 2048)
            and indices.dtype == torch.int32 and indices.device == q.device
            and indices.stride(-1) == 1
        )

    def _use_compressed_h32(self, q, cache, indices, *, packed_prefill=False):
        # Never let a window fallback (including an explicit opt-out) use
        # the compressed path. Core buffer replacement clears the owner.
        dev = getattr(self, "_hcu_compressed_h32_device", None)
        if dev is None:
            return False
        from .compressed_indexer import FlashCompressedIndexer

        owner = getattr(self, "_indexer", None)
        return (
            type(owner) is FlashCompressedIndexer
            and q.device == dev and q.ndim == 4
            and q.shape[0] == 1 and q.shape[1] >= 1
            and (packed_prefill or q.shape[1] <= 1024)
            and q.shape[2:] == (32, 576) and q.dtype == torch.bfloat16
            and self.fp8_decode_padded_heads == 64
            and cache.device == dev and cache.dtype == torch.uint8
            and cache.ndim == 3 and cache.shape[1:] == (64, 656)
            and cache.is_contiguous() and indices.device == dev
            and indices.ndim == 3 and indices.shape == (*q.shape[:2], 2048)
            and indices.dtype == torch.int32 and indices.stride(-1) == 1
        )

    def _index_prefill(self, q, cache, logical, metadata):
        if not (
            getattr(self, "_hcu_compressed_h32_device", None) is not None
            and self.dcp_world_size == 1 and not self.need_to_return_lse_for_decode
            and metadata.num_prefills and not metadata.num_decode_tokens
            and q.shape[0] == metadata.num_actual_tokens and logical.is_contiguous()
        ):
            return None
        pages, stride = _fp8_kv_pages(cache, metadata.block_size)
        if not self._use_compressed_h32(
            q.unsqueeze(0), pages, logical.unsqueeze(0), packed_prefill=True,
        ):
            return None
        plan = metadata.index_prefill
        _, workspace, *_ = current_workspace_manager().get_simultaneous(*self.workspace_specs)
        if plan.layout.count > workspace.shape[0]:
            return None
        if not plan.prepare(
            metadata.block_table, metadata.block_size, stride or metadata.block_size,
        ):
            return None
        from .index_prefill import rebase, unpack

        kv = unpack(pages, plan.slots, workspace)
        owners = metadata.req_id_per_token[:q.shape[0]]
        indices = rebase(
            logical, owners.contiguous(), plan.segments, plan.slots,
            pages.shape[0] * pages.shape[1],
        )
        out = self._packed_prefill(q, kv, indices.unsqueeze(1))
        logger.info_once("HYV4 compressed sparse prefill KV reuse active")
        return out

    def _decode_h16_width(self, q, cache, indices) -> int | None:
        # Keep every compressed/draft index. For small batches padding to
        # 32 preserves the H64 split-K reduction; using 16 heads directly
        # changes it. Use 16 only above the device's split threshold.
        dev = getattr(self, "_hcu_decode_h16_device", None)
        if (dev is None or q.device != dev or q.ndim != 4 or q.shape[0] != 1
                or not 4 <= q.shape[1] <= 512 or q.shape[2:] != (16, 576)
                or q.dtype != torch.bfloat16 or self.fp8_decode_padded_heads != 64
                or cache.device != dev or cache.dtype != torch.uint8
                or cache.ndim != 3 or cache.shape[1:] != (64, 656)
                or not cache.is_contiguous() or indices.device != dev
                or indices.ndim != 3 or indices.shape[:2] != q.shape[:2]
                or indices.shape[-1] not in (2048, 2176)
                or indices.dtype != torch.int32 or indices.stride(-1) != 1):
            return None
        return 32 if q.shape[1] <= self._hcu_decode_cus else 16

    def _fp8_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        kernel_metadata: FlashMLASparseMetadata.FP8KernelMetadata | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._hcu_ops is None:
            return super()._fp8_flash_mla_kernel(
                q, kv_c_and_k_pe_cache, topk_indices, kernel_metadata
            )
        window_width = self._window_fp8_width(
            q, kv_c_and_k_pe_cache, topk_indices
        )
        use_small_heads = self._use_fp8_small_heads(
            q, kv_c_and_k_pe_cache, topk_indices
        ) or self._use_compressed_h32(q, kv_c_and_k_pe_cache, topk_indices)
        d4_window = window_width is not None and getattr(self, "_hcu_d4_window", False)
        if d4_window:
            # Never change the shared H64 scheduler or crop compressed indices.
            use_small_heads = True
        decode_heads = self._decode_h16_width(q, kv_c_and_k_pe_cache, topk_indices)
        heads = q.shape[2]
        if decode_heads == heads:
            use_small_heads = True
        padded = heads if use_small_heads else (decode_heads or self.fp8_decode_padded_heads)
        sinks = self._sinks_for_query(q, 2, padded)
        if use_small_heads:
            # Core's query workspace can retain a padded 64-head row stride.
            q = q.contiguous()
            if sinks is not None:
                sinks = sinks.contiguous()
        elif heads < padded:
            q = F.pad(q, (0, 0, 0, padded - heads))
        # IndexGroup paths may deliberately omit kernel metadata. A fresh
        # vendor scheduler is valid for sparse decode (no dummy tables needed).
        if kernel_metadata is None or use_small_heads or decode_heads is not None:
            # Core may already have initialized its shared scheduler for H64
            # or a different top-k width. Never mutate/reuse it for real heads.
            scheduler, _ = self._hcu_ops.get_metadata()
            table = lengths = None
        else:
            scheduler = kernel_metadata.scheduler_metadata
            table = kernel_metadata.dummy_block_table
            lengths = kernel_metadata.cache_lens
        if window_width == 512:
            # Core has already remapped physical indices. Window producers
            # populate only the first 512 columns; preserve the shared 2048
            # source and its scheduler for compressed attention.
            topk_indices = topk_indices[..., :512]
            if kernel_metadata is not None and not use_small_heads:
                scheduler, _ = self._hcu_ops.get_metadata()
        result, lse = self._hcu_ops.with_kvcache(
            q=q,
            k_cache=kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(-2),
            block_table=table,
            cache_seqlens=lengths,
            head_dim_v=512,
            tile_scheduler_metadata=scheduler,
            softmax_scale=self.softmax_scale,
            is_fp8_kvcache=True,
            indices=topk_indices.clone(),
            attn_sink=sinks,
        )
        if window_width == 512 and getattr(self, "_hcu_window_h64", False):
            logger.info_once("HYV4 window FlashMLA H64 K512 active")
        if use_small_heads and heads == 32 and not d4_window:
            logger.info_once("HYV4 compressed FlashMLA H32 K2048 active")
        if d4_window and torch.cuda.is_current_stream_capturing():
            # Report the two kernel widths independently to worker inspection.
            rows = (self._hcu_d4_capture_rows if window_width == 512
                    else self._hcu_d4_full_width_rows)
            rows.add(q.shape[1])
        return result[:, :, :heads], lse[:, :heads]


class FlashSparseKernelBackend(CoreSinkBackend):
    @staticmethod
    def get_impl_cls():
        return FlashSparseImpl

    @classmethod
    def supports_pcp(cls):
        return True

    @classmethod
    def supports_dcp(cls):
        return False
