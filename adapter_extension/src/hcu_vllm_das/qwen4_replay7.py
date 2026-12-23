# SPDX-License-Identifier: Apache-2.0
"""DSpine2 b8 one-step replay. Keep the convolution window and one SSM page."""

import logging
from copy import copy
from dataclasses import replace
from functools import wraps

import torch

from .qwen4_gdn_replay import _Replay

logger = logging.getLogger(__name__)


def _subset(ctx, indices):
    part = copy(ctx)
    part.num_states = len(indices)
    selection = torch.tensor(
        indices, device=ctx.state_conv_widths.device, dtype=torch.long
    )
    for field in (
        "state_base_addrs",
        "state_block_strides",
        "state_elem_sizes",
        "state_inner_sizes",
        "state_conv_widths",
        "state_group_indices",
        "state_dim_row_count",
        "state_dim_row_stride",
    ):
        setattr(part, field, getattr(ctx, field).index_select(0, selection))
    return part


class AlignedContext:
    def __init__(self, ctx, layers):
        self.ctx = ctx
        widths = ctx.state_conv_widths.tolist()
        temporal = [i for i, w in enumerate(widths) if w == 0]
        conv = [i for i, w in enumerate(widths) if w > 0]
        addrs = ctx.state_base_addrs.tolist()
        groups = ctx.state_group_indices.tolist()
        tables = ctx.block_table_ptrs.tolist()
        states = [layer.kv_cache[1] for layer in layers]
        if (
            len(temporal) != len(layers)
            or not conv
            or {addrs[i] for i in temporal} != {s.data_ptr() for s in states}
            or ctx.aligned_state_indices.shape[2] != 1
            or ctx.block_table_stride_req <= 0
        ):
            raise RuntimeError("Unexpected DSpine2 compact page layout")
        self.tables = torch.tensor(
            [
                (tables[groups[addrs.index(s.data_ptr())]], s.data_ptr(), s.stride(0))
                for s in states
            ],
            device=states[0].device,
            dtype=torch.int64,
        )
        self.conv = _subset(ctx, conv)
        self.temporal = _subset(ctx, temporal)
        self.zero = torch.zeros_like(ctx.num_accepted_tokens_out)

    def compute_aligned_state_indices(self, seq_lens, num_reqs):
        # Accepted offset still selects the convolution window. Temporal
        # state has already been committed at offset zero for every layer.
        ids = self.ctx.compute_aligned_state_indices(seq_lens, num_reqs)
        return ids.expand(-1, -1, 8)

    def run_fused_precopy(self, n, state_idx, src, bias, mapping):
        self.conv.run_fused_precopy(n, state_idx, src, bias, mapping)
        self.temporal.run_fused_precopy(n, state_idx, src, self.zero, mapping)

    def run_fused_postprocess_align(self, *args):
        # HIP replay already wrote any crossed temporal checkpoint.
        self.conv.run_fused_postprocess_align(*args)


class CompactReplay(_Replay):
    width = 8
    symbol = "gdn_replay7_commit"

    def bind(self, ctx):
        if len(self.layers) != 30:
            raise ValueError("DSpine2 replay requires all 30 GDN layers")
        self.aligned = AlignedContext(ctx, self.layers)
        self.extra = (self.aligned.tables.data_ptr(), ctx.block_table_stride_req)
        logger.warning(
            "DSpine2 replay bound %d layers with one running page", len(self.layers)
        )
        return self.aligned

    def begin(self, batch):
        self.active = False
        self.order = None
        self.prefill_extension = getattr(batch, "prefill_runs_as_decode_np", None)
        self.rows.zero_()

    def record(self, meta):
        self.active = meta.num_spec_decodes > 0
        self.order = None
        if self.active and meta.num_prefills:
            # Mixed steps pack verification rows in stable batch order.
            masks = meta.spec_sequence_masks_cpu
            if masks is None or masks.device.type != "cpu":
                raise RuntimeError("Missing DSpine2 verification order")
            ids = masks.nonzero().flatten()
            if ids.numel() != meta.num_spec_decodes:
                raise RuntimeError("Invalid DSpine2 verification count")
            self.order = ids.to(self.rows.device, non_blocking=True)

    def finish(self, mapping, sampled, computed, block_size):
        if not self.active:
            return
        # V2 can route one prompt token (plus placeholder drafts) through
        # verification. An intermediate chunk advances SSM without sampling.
        # Correct only replay counts in request order, before mixed packing.
        mask = self.prefill_extension
        if mask is not None and mask.any() and isinstance(sampled, torch.Tensor):
            extension = torch.from_numpy(mask).to(sampled.device, non_blocking=True)
            counts = sampled[: mapping.numel()]
            sampled = torch.where(extension & (counts == 0), 1, counts)
        if self.order is not None:
            mapping = mapping.index_select(0, self.order)
            sampled = sampled.index_select(0, self.order)
        super().finish(mapping, sampled, computed, block_size)


def install_specs():
    # GDN and PLE checkpoint wrappers may retain different bound implementations
    # of MambaBase.get_kv_cache_spec. Normalize the final layer map atomically.
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    original = GPUModelRunner.get_kv_cache_spec
    if getattr(original, "_hcu_compact", False):
        return

    @wraps(original)
    def get_specs(self):
        result = original(self)
        if not getattr(
            self.vllm_config.speculative_config, "_hcu_dspine_replay7", False
        ):
            return result
        return {
            name: replace(spec, num_speculative_blocks=0)
            if isinstance(spec, MambaSpec)
            else spec
            for name, spec in result.items()
        }

    get_specs._hcu_compact = True
    GPUModelRunner.get_kv_cache_spec = get_specs


def install_compact(state):
    init = state.initialize_kv_cache
    prepare = state.prepare_attn

    @wraps(init)
    def initialize_cache(self, *args, **kwargs):
        result = init(self, *args, **kwargs)
        if isinstance(self._replay, CompactReplay):
            self._mamba_ctx = self._replay.bind(self._mamba_ctx)
        return result

    @wraps(prepare)
    def prepare_attn(self, *args, **kwargs):
        result = prepare(self, *args, **kwargs)
        if isinstance(self._replay, CompactReplay):
            self._replay.record(result[self._replay.layers[0].prefix])
        return result

    state.initialize_kv_cache = initialize_cache
    state.prepare_attn = prepare_attn


def mixed_step(layer, metadata, decode, prefill, inputs, out):
    meta = metadata[layer.prefix]
    spec = replace(
        meta,
        num_prefills=0,
        num_prefill_tokens=0,
        num_actual_tokens=meta.num_spec_decode_tokens,
    )
    plain = replace(
        meta,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        spec_sequence_masks=None,
        spec_sequence_masks_cpu=None,
        spec_token_indx=None,
        non_spec_token_indx=None,
        spec_state_indices_tensor=None,
        spec_query_start_loc=None,
        num_accepted_tokens=None,
        num_actual_tokens=meta.num_prefill_tokens,
    )
    rows = meta.spec_token_indx.long()
    verified = out.new_empty((rows.numel(), *out.shape[1:]))
    decode(layer, *(x.index_select(0, rows) for x in inputs), verified, spec)
    out.index_copy_(0, rows, verified)
    rows = meta.non_spec_token_indx.long()
    prompt = out.new_empty((rows.numel(), *out.shape[1:]))
    metadata[layer.prefix] = plain
    try:
        prefill(layer, *(x.index_select(0, rows) for x in inputs), prompt)
    finally:
        metadata[layer.prefix] = meta
    out.index_copy_(0, rows, prompt)
