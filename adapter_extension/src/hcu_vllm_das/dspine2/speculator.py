# SPDX-License-Identifier: Apache-2.0
"""Qwen4 DSpine2 integration for the vLLM 0.33 V2 runner."""

import os
from pathlib import Path

import torch
from safetensors.torch import load_file
from vllm.logger import init_logger
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from ..environment import _flag, qwen4_optional_ops_enabled
from .graph import DraftGraphs, DraftInputs
from .memory import advance_boundary, gather_qsa, selected_positions, ssm_slots
from .model import GDN_LAYERS, QSA_LAYERS, TAPS, Qwen4DSpine2DraftModel

logger = init_logger(__name__)


_TAIL_GRAPH = "VLLM_HCU_QWEN4_DSPINE2_TAIL_GRAPH"


def _draft_graphs_enabled():
    return (
        qwen4_optional_ops_enabled()
        and _flag("VLLM_HCU_DSPINE2_GRAPH", default=True)
        and _flag(_TAIL_GRAPH, default=True)
    )


def _tail_graph_enabled(device):
    if device.type != "cuda" or not _draft_graphs_enabled():
        return False
    # An explicit true opts into tail graphs beyond the default architecture.
    if _TAIL_GRAPH in os.environ:
        return True
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx936"


def _chunks(n, limit, *, exact_graphs=False):
    # Only dispatch exact profiled shapes. Do not pad with another request's state.
    start = 0
    while start < n:
        size = min(limit, n - start)
        # Only one extra graph above eight. A 9..15 tail needs two smaller
        # replays so no request is padded or evaluated through the eager path.
        if 8 < size < 16:
            size = 8
        if not exact_graphs:
            size = 1 << (size.bit_length() - 1)
        yield slice(start, start + size)
        start += size


class DSpine2Speculator(DraftModelSpeculator):
    draft_graphs = None
    num_query_per_req = 8
    _chunk_limit = 2
    _read_qsa = None
    _exact_graphs = False
    _capture_local = False

    def load_draft_model(self, target_model, target_attn_layer_names):
        lm = getattr(target_model, "language_model", target_model)
        layers = lm.model.layers
        self.qsa = {i: layers[i].self_attn for i in QSA_LAYERS}
        self.gdn = {i: layers[i].linear_attn for i in GDN_LAYERS}
        # Append GDN convolution inputs after the five normal DFlash taps.
        target_model.set_aux_hidden_state_layers(TAPS + GDN_LAYERS)
        self._owners = [None] * self.max_num_reqs
        self.boundaries = {
            i: torch.zeros(
                self.max_num_reqs, 3, 2048, device=self.device, dtype=torch.bfloat16
            )
            for i in GDN_LAYERS
        }
        draft = Qwen4DSpine2DraftModel(vllm_config=self.vllm_config)
        path = Path(self.draft_model_config.model) / "model.safetensors"
        weights = load_file(str(path), device=str(self.device))
        draft.bind(
            weights,
            lm.model.embed_tokens.weight,
            lm.lm_head.weight,
            max_batch=16 if self.max_num_reqs >= 16 else 8,
        )
        if _tail_graph_enabled(self.device):
            props = torch.cuda.get_device_properties(self.device)
            if getattr(props, "gcnArchName", "").split(":")[0] == "gfx936":
                from .qsa_read import read

                self._read_qsa = read
                self._exact_graphs = draft._lookup is not None
                self._chunk_limit = draft.chunk_limit
        return draft.eval()

    def set_attn(
        self,
        model_state,
        kv_cache_config,
        block_tables,
        target_input_buffers,
        target_attn_groups,
    ):
        # No draft cache or draft metadata builders. propose reads target metadata.
        self.model_state = model_state
        # A prefix hit / PD import can start at nonzero positions. Clear the
        # missing taps on slot reuse even if the new request skips prefill.
        if getattr(model_state, "_dspine2_reset", False):
            return
        add = model_state.add_request

        def add_request(req_index, new_req_data):
            for pool in self.boundaries.values():
                pool[req_index].zero_()
            return add(req_index, new_req_data)

        model_state.add_request = add_request
        model_state._dspine2_reset = True

    def _graphs_enabled(self, cudagraph_mode):
        from vllm.config.compilation import CUDAGraphMode

        return (
            cudagraph_mode != CUDAGraphMode.NONE
            and not self.vllm_config.model_config.enforce_eager
            and not self.speculative_config.enforce_eager
            and _draft_graphs_enabled()
        )

    def init_cudagraph_manager(self, cudagraph_mode):
        from vllm.config.compilation import CUDAGraphMode

        self.draft_graphs = None
        self._capture_local = False
        if self._graphs_enabled(cudagraph_mode):
            # Only one manager may capture a given draft forward. The packed
            # gfx936 path stages exact shapes, including the 16-request graph.
            if self._exact_graphs:
                self._capture_local = True
                return
            self.draft_graphs = DraftGraphs(
                self.vllm_config, self.device, CUDAGraphMode.FULL_DECODE_ONLY, 8
            )
        else:
            if self._exact_graphs and getattr(self, "model", None) is not None:
                self.model._full.clear()
            logger.info("DSpine2 eager draft, target graph mode %s", cudagraph_mode)

    @torch.inference_mode()
    def capture(self):
        if self._capture_local:
            # Explicit KV capacity can skip the initial memory profile.
            limit = next(
                _chunks(self.max_num_reqs, self._chunk_limit, exact_graphs=True)
            ).stop
            if limit not in self.model._full:
                self._profile(limit)
        elif self.draft_graphs is not None:
            self.draft_graphs.capture_draft(self.model, min(8, self.max_num_reqs))
            logger.info(
                "DSpine2 captured HIP graphs, request buckets %s",
                self.draft_graphs.sizes,
            )

    def _profile(self, n):
        if not self._capture_local:
            return DraftInputs(n, self.device).forward(self.model, n)

        # The exact graph clones each layer input. Reuse one profiling buffer.
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(n, *shape, device=self.device, dtype=dtype)

        memory = (zeros(2048, 2, 512), zeros(2048, dtype=torch.bool))
        return self.model(
            zeros(dtype=torch.long),
            zeros(dtype=torch.long),
            last=zeros(2048),
            aux=zeros(5, 2048),
            qsa_memory=lambda _: memory,
            capture_tail=True,
            gdn_memory={
                i: (zeros(32, 128, 128, dtype=torch.float32), zeros(3, 2048))
                for i in GDN_LAYERS
            },
        )

    @torch.inference_mode()
    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync_state=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
        num_speculative_tokens=None,
    ):
        n = input_batch.num_reqs
        # Bound the eager vocab gathers and SSM workspaces independently of batch size.
        if dummy_run and is_profile and self._exact_graphs:
            # V2 profiles memory before initialize_kv_cache sets up graph managers.
            self._capture_local = self._graphs_enabled(
                self.vllm_config.compilation_config.cudagraph_mode
            )
        graphs = self.draft_graphs
        replay = graphs is not None and bool(graphs.graphs)
        chunk = self._chunk_limit if self._capture_local else 2
        if replay:
            chunk = min(8, self.max_num_reqs)
        forward = graphs.replay_draft if replay else self.model
        if dummy_run:
            if is_profile and n:
                self._profile(
                    next(_chunks(n, chunk, exact_graphs=self._exact_graphs)).stop
                )
            return self.draft_tokens[:n]
        if aux_hidden_states is None or len(aux_hidden_states) != 7:
            raise RuntimeError("DSpine2 requires five HC mix and two GDN input taps")
        reqs = input_batch.idx_mapping.long()
        if self.vllm_config.cache_config.enable_prefix_caching and not getattr(
            getattr(self, "model_state", None), "_dspine2_reset", False
        ):
            # A prefix hit can start at a nonzero position with fewer than
            # three fresh rows. Never borrow a previous request's GDN taps.
            fresh = []
            for slot, name in zip(
                input_batch.idx_mapping_np[:n], input_batch.req_ids[:n]
            ):
                if self._owners[slot] != name:
                    fresh.append(slot)
                    self._owners[slot] = name
            if fresh:
                slots_to_clear = torch.tensor(fresh, device=self.device)
                for pool in self.boundaries.values():
                    pool.index_fill_(0, slots_to_clear, 0)
        starts = input_batch.query_start_loc[:n]
        ends = input_batch.query_start_loc[1 : n + 1] - num_rejected[:n]
        rows = ends.long() - 1
        positions = input_batch.positions
        lengths = positions[rows] + 1
        token = torch.where(
            num_sampled[:n] > 0, last_sampled[reqs, 0], next_prefill_tokens[0, reqs]
        ).long()
        boundaries, slots = {}, {}
        for i, tap in zip(GDN_LAYERS, aux_hidden_states[5:]):
            boundaries[i] = advance_boundary(
                self.boundaries[i], reqs, starts, ends, positions, tap
            )
            slots[i] = ssm_slots(attn_metadata[self.gdn[i].prefix], ends - starts)

        for batch in _chunks(n, chunk, exact_graphs=self._exact_graphs):
            indices = rows[batch]

            def qsa_memory(i, batch=batch, indices=indices):
                layer = self.qsa[i]
                meta = attn_metadata[layer.layer_name]
                table = meta.block_table[batch]
                # The CPU upper bound avoids a device sync and the sparse sort
                # for short batches, including the common first decode step.
                if meta.max_seq_len <= 2048:
                    col = torch.arange(meta.max_seq_len, device=self.device)
                    logical = torch.where(col < lengths[batch, None], col, -1)
                else:
                    raw = layer.topk_indices_buffer[indices]
                    if self._read_qsa is not None:
                        result = self._read_qsa(
                            layer.kv_cache,
                            table,
                            raw,
                            lengths[batch],
                            getattr(layer, "_k_scale", None),
                            getattr(layer, "_v_scale", None),
                        )
                        if result is not None:
                            logger.info_once("DSpine2 using fused E5M2 QSA prefix read")
                            return result
                    logical = selected_positions(raw, lengths[batch])
                return gather_qsa(
                    layer.kv_cache,
                    table,
                    logical,
                    getattr(layer, "_k_scale", None),
                    getattr(layer, "_v_scale", None),
                )

            gdn = {
                i: (self.gdn[i].kv_cache[1][slots[i][batch]], boundaries[i][batch])
                for i in GDN_LAYERS
            }
            self.draft_tokens[batch] = forward(
                token[batch],
                lengths[batch],
                last=last_hidden_states[indices],
                aux=torch.stack([x[indices] for x in aux_hidden_states[:5]], 1),
                qsa_memory=qsa_memory,
                gdn_memory=gdn,
            )
        return self.draft_tokens[:n]
