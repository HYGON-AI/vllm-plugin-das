# SPDX-License-Identifier: Apache-2.0
"""Qwen4 DSpine2 integration for the vLLM 0.33 V2 runner."""

import logging
from pathlib import Path

import torch
from safetensors.torch import load_file
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from ..environment import _flag
from .graph import DraftGraphs, DraftInputs
from .memory import advance_boundary, gather_qsa, selected_positions, ssm_slots
from .model import GDN_LAYERS, QSA_LAYERS, TAPS, Qwen4DSpine2DraftModel


logger = logging.getLogger(f"vllm.{__name__}")


class DSpine2Speculator(DraftModelSpeculator):
    draft_graphs = None
    num_query_per_req = 8

    def load_draft_model(self, target_model, target_attn_layer_names):
        lm = getattr(target_model, "language_model", target_model)
        layers = lm.model.layers
        self.qsa = {i: layers[i].self_attn for i in QSA_LAYERS}
        self.gdn = {i: layers[i].linear_attn for i in GDN_LAYERS}
        # Append GDN convolution inputs after the five normal DFlash taps.
        target_model.set_aux_hidden_state_layers(TAPS + GDN_LAYERS)
        self.boundaries = {
            i: torch.zeros(
                self.max_num_reqs, 3, 2048, device=self.device, dtype=torch.bfloat16
            )
            for i in GDN_LAYERS
        }
        draft = Qwen4DSpine2DraftModel(vllm_config=self.vllm_config)
        path = Path(self.draft_model_config.model) / "model.safetensors"
        weights = load_file(str(path), device=str(self.device))
        draft.bind(weights, lm.model.embed_tokens.weight, lm.lm_head.weight)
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

    def init_cudagraph_manager(self, cudagraph_mode):
        from vllm.config.compilation import CUDAGraphMode

        self.draft_graphs = None
        if (
            cudagraph_mode != CUDAGraphMode.NONE
            and not self.vllm_config.model_config.enforce_eager
            and not self.speculative_config.enforce_eager
            and _flag("VLLM_HCU_DSPINE2_GRAPH", default=True)
        ):
            self.draft_graphs = DraftGraphs(
                self.vllm_config, self.device, CUDAGraphMode.FULL_DECODE_ONLY, 8
            )
        else:
            logger.info("DSpine2 eager draft, target graph mode %s", cudagraph_mode)

    @torch.inference_mode()
    def capture(self):
        if self.draft_graphs is not None:
            self.draft_graphs.capture_draft(self.model, min(8, self.max_num_reqs))
            logger.info(
                "DSpine2 captured HIP graphs, request buckets %s",
                self.draft_graphs.sizes,
            )

    def _profile(self, n):
        return DraftInputs(n, self.device).forward(self.model, n)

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
        graphs = self.draft_graphs
        replay = graphs is not None and bool(graphs.graphs)
        chunk = min(8, self.max_num_reqs) if replay else 2
        forward = graphs.replay_draft if replay else self.model
        if dummy_run:
            if is_profile:
                self._profile(min(chunk, n))
            return self.draft_tokens[:n]
        if aux_hidden_states is None or len(aux_hidden_states) != 7:
            raise RuntimeError("DSpine2 requires five HC mix and two GDN input taps")
        reqs = input_batch.idx_mapping.long()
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

        for start in range(0, n, chunk):
            batch = slice(start, min(start + chunk, n))
            indices = rows[batch]

            def qsa_memory(i):
                layer = self.qsa[i]
                meta = attn_metadata[layer.layer_name]
                table = meta.block_table[batch]
                # The CPU upper bound avoids a device sync and the sparse sort
                # for short batches, including the common first decode step.
                if meta.max_seq_len <= 2048:
                    col = torch.arange(meta.max_seq_len, device=self.device)
                    logical = torch.where(col < lengths[batch, None], col, -1)
                else:
                    logical = selected_positions(
                        layer.topk_indices_buffer[indices], lengths[batch]
                    )
                scales = None
                if getattr(layer, "kv_cache_dtype", None) == "fp8_e5m2":
                    scales = (layer._k_scale, layer._v_scale)
                return gather_qsa(layer.kv_cache, table, logical, scales)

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
