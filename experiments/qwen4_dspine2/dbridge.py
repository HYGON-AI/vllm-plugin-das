"""Opt-in Qwen4 V2 adapter. TP1, BF16 QSA, no cached prefixes."""

import torch
from hcu_vllm_das.environment import optional_custom_ops_allowed
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

from dspine_local.model import Qwen4DSpine2DraftModel
from dspine_local.tail_and_commit import _normalize_qsa_phys_slots_kernel
from prepare import draft_path

QSA = (23, 27, 31, 35, 39)
AUX = (20, 24, 28, 32, 36)
GDN = (34, 38)


def kv_heads(cache):
    if cache.ndim != 4 or cache.dtype != torch.bfloat16 or cache.size(-1) != 512:
        raise ValueError((cache.shape, cache.dtype))
    if cache.size(1) == 2 and cache.size(2) > 2:
        return cache.split(256, -1)
    if cache.size(2) == 2 and cache.size(1) > 2:
        return cache.transpose(1, 2).split(256, -1)
    raise ValueError(cache.shape)


def tap(mod, args, kwargs):
    h = kwargs.get("hidden_states")
    if h is None:
        h = args[0]
    mod.dspine_input[: h.shape[0]].copy_(h)


class DSpine2(BaseSpeculator):
    supports_mm_inputs = False
    draft_logits = None

    def __init__(self, c, device, rs):
        if c.parallel_config.world_size != 1 or c.cache_config.enable_prefix_caching:
            raise ValueError("DSPINE2 experiment requires TP1 and no prefix caching")
        if not optional_custom_ops_allowed():
            raise ValueError("DSpine2 requires HCU custom ops")
        if (
            c.scheduler_config.max_num_seqs > 16
            or c.parallel_config.data_parallel_size != 1
        ):
            raise ValueError("DSpine2 requires DP1 and at most 16 sequences")
        self.checkpoint = draft_path()
        self.c = c
        self.device = device
        self.rs = rs
        self.cap = c.scheduler_config.max_num_seqs
        self.graphs = {}

        self.num_speculative_steps = 7
        self.missing = torch.full((self.cap, 7), -1, device=device, dtype=torch.long)

    @torch.inference_mode()
    def bind(self, runner):
        self.runner = runner
        lm = runner.model.language_model
        layers = lm.model.layers
        embed = lm.model.embed_tokens.weight
        head = lm.lm_head.weight
        for x in (embed, head):
            if (
                x.dtype != torch.bfloat16
                or x.ndim != 2
                or x.shape[1] != 2048
                or x.shape[0] < 248320
            ):
                raise ValueError("Expected Qwen4 BF16 vocabulary with hidden size 2048")
        self.taps = {}
        self.history = {}
        self.qsa = {i: layers[i].self_attn for i in QSA}
        self.gdn = {i: layers[i].linear_attn for i in GDN}
        for i in AUX + GDN:
            layer = layers[i].linear_attn
            buf = torch.empty(
                (self.c.scheduler_config.max_num_batched_tokens, 2048),
                device=self.device,
                dtype=torch.bfloat16,
            )
            layer.register_buffer("dspine_input", buf, persistent=False)
            layer.register_forward_pre_hook(tap, with_kwargs=True)
            self.taps[i] = buf
        for i in GDN:
            self.history[i] = torch.zeros(
                (self.cap, 3, 2048), device=self.device, dtype=torch.bfloat16
            )
        self.weights = (embed, head)
        # Budget for BF16 packing before the target allocates its KV cache.
        self.reserve = torch.empty(3 * 1024**3, device=self.device, dtype=torch.uint8)

    @torch.inference_mode()
    def load_weights(self):
        embed, head = self.weights
        del self.reserve
        torch.cuda.empty_cache()
        self.model = Qwen4DSpine2DraftModel.from_pretrained(
            self.checkpoint, device="cpu"
        )
        self.model.bind_target_vocab_and_pack(
            embed[:248320],
            head[:248320],
            device=self.device,
            use_fp8=False,
            max_bs=self.cap,
        )

    def init_cudagraph_manager(self, cudagraph_mode):
        self.graphs.clear()
        self.group = {
            name: i
            for i, g in enumerate(self.runner.kv_cache_config.kv_cache_groups)
            for name in g.layer_names
        }
        if self.c.cache_config.mamba_cache_mode != "none":
            raise ValueError("require uncached GDN")

    def capture(self):
        if hasattr(self, "reserve"):
            self.load_weights()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            k, v = {}, {}
            for i, m in self.qsa.items():
                cache = m.kv_cache
                k[i], v[i] = kv_heads(cache)
            for b in (1, 2, 4, 8):
                if b > self.cap:
                    continue

                def zeros(*s, dtype=torch.bfloat16):
                    return torch.zeros(*s, device=self.device, dtype=dtype)

                z = {
                    "anc_tok": zeros(b, dtype=torch.long),
                    "anc_pos": zeros(b, dtype=torch.long),
                    "valid_prev": zeros(b, dtype=torch.bool),
                    "h_prev": zeros(b, 2048),
                    "aux_prev": zeros(b, 5, 2048),
                    "qsa_k_pools": k,
                    "qsa_v_pools": v,
                    "qsa_sel_slots": {
                        i: zeros(b, 2048, dtype=torch.int32) for i in QSA
                    },
                    "qsa_sel_cnts": {i: zeros(b, dtype=torch.int32) for i in QSA},
                    "gdn_ssm_pools": {
                        i: zeros(b, 32, 128, 128, dtype=m.kv_cache[1].dtype)
                        for i, m in self.gdn.items()
                    },
                    "gdn_mamba_slots": None,
                    "gdn_bnd_x": {i: zeros(b, 3, 2048) for i in GDN},
                    "gdn_bnd_valid": zeros(b, 3, dtype=torch.bool),
                    "gdn_k_last": True,
                }
                for _ in range(3):
                    self.model.forward_draft_step(**z)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    y = self.model.forward_draft_step(**z)[0].clone()
                self.graphs[b] = (graph, z, y)

        torch.cuda.current_stream().wait_stream(stream)

    def prepare(
        self, batch, last_hidden_states, num_sampled, num_rejected, last_sampled
    ):
        b = batch.num_reqs
        idx = batch.idx_mapping[:b].long()
        loc = batch.query_start_loc[: b + 1].long()
        win = loc[1:] - num_rejected[:b].long() - 1
        lengths = self.rs.num_computed_tokens.gpu[idx].long()
        rows = torch.arange(b, device=self.device)
        anchor = last_sampled.view(-1)[idx]
        aux = torch.stack([self.taps[i][win] for i in AUX], dim=1)
        h = last_hidden_states[win].contiguous()
        assert h.shape == (b, 2048)
        offsets = torch.arange(-2, 1, device=self.device)
        valid = (lengths[:, None] + offsets) > 0
        bnd = {}
        gather = win[:, None] + offsets
        prior = (gather - loc[:-1, None] + 3).clamp(0, 2)
        for i in GDN:
            hist = self.history[i]
            old = hist[idx[:, None], prior]
            new = self.taps[i][gather.clamp_min(0)]
            merged = torch.where((gather >= loc[:-1, None]).unsqueeze(-1), new, old)
            bnd[i] = torch.where(valid.unsqueeze(-1), merged, 0)
            hist[idx] = bnd[i]
        tables = self.runner.block_tables.input_block_tables
        k, v, ssm, slots, cnts = {}, {}, {}, {}, {}
        for i, m in self.qsa.items():
            cache = m.kv_cache
            k[i], v[i] = kv_heads(cache)
            table = tables[self.group[m.layer_name]][:b]
            ps = k[i].shape[2]
            rtt = (
                table[:, :, None] * ps
                + torch.arange(ps, dtype=torch.int32, device=self.device)
            ).flatten(1)
            raw = m.topk_indices_buffer
            slots[i] = torch.empty(b, 2048, dtype=torch.int32, device=self.device)
            cnts[i] = torch.empty(b, dtype=torch.int32, device=self.device)
            _normalize_qsa_phys_slots_kernel[(b,)](
                raw,
                win,
                rows,
                lengths,
                rtt,
                slots[i],
                cnts[i],
                raw.stride(0),
                rtt.stride(0),
                K_RAW=raw.shape[1],
                K_SEL=2048,
                W_LOC=512,
                IS_BLOCK_IDX=False,
                COMPRESS_RATIO=4,
                num_warps=4,
            )
        for i, m in self.gdn.items():
            table = tables[self.group[m.prefix]]
            state = m.kv_cache[1]
            col = (num_sampled[:b].long() - 1).clamp_min(0)
            assert table.shape[1] >= 8 and state.shape[1:] == (32, 128, 128), (
                table.shape,
                state.shape,
            )
            ssm[i] = state[table[rows, col].long()]
        return {
            "anc_tok": anchor,
            "anc_pos": lengths,
            "valid_prev": lengths > 0,
            "h_prev": h,
            "aux_prev": aux,
            "qsa_k_pools": k,
            "qsa_v_pools": v,
            "qsa_sel_slots": slots,
            "qsa_sel_cnts": cnts,
            "gdn_ssm_pools": ssm,
            "gdn_mamba_slots": None,
            "gdn_bnd_x": bnd,
            "gdn_bnd_valid": valid,
            "gdn_k_last": True,
        }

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
        **kw,
    ):
        b = input_batch.num_reqs
        if kw.get("dummy_run", False):
            return self.missing[:b]
        if hasattr(self, "reserve"):
            raise RuntimeError("DSpine2 requires V2 graph capture before decoding")
        z = self.prepare(
            input_batch, last_hidden_states, num_sampled, num_rejected, last_sampled
        )
        if b in self.graphs:
            graph, buffers, result = self.graphs[b]
            for name, val in z.items():
                if name in ("qsa_k_pools", "qsa_v_pools"):
                    for i, t in val.items():
                        if buffers[name][i].data_ptr() != t.data_ptr():
                            raise RuntimeError("QSA storage changed after capture")
                elif isinstance(val, dict):
                    for i, t in val.items():
                        buffers[name][i].copy_(t)
                elif torch.is_tensor(val):
                    buffers[name].copy_(val)
            graph.replay()
        else:
            result = self.model.forward_draft_step(**z)[0]
        return result.long()
