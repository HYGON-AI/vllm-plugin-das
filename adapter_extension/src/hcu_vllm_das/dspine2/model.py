# SPDX-License-Identifier: Apache-2.0
# Based on Tencent/DSpine, Copyright (C) 2026 Tencent.
"""PyTorch BF16 implementation of the Qwen4 DSpine2 b8 draft network.

The model owns no persistent KV cache. Each call conditions seven proposals
on a verified target prefix. Shapes and layer maps are checkpoint-specific.
"""

import torch
from torch import nn
from torch.nn import functional as F
from vllm.logger import init_logger

from ..environment import qwen4_optional_ops_enabled
from .fused import indexed_scores, load_vocab_ops, weighted_embedding

logger = init_logger(__name__)

QSA_LAYERS = (23, 27, 31, 35, 39)
GDN_LAYERS = (34, 38)
TAPS = (20, 24, 28, 32, 36)


def rms(x, weight):
    y = x.float()
    return (
        y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * weight.float()
    ).to(x.dtype)


def causal_attention(q, k, v, heads):
    """ALiBi attention. The query can be just the last row (tail walk)."""

    def split(x):
        return x.unflatten(-1, (heads, -1)).transpose(1, 2).float()

    q, k, v = map(split, (q, k, v))
    pos = torch.arange(k.size(2), device=k.device)
    dist = pos[-q.size(2) :, None] - pos
    slopes = -0.25 * 2 ** (torch.arange(heads, device=k.device) / (heads - 1))
    logits = (q @ k.transpose(-1, -2)) * q.size(-1) ** -0.5
    logits = logits + slopes[:, None, None] * dist
    probs = logits.masked_fill(dist < 0, -torch.inf).softmax(-1)
    return (probs @ v).transpose(1, 2).flatten(2).bfloat16()


def conv2(x, kernel):
    now, previous = kernel.unbind(-2)
    y = x.float() * now
    y[:, 1:] += x[:, :-1].float() * previous[:, 1:]
    return y.bfloat16()


def rotate(x, angle):
    a, b, rest = x.float().split((32, 32, 192), dim=-1)
    c, s = angle.cos(), angle.sin()
    return torch.cat((a * c - b * s, a * s + b * c, rest), -1).bfloat16()


def gdn_read(state, q, update=None):
    """Read [batch, heads, V, K] without mutating the target SSM pool.

    The sequential delta rule is equivalent to the seven-row WY transform.
    """
    state = state.float()
    outputs = []
    for t in range(q.size(1)):
        if update is not None:
            k, v, decay, beta = (x[:, t] for x in update)
            state = state * decay[..., None, None]
            delta = (v - (state @ k[..., None]).squeeze(-1)) * beta[..., None]
            state = state + delta[..., None] * k[..., None, :]
        outputs.append((state @ q[:, t, ..., None]).squeeze(-1))
    return torch.stack(outputs, 1) * q.size(-1) ** -0.5


def _weighted_embedding(embedding, ids, dynamic):
    # gfx936's FP32 reduction workspace peaks above 6 GiB for eight
    # requests. Split only the batch axis, keeping the 512-way sum intact.
    def reduce_rows(indices, weights):
        return (weights.float()[..., None] * embedding[indices].float()).sum(-2)

    if ids.size(0) <= 2:
        return reduce_rows(ids, dynamic)
    return torch.cat(
        [reduce_rows(i, w) for i, w in zip(ids.split(2), dynamic.split(2), strict=True)]
    )


class Qwen4DSpine2DraftModel(nn.Module):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        self._tails = {}
        self._full = {}
        self._lookup = None
        self.vocab_ops = None
        self._packed = None

    @property
    def chunk_limit(self):
        return 16 if self._packed is not None and self._packed._ws.max_bs >= 16 else 8

    def bind(self, weights, embedding, head, *, max_batch=8):
        if any(
            x.shape[0] < 248320 or x.shape[1:] != (2048,) or x.dtype != torch.bfloat16
            for x in (embedding, head)
        ):
            raise ValueError(
                "DSpine2 requires unsharded BF16 Qwen4 embedding and LM head"
            )
        self.embedding = embedding[:248320].detach()
        self.head = head[:248320].detach()
        if qwen4_optional_ops_enabled():
            self.vocab_ops = load_vocab_ops(self.head, self.embedding)
        from .speculator import _tail_graph_enabled

        if (
            self.vocab_ops is None
            and _tail_graph_enabled(embedding.device)
            and embedding.stride(1) == head.stride(1) == 1
            and getattr(
                torch.cuda.get_device_properties(embedding.device), "gcnArchName", ""
            ).split(":")[0]
            == "gfx936"
        ):
            from . import lookup

            self._lookup = lookup
        if self._lookup is not None:
            from .packed import pack

            self._packed = pack(
                self.config, weights, self.embedding, self.head, max_batch=max_batch
            )
            if self._packed is not None:
                logger.info("DSpine2 packed draft BF16 active")
                return
        self.w = weights
        for i in range(4):
            for projection, scales in (
                ("read_up", "read_res_scales"),
                ("steer_out_projs", "steer_scales"),
            ):
                name = f"bridge.{projection}.{i}.weight"
                weights[name] = (
                    weights[name].float() * weights["bridge." + scales][i]
                ).bfloat16()
        ids = weights["bridge.core_ids"].long()
        self.core_head = self.head[ids]
        self.core_emb = self.embedding[ids]
        self.freq = 1e7 ** (-torch.arange(32, device=head.device).float() / 32)
        # Fold learned gates once, before rounding the projection to BF16.
        for name, gate in [("mtp_slot0.eh_proj", "mtp_slot0.gate")] + [
            (f"layers.{i}.ctx_inject_proj", f"layers.{i}.ctx_inject_gate")
            for i in range(5)
        ]:
            weights[name + ".weight"] = (
                weights[name + ".weight"].float() * weights[gate][:, None].float()
            ).bfloat16()

    def embed_input_ids(self, input_ids):
        return self.embedding[input_ids.long()]

    def compute_logits(self, hidden_states):
        return F.linear(hidden_states, self.head)

    def linear(self, x, key):
        return F.linear(x, self.w[key + ".weight"])

    def norm(self, x, key):
        return rms(x, self.w[key + ".weight"])

    def mlp(self, x, key):
        gate = F.silu(self.linear(x, key + ".gate_proj").float())
        y = gate * self.linear(x, key + ".up_proj").float()
        return self.linear(y.bfloat16(), key + ".down_proj")

    def entry(self, anchor, last, aux):
        norms = torch.stack([self.w[f"aux_fusion.norms.{i}.weight"] for i in range(5)])
        latent = self.linear(rms(aux, norms).flatten(1), "aux_fusion.down")
        fused = last + self.linear(F.silu(latent), "aux_fusion.up")

        def pair(key):
            return torch.cat(
                (self.norm(anchor, key + ".enorm"), self.norm(fused, key + ".hnorm")),
                -1,
            )

        first = anchor + self.linear(pair("mtp_slot0"), "mtp_slot0.eh_proj")
        slots = F.silu(self.linear(pair("slot_init"), "slot_init.down"))
        tail = torch.einsum(
            "bsi,sih->bsh", slots.view(-1, 6, 512), self.w["slot_init.up"]
        )
        scale = anchor.float().square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()
        tail = (tail.float() + self.w["slot_init.slot_embed"]) * scale[:, None]
        taps = torch.cat((aux, last[:, None]), 1)
        mix = self.w["layer_fusion_weights"].softmax(-1).bfloat16()
        ctx = self.linear(taps.flatten(1), "context_proj")[:, None] + mix @ taps
        return torch.cat((first[:, None], tail.bfloat16()), 1), self.norm(
            ctx, "context_norm"
        )

    def qsa(self, xq, xkv, key, angle, memory):
        q, gate = self.linear(xq, key + ".q_proj").unflatten(-1, (16, 512)).chunk(2, -1)
        k = self.linear(xkv, key + ".k_proj").unflatten(-1, (2, 256))
        v = self.linear(xkv, key + ".v_proj").unflatten(-1, (2, 256))
        q = rotate(rms(q, 1 + self.w[key + ".q_norm.weight"].float()), angle)
        q = q * (1 + self.w[key + ".q_scale"].float()).bfloat16()
        k = rotate(rms(k, 1 + self.w[key + ".k_norm.weight"].float()), angle)
        # Group the queries instead of expanding the target KV by 8x.
        prefix, valid = memory
        keys, values = prefix.chunk(2, -1)
        keys = torch.cat((keys, k), 1).transpose(1, 2)
        values = torch.cat((values, v), 1).transpose(1, 2)
        grouped = q.view(-1, 7, 2, 8, 256).transpose(1, 2).flatten(2, 3)
        logits = (grouped.float() @ keys.float().transpose(-1, -2)) / 16
        logits = logits.unflatten(2, (7, 8)).transpose(1, 2).flatten(2, 3)
        causal = torch.ones(7, 7, dtype=torch.bool, device=q.device).tril()
        mask = torch.cat(
            (valid[:, None].expand(-1, 7, -1), causal.expand(len(q), -1, -1)), -1
        )
        logits.masked_fill_(~mask[:, :, None], -torch.inf)
        lse = logits.logsumexp(-1)
        sink = self.w[key + ".sink_logits"]
        stats = torch.cat(((sink - lse).sigmoid(), (0.1 * lse).tanh()), -1)
        probs = (logits - torch.logaddexp(lse, sink)[..., None]).exp()
        probs = probs.unflatten(2, (2, 8)).transpose(1, 2).flatten(2, 3)
        out = (probs @ values.float()).unflatten(2, (7, 8)).transpose(1, 2)
        out = (out.flatten(2, 3) * gate.float().sigmoid()).bfloat16()
        y = self.linear(out.flatten(2), key + ".o_proj")
        return y + self.linear(
            F.silu(self.linear(y, key + ".o_adapt_down")), key + ".o_adapt_up"
        ), stats

    def gdn(self, x, xq, stats, layer, memory, readonly):
        state, boundary = memory
        key = layer + ".gdn_reader"

        def conv(y, proj, kernel):
            rows = self.linear(torch.cat((boundary, y), 1), key + proj)
            windows = rows.unfold(1, 4, 1)
            return F.silu((windows.float() * self.w[key + kernel]).sum(-1))

        def unit(y):
            y = y.unflatten(-1, (16, 128))
            y = y * torch.rsqrt(y.square().sum(-1, keepdim=True) + 1e-6)
            return y.repeat_interleave(2, dim=2)

        q = unit(conv(xq, ".q_proj", ".conv_q_weight"))
        update = None
        if not readonly:
            kv = conv(x, ".kv_proj", ".conv_kv_weight")
            k, v = kv.split((2048, 4096), -1)
            a = self.linear(x, key + ".in_proj_a").float() + self.w[key + ".dt_bias"]
            decay = (-self.w[key + ".A_log"].exp() * F.softplus(a)).exp()
            beta = self.linear(x, key + ".in_proj_b").float().sigmoid()
            update = unit(k), v.unflatten(-1, (32, 128)), decay, beta
        read = gdn_read(state, q, update)
        z = self.linear(x, key + ".in_proj_z").float().sigmoid()
        y = self.norm(read, key + ".norm").flatten(2) * z
        out = self.linear(y.bfloat16(), key + ".out_proj")
        gate = layer + ".clsm_gate"
        latent = F.linear(
            stats, self.w[gate + ".s_down.weight"], self.w[gate + ".s_down.bias"]
        )
        latent = F.silu(latent + self.linear(x, gate + ".h_down").float())
        dyn = self.linear(latent.bfloat16(), gate + ".gate_up")
        return (
            out * (self.w[gate + ".base_scale"] + 0.5 * dyn.float().tanh())
        ).bfloat16()

    def bridge(self, h, anchor, i, previous):
        """Shift the first six predicted embeddings right, then mix causally."""

        def proj(x, name):
            return self.linear(x, f"bridge.{name}.{i}")

        w = self.w
        source = self.norm(h[:, :-1], f"bridge.read_norms.{i}")
        latent = F.silu(proj(source, "read_gate").float()) * proj(source, "read_down")
        query = source + proj(latent.bfloat16(), "read_up")
        core = F.linear(query, self.core_head)
        clusters = proj(query, "cluster_routers").topk(2).indices
        ids = w["bridge.cluster_token_ids"][clusters].flatten(-2).long()
        novel = w["bridge.cluster_is_novel"][clusters].flatten(-2).bool()
        ids = ids.clamp(0, len(self.head) - 1)
        scores = (
            self._lookup.score(self.head, ids, query)
            if self._lookup is not None
            else indexed_scores(self.vocab_ops, self.head, query, ids)
        )
        scores.masked_fill_(~novel, -torch.inf)
        beta = 0.5 + 11.5 * w["bridge.raw_inv_temp"][i].sigmoid()
        probs = (torch.cat((core.float(), scores), -1) * beta).softmax(-1).bfloat16()
        p, dynamic = probs.split((8192, 512), -1)
        predicted = p @ self.core_emb
        if self._lookup is not None:
            extra = self._lookup.reduce_embedding(self.embedding, ids, dynamic)
        elif self.vocab_ops is not None:
            extra = weighted_embedding(self.vocab_ops, self.embedding, dynamic, ids)
        else:
            extra = _weighted_embedding(self.embedding, ids, dynamic)
        embedded = torch.cat((anchor[:, None], (predicted + extra).bfloat16()), 1)
        e = self.norm(embedded, f"bridge.emb_norms.{i}")
        x = self.norm(h, f"bridge.state_norms.{i}")
        attended = causal_attention(
            self.linear(x, "bridge.pfx_q"),
            self.linear(e, "bridge.pfx_k"),
            self.linear(e, "bridge.pfx_v"),
            8,
        )
        gate = (
            self.linear(x, "bridge.gate_q").float()
            + self.linear(e, "bridge.gate_e").float()
            + w["bridge.gate_biases"][i]
        )
        spine = gate.sigmoid() * (attended.float() + self.linear(e, "bridge.adj_v"))
        if previous is not None:
            spine = spine + w["bridge.rec_gate_biases"][i - 1].sigmoid() * previous
        mod = spine * (1 + proj(x, "ctx_mods").float().tanh())
        delta = proj(mod.bfloat16(), "write_projs")
        scale = h.float().square().mean(-1, keepdim=True).clamp_min(1e-30).sqrt()
        h = (h + scale * w["bridge.write_scales"][i] * delta).bfloat16()
        steer = proj(
            torch.cat((proj(e, "steer_e_projs"), spine.bfloat16()), -1),
            "steer_out_projs",
        )
        return h, steer, spine, embedded

    def correct(self, h, token, spine, expected):
        # Match the reference two-stage shortlist: eight winners per 1024 tokens.
        logits = self.compute_logits(h)
        tiles = F.pad(logits, (0, -logits.size(-1) % 1024), value=-torch.inf)
        # Distribute contiguous groups of four vocabulary IDs across tiles.
        tiles = tiles.unflatten(-1, (256, -1, 4)).transpose(-3, -2).flatten(-2)
        values, ids = tiles.topk(8)
        tile = torch.arange(ids.size(-2), device=h.device)
        ids = (ids // 4 * len(tile) + tile[:, None]) * 4 + ids % 4
        candidates = ids.flatten(-2).gather(-1, values.flatten(-2).topk(1024).indices)
        # Never index a padded vocabulary row, even with non-finite logits.
        candidates.clamp_max_(len(self.head) - 1)
        keys, vals, result = [], [], []
        for i in range(7):
            emb = self.embed_input_ids(token)
            innovation = torch.cat(
                (
                    self.norm(emb - expected[:, i], "bridge.innov_norm"),
                    self.norm(spine[:, i].bfloat16(), "bridge.spine_norm"),
                ),
                -1,
            )
            latent = F.silu(self.linear(innovation, "bridge.innov_down"))
            base = h[:, i] + self.linear(latent, "bridge.innov_up")
            inp = torch.cat(
                (
                    self.norm(base, "tail_corrector.h_norm"),
                    self.norm(emb, "tail_corrector.embed_norm"),
                    self.norm(self.head[token], "tail_corrector.lm_norm"),
                ),
                -1,
            )
            base = base + self.mlp(inp, "tail_corrector")
            x = self.norm(base, "tail_corrector.pfx_norm")
            keys.append(self.linear(x, "tail_corrector.pfx_k"))
            vals.append(self.linear(x, "tail_corrector.pfx_v"))
            y = causal_attention(
                self.linear(x, "tail_corrector.pfx_q")[:, None],
                torch.stack(keys, 1),
                torch.stack(vals, 1),
                16,
            )
            hidden = base + self.linear(y[:, 0], "tail_corrector.pfx_o")
            # Padded logits must never address a row beyond the vocabulary
            # even when non-finite logits tie with the padding.
            shortlist = candidates[:, i]
            scores = (
                self._lookup.score(self.head, shortlist, hidden)
                if self._lookup is not None
                else indexed_scores(self.vocab_ops, self.head, hidden, shortlist)
            )
            token = shortlist.gather(1, scores.argmax(-1, keepdim=True)).squeeze(1)
            result.append(token)
        return torch.stack(result, 1)

    def _run_tail(self, *args, capture=False):
        # Capture only during memory profiling, never on a serving request.
        # The target's dynamic QSA pages and recurrent state stay outside.
        n = args[0].size(0)
        if capture and n not in self._tails:
            buffers = tuple(x.contiguous().clone() for x in args)
            stream = torch.cuda.Stream(device=args[0].device)
            current = torch.cuda.current_stream(args[0].device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self.correct(*buffers)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self.correct(*buffers)
            current.wait_stream(stream)
            self._tails[n] = graph, buffers, output
            logger.info("Captured DSpine2 tail for %d requests", n)
        if n not in self._tails:
            return self.correct(*args)
        graph, buffers, output = self._tails[n]
        for dst, src in zip(buffers, args, strict=True):
            dst.copy_(src)
        graph.replay()
        # Consecutive chunks share the same static output storage.
        return output.clone()

    def forward(
        self,
        input_ids,
        positions,
        *,
        last,
        aux,
        qsa_memory,
        gdn_memory,
        capture_tail=False,
    ):
        n = len(input_ids)
        if self._lookup is None:
            return self._compute(
                input_ids,
                positions,
                last=last,
                aux=aux,
                qsa_memory=qsa_memory,
                gdn_memory=gdn_memory,
                capture_tail=capture_tail,
            )
        if capture_tail:
            # Independent graphs share scratch. Inputs live outside the pool,
            # and every output is cloned on the same stream before the next replay.
            pool = torch.cuda.graph_pool_handle()
            stream = torch.cuda.Stream(device=input_ids.device)
            sizes = list(range(min(n, 8), 0, -1))
            if n >= 16 and self.chunk_limit == 16:
                sizes.insert(0, 16)
            for size in sizes:
                if size > n or size in self._full:
                    continue
                buf = [
                    x[:size].contiguous().clone()
                    for x in (input_ids, positions, last, aux)
                ]
                kv = {
                    i: tuple(x[:size].clone() for x in qsa_memory(i))
                    for i in QSA_LAYERS
                }
                state = {
                    i: tuple(x[:size].clone() for x in gdn_memory[i])
                    for i in GDN_LAYERS
                }
                current = torch.cuda.current_stream(input_ids.device)
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    self._compute(
                        *buf[:2],
                        last=buf[2],
                        aux=buf[3],
                        qsa_memory=kv.get,
                        gdn_memory=state,
                    )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream, pool=pool):
                    output = self._compute(
                        *buf[:2],
                        last=buf[2],
                        aux=buf[3],
                        qsa_memory=kv.get,
                        gdn_memory=state,
                    )
                current.wait_stream(stream)
                self._full[size] = graph, buf, kv, state, output
                logger.info("DSpine2 captured full draft graph for %d requests", size)
        if n not in self._full:
            return self._compute(
                input_ids,
                positions,
                last=last,
                aux=aux,
                qsa_memory=qsa_memory,
                gdn_memory=gdn_memory,
            )
        graph, buf, kv, state, output = self._full[n]
        for dst, src in zip(buf, (input_ids, positions, last, aux)):
            dst.copy_(src)
        for i, pair in kv.items():
            for dst, src in zip(pair, qsa_memory(i)):
                if src.size(1) < dst.size(1):
                    dst[:, src.size(1) :].zero_()
                dst[:, : src.size(1)].copy_(src)
        for i, pair in state.items():
            for dst, src in zip(pair, gdn_memory[i]):
                dst.copy_(src)
        graph.replay()
        return output.clone()

    def _compute(
        self,
        input_ids,
        positions,
        *,
        last,
        aux,
        qsa_memory,
        gdn_memory,
        capture_tail=False,
    ):
        if self._packed is not None:
            from .packed import propose

            return propose(
                self._packed,
                QSA_LAYERS,
                input_ids,
                positions,
                last,
                aux,
                qsa_memory,
                gdn_memory,
            )
        anchor = self.embed_input_ids(input_ids)
        h, context = self.entry(anchor, last, aux)
        angle = positions[:, None] + torch.arange(7, device=h.device)
        angle = angle[:, :, None, None].float() * self.freq
        spine = steer = None
        for i, qsa_layer in enumerate(QSA_LAYERS):
            layer = f"layers.{i}"
            h = h + self.linear(context[:, i], layer + ".ctx_inject_proj")[:, None]
            for op, norm in (
                ("attn", "input_layernorm"),
                ("mlp", "post_attention_layernorm"),
            ):
                name = f"{layer}.{op}_conv"
                x = self.norm(h, layer + "." + norm)
                coeff = self.linear(x, name + ".kernel_projection").unflatten(
                    -1, (2, 2, 128)
                )
                kernel = self.w[
                    name + ".base_kernel"
                ].float() + coeff.float().repeat_interleave(16, -1)
                x = conv2(x, kernel[:, :, 0])
                if op == "attn":
                    xq = x if steer is None else x + steer
                    xkv = x if steer is None else x + 0.5 * steer
                    y, stats = self.qsa(
                        xq, xkv, layer + ".qsa_reader", angle, qsa_memory(qsa_layer)
                    )
                    if i >= 2:
                        y = y + self.gdn(
                            x,
                            xq,
                            stats,
                            layer,
                            gdn_memory[38 if i == 4 else 34],
                            i == 2,
                        )
                else:
                    y = self.mlp(x, layer + ".mlp")
                h = h + conv2(y, kernel[:, :, 1])
            if i < 4:
                h, steer, spine, expected = self.bridge(h, anchor, i, spine)
        args = self.norm(h, "norm"), input_ids.long(), spine, expected
        if capture_tail:
            for size in (1, 2, 4):
                if size < len(input_ids):
                    self._run_tail(*(x[:size] for x in args), capture=True)
        return self._run_tail(*args, capture=capture_tail)
