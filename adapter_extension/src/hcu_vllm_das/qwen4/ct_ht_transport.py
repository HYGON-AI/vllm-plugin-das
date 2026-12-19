"""Instance-local, opt-in BF16 transport tuning for two-rank eager HT only.

Dispatch and combine MUST use the same channel count. Never derive it from
local tokens: ranks can be imbalanced or running a dummy forward. No changes
are made to deep_ep.Buffer class defaults or vLLM classes.
"""
from __future__ import annotations

from deep_ep import Config
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ht import (
    DeepEPHTPrepareAndFinalize,
)


# NUM_SMS, dispatch send chunk, combine send chunk. Keep the installed
# two-rank receive window, RDMA fields, BF16 activation and routing types.
_RECIPES = {12: (12, 24, 10), 24: (24, 24, 10), 36: (36, 24, 10),
            48: (48, 24, 10), 64: (64, 24, 10)}
_SWEEP = tuple(_RECIPES)
_context = None


class _Context:
    def __init__(self, buffer):
        if (buffer.group_size != 2 or buffer.rank not in (0, 1)
                or buffer.low_latency_mode or buffer.num_rdma_bytes != 0
                or buffer.runtime.get_num_rdma_ranks() != 1):
            raise ValueError("intranode HT DP2 only")
        self.buffer = buffer
        self.table = {}
        self.sizes = {}
        for key, (sms, send, back) in _RECIPES.items():
            pair = (Config(sms, send, 256, 6, 128),
                    Config(sms, back, 256, 6, 128))
            need = max(x.get_nvl_buffer_size_hint(2048 * 2, 2) for x in pair)
            if need <= 0 or need > buffer.num_nvl_bytes:
                raise RuntimeError(("HT IPC workspace too small", key, need,
                                    buffer.num_nvl_bytes))
            self.sizes[key] = need
            self.table[key] = pair
        self.grid = 64
        self.checked = False
        self.issued = self.combined = 0

    def select(self, tag):
        if self.issued != self.combined:
            raise RuntimeError("Do not reconfigure an outstanding HT handle")
        if tag == "check":
            self.loopback()
            self.checked = True
        elif tag != "status":
            if not self.checked:
                raise ValueError("transport loopback has not passed")
            grid = 0 if tag == "sweep" else int(tag)
            if grid not in self.table and tag != "sweep":
                raise ValueError(tag)
            self.grid = grid
            self.issued = self.combined = 0
        return dict(transport_grid=self.grid, checked=self.checked,
                    issued=self.issued, combined=self.combined,
                    workspace=self.buffer.num_nvl_bytes, hints=self.sizes,
                    buffer_rank=self.buffer.rank, source=__file__)

    def dispatch_key(self):
        if self.combined != self.issued:
            raise RuntimeError("HT without DBO must have a single live handle")
        i = self.issued
        self.issued += 1
        # During the diagnostic trace only, interleave trials within each
        # 40-layer forward, shifting one place per forward to avoid layer bias.
        return self.grid or _SWEEP[(i + i // 40) % len(_SWEEP)]

    def loopback(self):
        import torch
        buf = self.buffer
        device = torch.device("cuda", torch.cuda.current_device())
        bad = []
        with torch.inference_mode():
            for lengths in ((32, 32), (5344, 8192), (8192, 8192)):
                n = lengths[buf.rank]
                row = torch.arange(n, device=device, dtype=torch.int64)[:, None]
                col = torch.arange(2048, device=device, dtype=torch.int32)[None, :]
                x = ((row.int() * 17 + col + buf.rank * 71) % 251).bfloat16()
                # Four distinct experts per peer per token, both directions.
                slot = torch.arange(8, device=device, dtype=torch.int64)[None, :]
                ids = ((row * 13 + slot) % 128 + (slot // 4) * 128).contiguous()
                w = torch.full((n, 8), 0.125, device=device, dtype=torch.float32)
                for key, (disp, comb) in self.table.items():
                    a, b, c, mask, _ = buf.get_dispatch_layout(topk_idx=ids, num_experts=256)
                    y, rid, rw, counts, handle, _ = buf.dispatch(
                        x=x, num_tokens_per_rank=a, num_tokens_per_rdma_rank=b,
                        num_tokens_per_expert=c, is_token_in_rank=mask,
                        topk_idx=ids, topk_weights=w, config=disp)
                    out, _, _ = buf.combine(x=y, handle=handle, config=comb)
                    ok = (tuple(y.shape) == (sum(lengths), 2048)
                          and tuple(rid.shape) == (sum(lengths), 8)
                          and sum(counts) == 4 * sum(lengths)
                          and torch.equal(out, x + x)
                          and bool(((rid >= 0).sum(1) == 4).all())
                          and bool((rw[rid >= 0] == 0.125).all()))
                    if not ok:
                        bad.append((key, lengths))
                del x, y, out, rid, rw, ids, handle, counts, mask, w
        if bad:
            raise RuntimeError(("HT IPC loopback mismatch", bad))


class QwenHTTransport(DeepEPHTPrepareAndFinalize):
    def __init__(self, original):
        global _context
        if (original.num_dispatchers() != 2 or original.dp_size != 2
                or original.rank_expert_offset != original.buffer.rank * 128):
            raise ValueError("wrong HT transport")
        super().__init__(original.buffer, original.num_dispatchers(),
                         original.dp_size, original.rank_expert_offset)
        if _context is None:
            _context = _Context(self.buffer)
        if _context.buffer is not self.buffer:
            raise RuntimeError("one HT communicator per rank required")
        self._state = _context
        self._pair = None

    def _get_dispatch_config(self):
        if self._pair is not None:
            raise RuntimeError("overlapping dispatch")
        self._pair = self._state.table[self._state.dispatch_key()]
        return self._pair[0]

    def _get_combine_config(self):
        pair, self._pair = self._pair, None
        if pair is None:
            raise RuntimeError("combine without dispatch")
        self._state.combined += 1
        return pair[1]


def configure(tag):
    if _context is None:
        raise RuntimeError("no scoped HT transport")
    return _context.select(tag)
