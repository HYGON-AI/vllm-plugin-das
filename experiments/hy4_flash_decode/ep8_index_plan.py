# SPDX-License-Identifier: Apache-2.0
"""Only immutable, per-forward index data may be shared among the 12 DSA layers."""

import os
from weakref import ref

_seen = set()


def params(model, rows):
    cfg = model.rope_parameters
    if not (
        model.rope_dim == 64
        and cfg.get("rope_type", "default") == "default"
        and cfg.get("rope_theta") == 10000000
        and cfg.get("mrope_interleaved", True)
        and tuple(cfg.get("mrope_section") or ()) == (12, 10, 10)
        and model.num_heads == 16
        and model.ratio == 4
        and not model.use_mx_scales
        and model.max_model_len in (262144, 327680)
        and rows in range(6, 49, 6)
    ):
        return None
    return float(cfg["rope_theta"])


def plan(model, forward, km, tm, rows):
    import torch

    if not (
        getattr(model, "_ep8_index", False)
        and km.pcp is None
        and km.write_metadata is None
        and tm.write_metadata is None
        and torch.cuda.is_current_stream_capturing()
    ):
        return None
    from vllm.config import CUDAGraphMode

    if forward.cudagraph_runtime_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
        return None
    theta = params(model, rows)
    if theta is None:
        return None
    device = km.query_start_loc.device
    stream = torch.cuda.current_stream(device).cuda_stream
    store = forward.additional_kwargs.setdefault("_hy4_ep8_index_local", {})
    key = (device, stream, rows, theta)
    buf = store.get(key)
    if buf is None or buf[0]() is not forward:
        buf = ref(forward), IndexPlan(device, rows, theta)
        store[key] = buf
    return buf[1]


def stamp(rows, kind):
    hit = os.getpid(), rows, kind
    if hit not in _seen:
        print("EP8_INDEX_CAPTURE", *hit, flush=True)
        _seen.add(hit)


def signature(x):
    return (x.data_ptr(), x.shape, x.stride(), x.dtype, x.device)


class IndexPlan:
    def __init__(self, device, rows, theta):
        import torch

        self.inverse = theta ** (
            -torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64
        )
        self.rows = rows
        self.device = device
        self.rotary = {}
        self.ranges = {}

    def metadata(self, km, make):
        starts, lens = km.query_start_loc, km.seq_lens
        if not starts.is_contiguous() or not lens.is_contiguous():
            return make(starts, lens, self.rows, 4)
        key = (signature(starts), signature(lens))
        if key not in self.ranges:
            self.ranges[key] = (starts, lens, make(starts, lens, self.rows, 4))
        return self.ranges[key][2]

    def supported(self, x, p):
        import torch

        return (
            x.is_cuda
            and x.device == p.device == self.device
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and p.dtype in (torch.int64, torch.int32)
            and p.shape in ((x.shape[0],), (3, x.shape[0]))
        )

    def score_query(self, x, p):
        if not (x.shape == (self.rows, 16, 128) and self.supported(x, p)):
            return None
        from .ep8_index_op import query, trig

        key = signature(p)
        if key not in self.rotary:
            self.rotary[key] = (p, trig(p, self.inverse))
        result = query(x, self.rotary[key][1])
        stamp(self.rows, "query")
        return result

    def write(self, x, p, cache, table, owners, groups, live):
        import torch

        n = x.shape[0]
        if not (
            0 < n <= 64
            and x.shape == (n, 128)
            and self.supported(x, p)
            and cache.ndim == 3
            and cache.shape[1:] == (64, 132)
            and cache.shape[0] > 0
            and cache.dtype == torch.uint8
            and cache.stride(0) >= 8448
            and cache.stride(0) % 4 == 0
            and cache.storage_offset() % 4 == 0
            and cache.stride()[1:] == (132, 1)
            and table.ndim == 2
            and min(table.shape) > 0
            and table.stride(1) == 1
            and table.stride(0) >= table.shape[1]
            and table.dtype == torch.int32
            and owners.dtype == torch.int32
            and groups.dtype == torch.int64
            and live.dtype == torch.bool
            and all(t.device == x.device for t in (table, cache))
            and all(
                t.is_contiguous() and t.shape == (n,) and t.device == x.device
                for t in (owners, groups, live)
            )
        ):
            return False
        # Per-layer coordinates and payloads must never be reused even when the shapes match.
        from .ep8_index_op import keys, trig

        keys(x, trig(p, self.inverse), cache, table, owners, groups, live)
        stamp(self.rows, "keys")
        return True
