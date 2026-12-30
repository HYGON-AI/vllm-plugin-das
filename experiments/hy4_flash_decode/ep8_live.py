# SPDX-License-Identifier: Apache-2.0
"""Opt-in standalone DP8 decode recording. Preserve all logical top-k routes."""

import os
from pathlib import Path

N_EXPERTS = 512
N_LAYERS = 41
SAMPLES = 512


def check_scope(cfg):
    p = cfg.parallel_config
    extra = cfg.additional_config
    spec = cfg.speculative_config
    if (
        extra.get("hy4_decode_ep8_trial") is not True
        or extra.get("hy4_flash_supernode16")
        or extra.get("hy4_flash_ll_capacity") != 128
        or cfg.kv_transfer_config is not None
        or p.data_parallel_size != 8
        or p.data_parallel_size_local != 8
        or p.decode_context_parallel_size != 1
        or p.nnodes != 1
        or not cfg.use_v2_model_runner
        or not cfg.model_config.hf_text_config.flash_deepep_native1536
        or cfg.model_config.enforce_eager
        or cfg.lora_config is not None
        or cfg.cache_config.enable_prefix_caching is not True
        or p.enable_dbo
        or getattr(p, "use_ubatching", False)
        or spec is None
        or spec.method != "dfly"
        or spec.num_speculative_tokens != 5
        or spec.rejection_sample_method != "synthetic"
        or os.getenv("HY4_EP8_LIVE") != "1"
        or os.getenv("DG_HY41_EP8") != "1"
    ):
        raise ValueError("Need local native EP8 TP1 DFly5 replay with row masks")


def refresh(mask, batch):
    actual = batch.num_tokens
    extent = batch.num_tokens_after_padding
    if not 0 <= actual <= extent <= mask.shape[0] or (actual > 0) != (
        batch.num_reqs > 0
    ):
        raise ValueError("Unexpected active prefix for padded MRV2 input")
    mask[:actual].fill_(True)
    mask[actual:].fill_(False)


def masked(ids, rows):
    if ids.ndim != 2 or ids.shape[1] != 16 or rows.shape != (ids.shape[0], 1):
        raise ValueError("Invalid route or mask shape")
    return ids.masked_fill(~rows, -1)


def logical_counts(owner, ids, rows):
    clean = masked(ids, rows)
    # No per-step host synchronization. Slot 0 is exclusively for padding.
    index = clean.to(owner.total.dtype).reshape(-1) + 1
    owner.add(index)


def physical(ids, table):
    import torch

    flat = ids.clamp_min(0).to(torch.long).reshape(-1)
    picked = table.index_select(0, flat).reshape_as(ids)
    return torch.where(ids < 0, ids, picked.to(ids.dtype))


class SampledLayer:
    def __init__(self, total, slots, cursor):
        self.total = total
        self.slots = slots
        self.cursor = cursor

    def add(self, index):
        import torch

        # Each replay overwrites one histogram. Only this diagnostic copy
        # performs atomics. Neither requests nor token or hidden data are saved.
        values = torch.ones_like(index, dtype=self.total.dtype)
        self.total.scatter_add_(0, index, values)
        hist = torch.zeros_like(self.slots[0])
        hist.scatter_add_(0, index, values.to(hist.dtype))
        self.slots.index_copy_(
            0, self.cursor.remainder(self.slots.shape[0]), hist[None, :]
        )
        self.cursor.add_(1)


class Samples:
    def __init__(self, totals, size=SAMPLES):
        import torch

        if totals.shape != (N_LAYERS, 513) or totals.dtype != torch.long or size <= 0:
            raise ValueError("Expected 41 logical expert counters with a padding slot")
        self.totals = totals
        dev = totals.device
        self.history = torch.zeros((N_LAYERS, size, 513), device=dev, dtype=torch.int32)
        self.cursor = torch.zeros((N_LAYERS, 1), device=dev, dtype=torch.long)
        self.base = None

    def layer(self, layer):
        if layer not in range(1, 42):
            raise ValueError("Invalid layer")
        idx = layer - 1
        return SampledLayer(self.totals[idx], self.history[idx], self.cursor[idx])

    def start(self):
        self.base = self.cursor.detach().cpu().clone()

    def finish(self):
        import torch

        now = self.cursor.detach().cpu().clone()
        if self.base is None:
            raise ValueError("Missing start for live routes")
        iters = (now - self.base).flatten().tolist()
        if len(set(iters)) != 1 or iters[0] <= 0:
            raise ValueError(f"Unequal or empty decoded step counts: {iters}")
        length = min(self.history.shape[1], iters[0])
        pos = (torch.arange(-length, 0) + now) % self.history.shape[1]
        values = self.history.detach().cpu()[torch.arange(N_LAYERS)[:, None], pos]
        if (values < 0).any().item() or values.max().item() > 16 * 128:
            raise ValueError("Invalid histogram")
        return values, iters[0]

    def store(self, folder, rank):
        import numpy as np

        values, iters = self.finish()
        dest = Path(folder) / "steps"
        dest.mkdir(exist_ok=True)
        tmp = dest / f"rank_{rank:02d}.{os.getpid()}.tmp"
        with tmp.open("xb") as fh:
            np.savez_compressed(
                fh, counts=values.numpy().astype(np.uint16), rank=rank, iterations=iters
            )
        tmp.replace(dest / f"rank_{rank:02d}.npz")
