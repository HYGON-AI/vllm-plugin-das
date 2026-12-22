# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Reuse Qwen3-VL positional interpolation for repeated grids in one call."""

import functools
import inspect
from types import ModuleType

import torch

from .environment import vision_pos_embed_reuse_enabled

_MARKER = "_hcu_pos_embed_reuse_wrapper"


def install(module: ModuleType) -> None:
    cls = getattr(module, "Qwen3_VisionTransformer", None)
    if not isinstance(cls, type):
        return
    original = vars(cls).get("fast_pos_embed_interpolate")
    if not inspect.isfunction(original) or getattr(original, _MARKER, False):
        return
    try:
        params = inspect.signature(original).parameters
    except (TypeError, ValueError):
        # Optional reuse must not break the shared Qwen3-VL import hook.
        return
    if tuple(params) != ("self", "grid_thw") or any(
        p.kind != p.POSITIONAL_OR_KEYWORD or p.default is not p.empty
        for p in params.values()
    ):
        return

    @functools.wraps(original)
    def interpolate(self, grid_thw):
        if (
            torch.compiler.is_compiling()
            or not isinstance(grid_thw, (list, tuple))
            or len(grid_thw) < 4
            or self.training
            or torch.is_grad_enabled()
            or not vision_pos_embed_reuse_enabled()
        ):
            return original(self, grid_thw)

        # Only inspect host integers. Never materialize device scalars as keys.
        grids = []
        for grid in grid_thw:
            if (
                not isinstance(grid, (list, tuple))
                or len(grid) != 3
                or any(type(x) is not int or x <= 0 for x in grid)
            ):
                return original(self, grid_thw)
            grids.append(tuple(grid))

        unique = list(dict.fromkeys(grids))
        if len(unique) == len(grids):
            return original(self, grid_thw)

        # Reordering adds a copy of the unique rows. Only pay for it if
        # reuse eliminates at least half of the original interpolation work.
        sizes = [t * h * w for t, h, w in unique]
        if 2 * sum(sizes) > sum(t * h * w for t, h, w in grids):
            return original(self, grid_thw)

        # The capture query only covers the calling thread's current device.
        weight = self.pos_embed.weight
        if weight.is_cuda and (
            weight.device.index != torch.cuda.current_device()
            or torch.cuda.is_current_stream_capturing()
        ):
            return original(self, grid_thw)

        # Core emits t*h*w rows per grid. Keep all views local to this call.
        chunks = original(self, unique).split(sizes, dim=0)
        by_grid = dict(zip(unique, chunks, strict=True))
        return torch.cat([by_grid[grid] for grid in grids], dim=0)

    setattr(interpolate, _MARKER, True)
    cls.fast_pos_embed_interpolate = interpolate
