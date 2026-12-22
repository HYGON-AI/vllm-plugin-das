# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Reuse Qwen3-VL positional interpolation for repeated grids in one call."""

import functools
from types import ModuleType

import torch

from vllm_hcu.platforms import envs

from ._common import (
    already_applied,
    load_exact_module,
    require_callable,
    require_class,
    require_exact_signature,
)

TARGET_MODULE = "vllm.model_executor.models.qwen3_vl"
PATCH_ID = "worker.op_opt.qwen3_vl.pos_embed_reuse"
TARGETS = (f"{TARGET_MODULE}.Qwen3_VisionTransformer.fast_pos_embed_interpolate",)
_CLASS_MARKER = "_vllm_hcu_pos_embed_reuse_applied"
_WRAPPER_MARKER = "_vllm_hcu_pos_embed_reuse_wrapper"


def apply_to_module(module: ModuleType) -> bool:
    if not envs.VLLM_HCU_VISION_POS_EMBED_REUSE:
        return False
    module = load_exact_module(TARGET_MODULE, module)
    cls = require_class(module, "Qwen3_VisionTransformer", TARGETS[0])
    name = "fast_pos_embed_interpolate"
    if already_applied(cls, _CLASS_MARKER, ((cls, name, TARGETS[0], _WRAPPER_MARKER),)):
        return False
    original = require_callable(cls, name, TARGETS[0])
    require_exact_signature(original, TARGETS[0], positional=("self", "grid_thw"))

    @functools.wraps(original)
    def interpolate(self, grid_thw):
        if (
            torch.compiler.is_compiling()
            or not isinstance(grid_thw, (list, tuple))
            or len(grid_thw) < 4
            or self.training
            or torch.is_grad_enabled()
            or not envs.VLLM_HCU_VISION_POS_EMBED_REUSE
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

    setattr(interpolate, _WRAPPER_MARKER, True)
    setattr(cls, name, interpolate)
    setattr(cls, _CLASS_MARKER, True)
    return True
