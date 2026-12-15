# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Optional framework compilation and per-invocation vision grid reuse."""
from __future__ import annotations

import functools
from types import ModuleType

import torch

from vllm_hcu.platforms import envs as henvs

from ._common import (
    already_applied,
    load_exact_module,
    require_callable,
    require_class,
    require_exact_signature,
)

TARGET_MODULE = "vllm.model_executor.models.qwen3_vl"
PATCH_ID = "worker.op_opt.qwen3_vl.vision_framework"
TARGETS = (
    f"{TARGET_MODULE}.Qwen3_VisionTransformer.fast_pos_embed_interpolate",
    f"{TARGET_MODULE}.Qwen3_VisionBlock.forward",
)
_CLASS_MARKER = "_vllm_hcu_vision_grid_reuse_applied"
_WRAPPER_MARKER = "_vllm_hcu_vision_grid_reuse_wrapper"


def _patch_positions(module: ModuleType) -> bool:
    cls = require_class(module, "Qwen3_VisionTransformer", TARGET_MODULE)
    name = "fast_pos_embed_interpolate"
    if already_applied(cls, _CLASS_MARKER, ((cls, name, TARGETS[0], _WRAPPER_MARKER),)):
        return False
    original = require_callable(cls, name, TARGETS[0])
    require_exact_signature(original, TARGETS[0], positional=("self", "grid_thw"))

    @functools.wraps(original)
    def interpolate(self, grid_thw):
        # Training needs the original autograd graph. All reuse is invocation-local:
        # changing weights, devices or dtypes never leaves a stale tensor cache.
        if self.training or torch.is_grad_enabled() or len(grid_thw) < 2:
            return original(self, grid_thw)
        unique = []
        indices = []
        lookup = {}
        for grid in grid_thw:
            if len(grid) != 3 or any(type(d) is not int or d <= 0 for d in grid):
                return original(self, grid_thw)
            key = tuple(grid)
            if key not in lookup:
                lookup[key] = len(unique)
                unique.append(grid)
            indices.append(lookup[key])
        if len(unique) == len(grid_thw):
            return original(self, grid_thw)
        computed = original(self, unique)
        sizes = [t * h * w for t, h, w in unique]
        chunks = computed.split(sizes, dim=0)
        return torch.cat([chunks[i] for i in indices], dim=0)

    setattr(interpolate, _WRAPPER_MARKER, True)
    setattr(cls, name, interpolate)
    setattr(cls, _CLASS_MARKER, True)
    return True


def _patch_block(module: ModuleType) -> bool:
    cls = require_class(module, "Qwen3_VisionBlock", TARGET_MODULE)
    marker = "_vllm_hcu_vision_compile_applied"
    wrapper_marker = "_vllm_hcu_vision_compile_wrapper"
    if already_applied(cls, marker, ((cls, "forward", TARGETS[1], wrapper_marker),)):
        return False
    original = require_callable(cls, "forward", TARGETS[1])
    require_exact_signature(original, TARGETS[1], positional=(
        "self", "x", "cu_seqlens", "rotary_pos_emb_cos", "rotary_pos_emb_sin",
        "max_seqlen", "sequence_lengths",
    ))
    # Compile the existing forward, including its Linear/custom-op boundaries.
    # No weights are repacked and no quantization or operator backend is replaced.
    options = {"triton.cudagraphs": False, "emulate_precision_casts": True}
    # At width 1152 Inductor normally skips persistent reductions. Let it
    # benchmark both variants locally, without retuning the language model.
    if henvs.VLLM_HCU_VISION_AUTOTUNE_NORM:
        options["triton.multi_kernel"] = 1
        # On the DTK torch 2.11 build, a deserialized FX graph can call
        # MultiKernelCall before Triton has restored JITFunction._hash_lock.
        # Keep kernel caching, but rebuild this opt-in block graph on startup.
        options["fx_graph_cache"] = False
        options["fx_graph_remote_cache"] = False
    compiled = torch.compile(original, backend="inductor", fullgraph=True,
                             dynamic=True, options=options)

    @functools.wraps(original)
    def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                max_seqlen, sequence_lengths):
        eligible = (
            not self.training and not torch.is_grad_enabled()
            and x.device.type == "cuda" and x.dtype == torch.bfloat16
            # A framework compile already owned by vLLM must not be nested.
            and getattr(self, "do_not_compile", True)
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
        )
        fn = compiled if eligible else original
        return fn(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                  max_seqlen, sequence_lengths)

    setattr(forward, wrapper_marker, True)
    setattr(cls, "forward", forward)
    setattr(cls, marker, True)
    return True


def apply_to_module(module: ModuleType) -> bool:
    positions = henvs.VLLM_HCU_VISION_POS_EMBED_REUSE
    compile_block = henvs.VLLM_HCU_VISION_COMPILE_BLOCK
    if not positions and not compile_block:
        return False
    module = load_exact_module(TARGET_MODULE, module)
    changed = _patch_positions(module) if positions else False
    if compile_block:
        changed = _patch_block(module) or changed
    return changed


def apply(module: ModuleType | None = None) -> bool:
    if not (henvs.VLLM_HCU_VISION_POS_EMBED_REUSE or henvs.VLLM_HCU_VISION_COMPILE_BLOCK):
        return False
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
