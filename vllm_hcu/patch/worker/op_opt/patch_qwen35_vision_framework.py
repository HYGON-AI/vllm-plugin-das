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


def _can_inline_rope(block, attention_cls, x, cos, sin):
    attn = block.attn
    return (
        type(attn) is attention_cls
        and x.ndim == 3 and x.shape[1:] == (1, 1152)
        and attn.num_attention_heads_per_partition == 16
        and attn.hidden_size_per_attention_head == 72
        and attn.apply_rotary_emb.is_neox_style
        and not attn.apply_rotary_emb.enable_fp32_compute
        and attn.apply_rotary_emb.apply_rotary_emb_flash_attn is not None
        and getattr(getattr(attn.qkv, "weight", None), "dtype", None) == torch.bfloat16
        and not attn._forward_hooks and not attn._forward_pre_hooks
        and cos is not None and sin is not None
        and cos.shape == sin.shape == (x.shape[0], 36)
        and cos.dtype == sin.dtype and cos.dtype in (torch.float32, torch.bfloat16)
        and cos.device == sin.device == x.device
        and x.shape[0] <= 65535 * 8
    )


def _rope_qkv(y, cos, sin):
    # The flash rotary implementation computes the two NeoX halves in FP32.
    # Expose the strided Q/K view to Inductor without packing it before RoPE.
    tokens = y.shape[0]
    qkv = y.view(tokens, 1, 3, 16, 72)
    a, b = qkv[:, :, :2].float().chunk(2, dim=-1)
    c = cos.view(tokens, 1, 1, 1, 36).float()
    s = sin.view(tokens, 1, 1, 1, 36).float()
    rotated = torch.cat((a * c - b * s, a * s + b * c), dim=-1).to(y.dtype)
    q, k = rotated.permute(2, 1, 0, 3, 4).contiguous().unbind(0)
    return q, k, qkv[:, :, 2].transpose(0, 1)


def _split_rope_qkv(y, cos, sin):
    """Expose two compact RoPE outputs without transposing a combined QK tensor."""
    tokens = y.shape[0]
    q, k, v = y.view(1, tokens, 3, 16, 72).unbind(2)
    c = cos.view(1, tokens, 1, 36).float()
    s = sin.view(1, tokens, 1, 36).float()

    def rotate(x):
        a, b = x.float().chunk(2, dim=-1)
        z = torch.cat((a * c - b * s, a * s + b * c), dim=-1)
        return z.to(x.dtype).contiguous()

    return rotate(q), rotate(k), v


def _rope_block(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                max_seqlen, sequence_lengths, *, flat=False, flatq=False,
                flatp=False, fc1_only=False, split_rope=False):
    attn = self.attn
    n = self.norm1(x)
    y, _ = attn.qkv(n.reshape(-1, 1152) if flatq else n)
    y = y.view(x.shape[0], 1, -1)
    rotate = _split_rope_qkv if split_rope else _rope_qkv
    q, k, v = rotate(y, rotary_pos_emb_cos, rotary_pos_emb_sin)
    context = attn.attn(
        query=q, key=k, value=v, cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen, sequence_lengths=sequence_lengths,
    )
    context = context.transpose(0, 1).reshape_as(x).contiguous()
    projected, _ = attn.proj(context.reshape(-1, 1152) if flatp else context)
    x = x + projected.view_as(x)
    normed = self.norm2(x)
    if fc1_only:
        u = self.mlp.act_fn(self.mlp.linear_fc1(normed.view(-1, 1152)))
        return x + self.mlp.linear_fc2(u[:, None, :])
    if flat:
        return x + self.mlp(normed.view(-1, 1152)).view_as(x)
    return x + self.mlp(normed)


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

    compiled_rope = None
    if henvs.VLLM_HCU_VISION_INLINE_ROPE:
        attention_cls = require_class(module, "Qwen2_5_VisionAttention", TARGET_MODULE)
        require_exact_signature(attention_cls.forward, "Qwen2_5_VisionAttention.forward",
                                positional=("self", "x", "cu_seqlens",
                                            "rotary_pos_emb_cos", "rotary_pos_emb_sin",
                                            "max_seqlen", "sequence_lengths"))
        flat = henvs.VLLM_HCU_VISION_FLAT_MLP
        flatq = henvs.VLLM_HCU_VISION_FLAT_QKV
        split_rope = getattr(henvs, "VLLM_HCU_VISION_SPLIT_ROPE", False)
        flatp = henvs.VLLM_HCU_VISION_FLAT_PROJ
        fc1_only = henvs.VLLM_HCU_VISION_FC1_ONLY

        def specialized(block, x, cu, c, s, longest, lengths):
            return _rope_block(block, x, cu, c, s, longest, lengths, flat=flat,
                               flatq=flatq, flatp=flatp, fc1_only=fc1_only,
                               split_rope=split_rope)
        rope_options = dict(options)
        if henvs.VLLM_HCU_VISION_COORD:
            rope_options["coordinate_descent_tuning"] = True
        compiled_rope = torch.compile(specialized, backend="inductor", fullgraph=True,
                                      dynamic=True, options=rope_options)

    if compiled_rope is not None:
        from vllm.logger import init_logger
        inline_logger = init_logger("vllm.hcu.vision")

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
        if eligible and compiled_rope is not None and _can_inline_rope(
            self, attention_cls, x, rotary_pos_emb_cos, rotary_pos_emb_sin
        ):
            inline_logger.info_once("Selected inline vision RoPE")
            if split_rope:
                inline_logger.info_once("Selected separate vision Q/K rotation")
            fn = compiled_rope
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
