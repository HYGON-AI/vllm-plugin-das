# SPDX-License-Identifier: Apache-2.0
"""Fused NeoX RoPE for the packed Q/K of the Qwen3-VL vision tower."""

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.triton_utils import tl, triton

from vllm_hcu.patch.config import get_hcu_config
from vllm_hcu.platforms.hcu import on_gfx946


@triton.jit
def _vision_rope(X, Cos, Sin, Out, length, BLOCK: tl.constexpr):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head, col = pair // 36, pair % 36
    valid = pair < length * 1152
    # Q and K each contain length tokens and share the rotation tables.
    token = head // 16
    angle = tl.where(token < length, token, token - length) * 36 + col

    # Adjacent heads access opposite halves first so neighboring half-head
    # spans land in the same memory instruction. Restore the original operand
    # order before the FP32 rotation, including signed-zero handling.
    base = head * 72 + col
    swap = (head & 1) != 0
    lo = tl.where(swap, base + 36, base)
    hi = tl.where(swap, base, base + 36)
    c = tl.load(Cos + angle, valid, 0).to(tl.bfloat16).to(tl.float32)
    s = tl.load(Sin + angle, valid, 0).to(tl.bfloat16).to(tl.float32)
    a = tl.load(X + lo, valid, 0).to(tl.float32)
    b = tl.load(X + hi, valid, 0).to(tl.float32)
    x = tl.where(swap, b, a)
    y = tl.where(swap, a, b)
    left = x * c - y * s
    right = y * c + x * s
    tl.store(Out + lo, tl.where(swap, right, left), valid)
    tl.store(Out + hi, tl.where(swap, left, right), valid)


@ApplyRotaryEmb.register_oot
class HcuApplyRotaryEmb(ApplyRotaryEmb):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Registration precedes model construction and may serve multiple engines.
        config = get_current_vllm_config_or_none()
        policy = get_hcu_config(config)
        compilation = getattr(config, "compilation_config", None)
        model = getattr(config, "model_config", None)
        hf_config = getattr(model, "hf_config", None)
        # Default native dispatch supports fusion. An explicit
        # exclusion vetoes fusion even when ViT forces upstream HIP dispatch.
        self._vision_rope = (
            policy.vision_rope is True
            and (model is None or getattr(hf_config, "model_type", None) == "qwen3_vl")
            and f"-{self.name}" not in getattr(compilation, "custom_ops", ())
        )

    def forward_hip(self, x, cos, sin):
        # Prefer the fused path for packed vision Q/K even with FlashAttention
        # installed. Preserve the upstream HIP dispatch for every other input.
        if self._supports(x, cos, sin):
            return self._apply_vision_rope(x, cos, sin)
        return super().forward_hip(x, cos, sin)

    def forward_native(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        if self._supports(x, cos, sin):
            return self._apply_vision_rope(x, cos, sin)
        return super().forward_native(x, cos, sin)

    def _supports(self, x, cos, sin) -> bool:
        return (
            self._vision_rope
            and on_gfx946()
            and self.is_neox_style
            and not self.enable_fp32_compute
            and x.is_cuda
            and x.device == cos.device == sin.device
            and x.dtype == torch.bfloat16
            and cos.dtype == sin.dtype
            and cos.dtype in (torch.bfloat16, torch.float32)
            and x.ndim == 4
            and x.shape[0] == 2
            and x.shape[2:] == (16, 72)
            and 0 < x.numel() < 2**31
            and cos.shape == sin.shape == (x.shape[1], 36)
            and x.is_contiguous()
            and cos.is_contiguous()
            and sin.is_contiguous()
            and not torch.is_grad_enabled()
        )

    @staticmethod
    def _apply_vision_rope(x, cos, sin):
        out = torch.empty_like(x)
        # Dynamo must not specialize the encoder's dynamic token dimension.
        block, warps = 2048, 8
        if not torch.compiler.is_compiling() and x.shape[1] == 784:
            block, warps = 512, 2
        grid = (triton.cdiv(x.numel() // 2, block),)
        _vision_rope[grid](x, cos, sin, out, x.shape[1], BLOCK=block, num_warps=warps)
        return out


# register_oot indexes by class name and also writes that key to .name.
# Keep its lookup key but use the public operator name for options and counters.
HcuApplyRotaryEmb.name = ApplyRotaryEmb.name
