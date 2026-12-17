# SPDX-License-Identifier: Apache-2.0
"""Fused NeoX RoPE for the packed Q/K of the Qwen3-VL vision tower."""

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.triton_utils import tl, triton

from vllm_hcu.patch.config import get_hcu_config
from vllm_hcu.platforms.envs import vision_rope_enabled
from vllm_hcu.platforms.hcu import on_gfx946


@triton.jit
def _vision_rope(X, Cos, Sin, Out, length, BLOCK: tl.constexpr):
    # [2, length, 16, 72] and a shared [length, 36] lookup table.
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head, col = pair // 36, pair % 36
    valid = pair < length * 2 * 16 * 36
    offset = head * 72 + col
    angle = (head // 16 % length) * 36 + col
    a = tl.load(X + offset, valid, 0).to(tl.float32)
    b = tl.load(X + offset + 36, valid, 0).to(tl.float32)
    c = tl.load(Cos + angle, valid, 0).to(tl.bfloat16).to(tl.float32)
    s = tl.load(Sin + angle, valid, 0).to(tl.bfloat16).to(tl.float32)

    # Match native BF16 rounding of each product before the add/subtract.
    ac = (a * c).to(tl.bfloat16).to(tl.float32)
    bs = (b * s).to(tl.bfloat16).to(tl.float32)
    bc = (b * c).to(tl.bfloat16).to(tl.float32)
    a_sin = (a * s).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + offset, ac - bs, valid)
    tl.store(Out + offset + 36, bc + a_sin, valid)


@ApplyRotaryEmb.register_oot
class HcuApplyRotaryEmb(ApplyRotaryEmb):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Registration precedes model construction and may serve multiple engines.
        config = get_current_vllm_config_or_none()
        policy = get_hcu_config(getattr(config, "additional_config", None))
        compilation = getattr(config, "compilation_config", None)
        model = getattr(config, "model_config", None)
        hf_config = getattr(model, "hf_config", None)
        # Default native dispatch still supports the opt-in fusion. An explicit
        # exclusion vetoes fusion even when ViT forces upstream HIP dispatch.
        self._vision_rope = (
            vision_rope_enabled(policy.vision_rope)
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
        block = 2048
        grid = (triton.cdiv(x.numel() // 2, block),)
        _vision_rope[grid](x, cos, sin, out, x.shape[1], BLOCK=block, num_warps=8)
        return out


# register_oot indexes by class name and also writes that key to .name.
# Keep its lookup key but use the public operator name for options and counters.
HcuApplyRotaryEmb.name = ApplyRotaryEmb.name
