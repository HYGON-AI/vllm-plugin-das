# SPDX-License-Identifier: Apache-2.0
"""Use the existing HCU iHC providers for HY4-Flash's 4x3072 residuals."""

import os

import torch

from vllm import envs
from vllm.models.hy_v4.amd.triton_ihc import triton_ihc_post, triton_ihc_pre
from vllm.models.hy_v4.nvidia import hc
from vllm.utils.torch_utils import direct_register_custom_op

from ...hy4_constructor import bind_constructor
from .runtime import is_hcu_platform


def _pre(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
         base: torch.Tensor, magnitude: float, hc_eps: float,
         norm_eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[0] == 0:
        return _pre_fake(x, weight, scale, base, magnitude, hc_eps, norm_eps)
    if os.environ.get("HCU_HY4_FLASH_TUNE_IHC_PRE") == "1":
        from .ihc_pre_gfx938 import tuned_pre

        return tuned_pre(x, weight, scale, base, magnitude, hc_eps, norm_eps)
    return triton_ihc_pre(x, weight, scale, base, magnitude, hc_eps, norm_eps)


def _pre_fake(x, weight, scale, base, magnitude, hc_eps, norm_eps):
    return x.new_empty((x.shape[0], x.shape[2])), scale.new_empty(x.shape[:2])


def _pre_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_weight: torch.Tensor,
    packed: torch.Tensor,
    magnitude: float,
    hc_eps: float,
    pre_norm_eps: float,
    post_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[0] == 0:
        return _pre_norm_fake(
            x, weight, scale, base, norm_weight, packed, magnitude, hc_eps,
            pre_norm_eps, post_norm_eps,
        )
    from .ihc_pre_norm_gfx938 import pre_norm

    return pre_norm(
        x, weight, scale, base, norm_weight, packed, magnitude, hc_eps,
        pre_norm_eps, post_norm_eps,
    )


def _pre_norm_fake(x, weight, scale, base, norm_weight, packed, magnitude,
                   hc_eps, pre_norm_eps, post_norm_eps):
    return (
        x.new_empty((x.shape[0], x.shape[2]), dtype=x.dtype),
        x.new_empty((x.shape[0], 4), dtype=torch.float32),
    )


def _post_pre_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_weight: torch.Tensor,
    packed: torch.Tensor,
    magnitude: float,
    hc_eps: float,
    pre_norm_eps: float,
    post_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.shape[0] == 0:
        return _post_pre_norm_fake(
            x, residual, post, weight, scale, base, norm_weight, packed,
            magnitude, hc_eps, pre_norm_eps, post_norm_eps,
        )
    from .ihc_pre_norm_gfx938 import post_pre_norm

    return post_pre_norm(
        x, residual, post, weight, scale, base, norm_weight, packed,
        magnitude, hc_eps, pre_norm_eps, post_norm_eps,
    )


def _post_pre_norm_fake(x, residual, post, weight, scale, base, norm_weight,
                        packed, magnitude, hc_eps, pre_norm_eps,
                        post_norm_eps):
    return (
        torch.empty_like(residual),
        x.new_empty((x.shape[0], x.shape[1]), dtype=x.dtype),
        x.new_empty((x.shape[0], 4), dtype=torch.float32),
    )


def _post(x: torch.Tensor, residual: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    if x.shape[0] == 0:
        return torch.empty_like(residual)
    return triton_ihc_post(x, residual, gates)


def _post_fake(x, residual, gates):
    return torch.empty_like(residual)


direct_register_custom_op("hcu_hyv4_flash_ihc_pre", _pre, fake_impl=_pre_fake)
direct_register_custom_op("hcu_hyv4_flash_ihc_post", _post, fake_impl=_post_fake)
direct_register_custom_op(
    "hcu_hyv4_flash_ihc_pre_norm", _pre_norm, fake_impl=_pre_norm_fake
)
direct_register_custom_op(
    "hcu_hyv4_flash_ihc_post_pre_norm", _post_pre_norm,
    fake_impl=_post_pre_norm_fake,
)


class _FlashHCPre(hc.HYV4HCPreLayer):
    def prepare_fused_weights(self) -> bool:
        """Build the bf16 hi/lo GEMM weight after checkpoint loading."""
        self._fused_ok = False
        if os.environ.get("HCU_HY4_FLASH_FUSED_IHC_PRE_NORM") != "1":
            return False
        weight = getattr(getattr(self, "hc_fn", None), "weight", None)
        if (weight is None or not weight.is_cuda
                or weight.shape != (8, 12288)
                or weight.dtype != torch.float32 or not weight.is_contiguous()
                or self.hpc_op is not None):
            return False
        try:
            props = torch.cuda.get_device_properties(weight.device)
        except Exception:  # noqa: BLE001
            return False
        if (props.gcnArchName.split(":")[0] != "gfx938"
                or props.multi_processor_count != 64):
            return False
        from .ihc_pre_norm_gfx938 import build_gemm_weight

        packed = build_gemm_weight(weight)
        if "_fused_packed" in self._buffers:
            self._buffers["_fused_packed"] = packed
        else:
            self.register_buffer("_fused_packed", packed, persistent=False)
        self._fused_ok = True
        return True

    def forward(self, x):
        w = self.hc_fn.weight
        if (x.is_cuda and x.ndim == 3 and x.is_contiguous()
                and x.dtype == torch.bfloat16 and w.dtype == torch.float32
                and w.is_contiguous() and self.hpc_op is None):
            return torch.ops.vllm.hcu_hyv4_flash_ihc_pre(
                x, w, self.hc_scale, self.hc_base, self.magnitude, self.hc_eps,
                self.layernorm_epsilon,
            )
        return super().forward(x)


class _FlashHCPost(hc.HYV4HCPostLayer):
    def forward(self, x, residual, post):
        if (x.is_cuda and x.ndim == 2 and x.is_contiguous()
                and x.dtype == torch.bfloat16 and residual.is_contiguous()
                and post.dtype == torch.float32 and post.is_contiguous()
                and self.hpc_op is None):
            return torch.ops.vllm.hcu_hyv4_flash_ihc_post(x, residual, post)
        return super().forward(x, residual, post)


def try_fused_pre_norm(hc_pre, norm, x):
    """Return ``(normed, post_gates)`` when the fused iHC pre+norm path applies."""
    if hc_pre is None or not getattr(hc_pre, "_fused_ok", False):
        return None
    packed = getattr(hc_pre, "_fused_packed", None)
    weight = getattr(getattr(hc_pre, "hc_fn", None), "weight", None)
    norm_weight = getattr(norm, "weight", None)
    norm_eps = getattr(norm, "variance_epsilon", None)
    if (packed is None or weight is None or norm_weight is None
            or norm_eps is None or getattr(hc_pre, "hpc_op", None) is not None
            or not x.is_cuda or x.ndim != 3 or x.shape[1:] != (4, 3072)
            or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or weight.shape != (8, 12288) or weight.dtype != torch.float32
            or not weight.is_contiguous()
            or norm_weight.shape != (3072,)
            or norm_weight.dtype not in (torch.bfloat16, torch.float32)
            or not norm_weight.is_contiguous()):
        return None
    return torch.ops.vllm.hcu_hyv4_flash_ihc_pre_norm(
        x, weight, hc_pre.hc_scale, hc_pre.hc_base, norm_weight, packed,
        hc_pre.magnitude, hc_pre.hc_eps, hc_pre.layernorm_epsilon,
        float(norm_eps),
    )


def try_fused_post_pre_norm(hc_post, hc_pre, norm, x, residual, post):
    """Return ``(new_residual, normed, new_post)`` when post+pre+norm fuses."""
    if hc_pre is None or not getattr(hc_pre, "_fused_ok", False):
        return None
    if hc_post is None or getattr(hc_post, "hpc_op", None) is not None:
        return None
    packed = getattr(hc_pre, "_fused_packed", None)
    weight = getattr(getattr(hc_pre, "hc_fn", None), "weight", None)
    norm_weight = getattr(norm, "weight", None)
    norm_eps = getattr(norm, "variance_epsilon", None)
    if (packed is None or weight is None or norm_weight is None
            or norm_eps is None or getattr(hc_pre, "hpc_op", None) is not None
            or not x.is_cuda or x.ndim != 2 or x.shape[1] != 3072
            or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or not residual.is_cuda or residual.ndim != 3
            or residual.shape != (x.shape[0], 4, 3072)
            or residual.dtype != x.dtype or not residual.is_contiguous()
            or residual.device != x.device
            or not post.is_cuda or post.shape != (x.shape[0], 4)
            or post.dtype != torch.float32 or not post.is_contiguous()
            or post.device != x.device
            or weight.shape != (8, 12288) or weight.dtype != torch.float32
            or not weight.is_contiguous()
            or norm_weight.shape != (3072,)
            or norm_weight.dtype not in (torch.bfloat16, torch.float32)
            or not norm_weight.is_contiguous()):
        return None
    return torch.ops.vllm.hcu_hyv4_flash_ihc_post_pre_norm(
        x, residual, post, weight, hc_pre.hc_scale, hc_pre.hc_base,
        norm_weight, packed, hc_pre.magnitude, hc_pre.hc_eps,
        hc_pre.layernorm_epsilon, float(norm_eps),
    )


class _FlashHCLayer(hc.HYV4HCLayer):
    __init__ = bind_constructor(hc.HYV4HCLayer.__init__, {
        "HYV4HCPreLayer": _FlashHCPre, "HYV4HCPostLayer": _FlashHCPost,
    })


def make_flash_hc_layer(config, layer_idx, *, prefix):
    layer = hc.HYV4HCLayer
    if (getattr(config, "enable_ihc", False) and config.hidden_size == 3072
            and config.hc_mult == 4 and not envs.VLLM_BATCH_INVARIANT
            and is_hcu_platform() and torch.cuda.is_available()
            and ((torch.cuda.get_device_properties().gcnArchName.split(":")[0],
                  torch.cuda.get_device_properties().multi_processor_count)
                 in (("gfx936", 80), ("gfx938", 64)))):
        layer = _FlashHCLayer
    return layer(config, layer_idx, prefix=prefix)
