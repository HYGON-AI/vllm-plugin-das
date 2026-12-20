# SPDX-License-Identifier: Apache-2.0
"""Use the existing HCU iHC providers for HY4-Flash's 4x3072 residuals."""

import torch

from vllm import envs
from vllm.models.hy_v4.amd.triton_ihc import triton_ihc_post
from vllm.models.hy_v4.nvidia import hc
from vllm.utils.torch_utils import direct_register_custom_op

from ...hy4_constructor import bind_constructor
from .ihc_rows import select_pre
from .runtime import is_hcu_platform


def _pre(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
         base: torch.Tensor, magnitude: float, hc_eps: float,
         norm_eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[0] == 0:
        return _pre_fake(x, weight, scale, base, magnitude, hc_eps, norm_eps)
    return select_pre(x)(x, weight, scale, base, magnitude, hc_eps, norm_eps)


def _pre_fake(x, weight, scale, base, magnitude, hc_eps, norm_eps):
    return x.new_empty((x.shape[0], x.shape[2])), scale.new_empty(x.shape[:2])


def _post(x: torch.Tensor, residual: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    if x.shape[0] == 0:
        return torch.empty_like(residual)
    return triton_ihc_post(x, residual, gates)


def _post_fake(x, residual, gates):
    return torch.empty_like(residual)


direct_register_custom_op("hcu_hyv4_flash_ihc_pre", _pre, fake_impl=_pre_fake)
direct_register_custom_op("hcu_hyv4_flash_ihc_post", _post, fake_impl=_post_fake)


class _FlashHCPre(hc.HYV4HCPreLayer):
    _sp_prefill = False

    def forward(self, x, tokens=None):
        w = self.hc_fn.weight
        if self._sp_prefill:
            return torch.ops.vllm.hcu_hyv4_sp_pre(
                x, tokens, w, self.hc_scale, self.hc_base, self.magnitude, self.hc_eps,
                self.layernorm_epsilon,
            )
        if (x.is_cuda and x.ndim == 3 and x.is_contiguous()
                and x.dtype == torch.bfloat16 and w.dtype == torch.float32
                and w.is_contiguous() and self.hpc_op is None):
            return torch.ops.vllm.hcu_hyv4_flash_ihc_pre(
                x, w, self.hc_scale, self.hc_base, self.magnitude, self.hc_eps,
                self.layernorm_epsilon,
            )
        return super().forward(x)


class _FlashHCPost(hc.HYV4HCPostLayer):
    _sp_prefill = False
    _sp_restore = False

    def forward(self, x, residual, post):
        if self._sp_prefill:
            return torch.ops.vllm.hcu_hyv4_sp_post(x, residual, post, self._sp_restore)
        if (x.is_cuda and x.ndim == 2 and x.is_contiguous()
                and x.dtype == torch.bfloat16 and residual.is_contiguous()
                and post.dtype == torch.float32 and post.is_contiguous()
                and self.hpc_op is None):
            return torch.ops.vllm.hcu_hyv4_flash_ihc_post(x, residual, post)
        return super().forward(x, residual, post)


class _FlashHCLayer(hc.HYV4HCLayer):
    __init__ = bind_constructor(hc.HYV4HCLayer.__init__, {
        "HYV4HCPreLayer": _FlashHCPre, "HYV4HCPostLayer": _FlashHCPost,
    })


def make_flash_hc_layer(config, layer_idx, *, prefix):
    layer = hc.HYV4HCLayer
    if (getattr(config, "enable_ihc", False) and config.hidden_size == 3072
            and config.hc_mult == 4 and not envs.VLLM_BATCH_INVARIANT
            and is_hcu_platform() and torch.cuda.is_available()
            and torch.cuda.get_device_properties().gcnArchName.split(":")[0] == "gfx936"):
        from .wave30 import prepare

        prepare()
        layer = _FlashHCLayer
    return layer(config, layer_idx, prefix=prefix)
