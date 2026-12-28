# SPDX-License-Identifier: Apache-2.0
"""Use the existing HCU iHC providers for HY4-Flash's 4x3072 residuals."""

import os

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.models.hy_v4.amd.triton_ihc import triton_ihc_post, triton_ihc_pre
from vllm.models.hy_v4.nvidia import hc
from vllm.utils.torch_utils import direct_register_custom_op

from ...environment import _MASTER_SWITCH, _flag
from ...hy4_constructor import bind_constructor
from .runtime import is_hcu_platform


logger = init_logger(__name__)


def _select_prefill_pre():
    """Read once before graph capture. Keep Core's globals and other models intact."""
    mode = os.environ.get("HCU_HY4_FLASH_IHC_PRE", "2048x1")
    if mode == "native" or not _flag(_MASTER_SWITCH, default=True):
        return triton_ihc_pre
    warps = {"2048x1": 1, "2048x4": 4}
    if mode not in warps:
        raise ValueError("HCU_HY4_FLASH_IHC_PRE expects native, 2048x1 or 2048x4")
    return bind_constructor(triton_ihc_pre, {
        "_BLOCK_K": 2048, "_PRE_STAGE1_WARPS": warps[mode],
    })


_prefill_pre = _select_prefill_pre()


def _pre_provider(x, weight):
    # The custom op receives real, rank-local tensors even under PIECEWISE.
    # Use the local row count and layout independently of the parallel configuration.
    if (_prefill_pre is not triton_ihc_pre and 128 <= x.shape[0] <= 1024
            and x.shape[1:] == (4, 3072) and weight.shape == (8, 12288)
            and x.is_cuda and weight.device == x.device
            and x.dtype == torch.bfloat16 and x.is_contiguous()
            and weight.dtype == torch.float32 and weight.is_contiguous()
            and not envs.VLLM_BATCH_INVARIANT and is_hcu_platform()
            and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] == "gfx936"):
        return _prefill_pre
    return triton_ihc_pre


def _pre(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
         base: torch.Tensor, magnitude: float, hc_eps: float,
         norm_eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[0] == 0:
        return _pre_fake(x, weight, scale, base, magnitude, hc_eps, norm_eps)
    provider = _pre_provider(x, weight)
    result = provider(x, weight, scale, base, magnitude, hc_eps, norm_eps)
    if provider is not triton_ihc_pre:
        logger.info_once("HYV4 Flash tuned iHC pre active")
    return result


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
        layer = _FlashHCLayer
    return layer(config, layer_idx, prefix=prefix)
