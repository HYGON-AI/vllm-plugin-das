# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Opt-in BF16 NN down-projection tuning for the measured gfx946/96-CU GPU."""
import functools
import json

import torch

_SEEN = set()
_ACTIVE = False


def select_config(m, n, k):
    if (n, k) != (4096, 12288) or m not in (2, 4, 8, 16, 24, 32, 64):
        return None
    bk, split = (128, 4) if m == 64 else (64, 8)
    return dict(
        BLOCK_SIZE_M=32, BLOCK_SIZE_N=128, BLOCK_SIZE_K=bk,
        NUM_KSPLIT=split, SPLITK_BLOCK_SIZE=k // split, GROUP_SIZE_M=1,
        num_warps=4, num_stages=2, cache_modifier=".ca",
    )


def eligible_prefix(prefix):
    return (isinstance(prefix, str)
            and prefix.startswith("language_model.model.layers.")
            and prefix.endswith(".mlp.down_proj"))


def supports_device(device):
    return device.arch == "gfx946" and device.cu_count == 96


def down_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if (x.ndim != 2 or weight.ndim != 2 or not x.is_cuda
            or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
            or weight.device != x.device or not x.is_contiguous()
            or not weight.is_contiguous() or x.shape[1] != weight.shape[0]):
        return torch.matmul(x, weight)
    config = select_config(x.shape[0], weight.shape[1], x.shape[1])
    if config is None:
        return torch.mm(x, weight)
    from boltops.gemm.triton.gemm_a16w16 import gemm_a16w16
    from boltops.utility.arch_info import get_device_info

    device = get_device_info(x.device)
    if not supports_device(device):
        return torch.mm(x, weight)
    out = torch.empty((x.shape[0], weight.shape[1]), device=x.device, dtype=x.dtype)
    gemm_a16w16(x, weight.t(), out, bias=None, activation=None,
               device=device, config=config)
    if x.shape[0] not in _SEEN:
        _SEEN.add(x.shape[0])
        print("MLP_DOWN_SPLITK_DISPATCH " + json.dumps({
            "M": x.shape[0], "x_stride": list(x.stride()),
            "weight_shape": list(weight.shape),
            "weight_stride": list(weight.stride()), "config": config,
        }), flush=True)
    return out


def down_projection_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[1]))


def _patch_linear(module):
    cls = module.UnquantizedLinearMethod
    if getattr(cls, "_mlp_down_splitk_candidate", False):
        return
    original = cls.apply

    @functools.wraps(original)
    def apply(self, layer, x, bias=None):
        if (bias is None and x.is_cuda and x.ndim == 2
                and x.dtype == torch.bfloat16
                and layer.weight.dtype == x.dtype
                and eligible_prefix(getattr(layer, "prefix", ""))):
            import vllm.envs as envs
            import vllm_hcu.platforms.envs as henvs

            if (henvs.VLLM_USE_NN and not envs.VLLM_BATCH_INVARIANT
                    and getattr(self, "_bolt_gemm", False) is None
                    and tuple(layer.weight.shape) == (12288, 4096)):
                return torch.ops.hcu_qwen3_vl_gemm.down_projection(x, layer.weight)
        return original(self, layer, x, bias)

    cls.apply = apply
    cls._mlp_down_splitk_candidate = True
    print("MLP_DOWN_SPLITK_INSTALLED " + module.__name__, flush=True)


def activate():
    """Register once at worker startup; environment changes require a restart."""
    global _ACTIVE
    if _ACTIVE:
        return
    op = torch.library.custom_op(
        "hcu_qwen3_vl_gemm::down_projection", mutates_args=(),
    )(down_projection)
    op.register_fake(down_projection_fake)
    from vllm_hcu.patch.import_coordinator import (
        install_import_coordinator, register_post_import,
    )

    install_import_coordinator()
    for index, name in enumerate([
        "vllm.model_executor.layers.linear",
        "vllm_hcu.model_executor.layers.linear",
    ]):
        register_post_import(
            "qwen3_vl_down_splitk_" + str(index), name, _patch_linear,
            targets=("UnquantizedLinearMethod.apply",), feature_enabled=True,
        )
    _ACTIVE = True
