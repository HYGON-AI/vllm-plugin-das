# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Opt-in BF16 NN O/QKV projection tuning; JSON is loaded before tracing."""
import functools
import json
from pathlib import Path

import torch

_CONFIGS = json.loads(Path(__file__).with_name("qwen3_vl_attn_tuning.json").read_text())
_SHAPES = {"attn_o": (4096, 4096), "attn_qkv": (6144, 4096)}
_SEEN = set()
_ACTIVE = False


def classify_prefix(prefix):
    if not isinstance(prefix, str) or not prefix.startswith("language_model.model.layers."):
        return None
    if prefix.endswith(".self_attn.o_proj"):
        return "attn_o"
    if prefix.endswith(".self_attn.qkv_proj"):
        return "attn_qkv"
    return None


def select_config(m, n, k, family):
    if _SHAPES.get(family) != (n, k):
        return None
    return _CONFIGS.get(family, {}).get(str(m))


def supports_device(device):
    return device.arch == "gfx946" and device.cu_count == 96


def projection(x: torch.Tensor, weight: torch.Tensor, family: str) -> torch.Tensor:
    if (x.ndim != 2 or weight.ndim != 2 or not x.is_cuda
            or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
            or x.device != weight.device or not x.is_contiguous()
            or not weight.is_contiguous() or x.shape[1] != weight.shape[0]):
        return torch.matmul(x, weight)
    config = select_config(x.shape[0], weight.shape[1], x.shape[1], family)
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
    key = (family, x.shape[0])
    if key not in _SEEN:
        _SEEN.add(key)
        print("ATTN_GEMM_TUNED_DISPATCH " + json.dumps({
            "family": family, "M": x.shape[0],
            "weight_shape": list(weight.shape), "x_stride": list(x.stride()),
            "config": config,
        }), flush=True)
    return out


def projection_fake(x: torch.Tensor, weight: torch.Tensor, family: str) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[1]))


def patch_linear(module):
    cls = module.UnquantizedLinearMethod
    if getattr(cls, "_attn_gemm_tuned_candidate", False):
        return
    original = cls.apply

    @functools.wraps(original)
    def apply(self, layer, x, bias=None):
        family = classify_prefix(getattr(layer, "prefix", ""))
        if (family is not None and bias is None and x.is_cuda and x.ndim == 2
                and x.dtype == torch.bfloat16 and layer.weight.dtype == x.dtype):
            import vllm.envs as venvs
            import vllm_hcu.platforms.envs as henvs

            n, k = _SHAPES[family]
            if (henvs.VLLM_USE_NN and not venvs.VLLM_BATCH_INVARIANT
                    and getattr(self, "_bolt_gemm", False) is None
                    and tuple(layer.weight.shape) == (k, n)):
                return torch.ops.hcu_qwen3_vl_gemm.attention_projection(
                    x, layer.weight, family,
                )
        return original(self, layer, x, bias)

    cls.apply = apply
    cls._attn_gemm_tuned_candidate = True
    print("ATTN_GEMM_TUNED_INSTALLED " + module.__name__, flush=True)


def activate():
    """Register once at worker startup; environment changes require a restart."""
    global _ACTIVE
    if _ACTIVE:
        return
    op = torch.library.custom_op(
        "hcu_qwen3_vl_gemm::attention_projection", mutates_args=(),
    )(projection)
    op.register_fake(projection_fake)
    from vllm_hcu.patch.import_coordinator import (
        install_import_coordinator, register_post_import,
    )

    install_import_coordinator()
    for index, name in enumerate([
        "vllm.model_executor.layers.linear",
        "vllm_hcu.model_executor.layers.linear",
    ]):
        register_post_import(
            "qwen3_vl_attn_gemm_tuned_" + str(index), name, patch_linear,
            targets=("UnquantizedLinearMethod.apply",), feature_enabled=True,
        )
    _ACTIVE = True
