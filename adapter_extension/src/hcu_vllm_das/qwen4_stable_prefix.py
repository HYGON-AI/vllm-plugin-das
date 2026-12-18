# SPDX-License-Identifier: Apache-2.0
"""Qwen4 prefix reproducibility on gfx936 (opt-in, TP1)."""

import os
from copy import copy
from functools import wraps

import torch

from .environment import qwen4_optional_ops_enabled


def requested():
    return (
        qwen4_optional_ops_enabled()
        and os.environ.get("VLLM_HCU_QWEN4_STABLE_PREFIX") == "1"
    )


def eligible(config):
    cache = config.cache_config
    text = config.model_config.hf_text_config
    return (
        requested()
        and cache.enable_prefix_caching
        and cache.cache_dtype == "fp8_e5m2"
        and config.parallel_config.tensor_parallel_size == 1
        and getattr(text, "model_type", None) in ("qwen4_exp_text", "qwen4_moe_text")
        and getattr(text, "hidden_size", None) == 2048
        and getattr(text, "num_attention_heads", None) == 16
        and getattr(text, "num_key_value_heads", None) == 2
        and getattr(text, "num_experts", None) == 256
        and torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).gcnArchName.split(":")[0]
        == "gfx936"
    )


@torch.library.custom_op("hcu_qwen4::stable_proj", mutates_args=())
def stable_proj(
    x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    from vllm.model_executor.determinism.batch_invariant import (
        matmul_kernel_persistent,
        num_compute_units,
    )

    m, k = x.shape
    n = w.shape[0]
    y = x.new_empty((m, n))
    if not m or not n:
        return y
    sms = num_compute_units(x.device.index)
    # Core's default 128x128x64 BF16 tile requires 96 KiB on gfx936.
    grid = (min(sms, ((m + 63) // 64) * ((n + 63) // 64)),)
    matmul_kernel_persistent[grid](
        x,
        w.T,
        y,
        bias,
        m,
        n,
        k,
        *x.stride(),
        *w.T.stride(),
        *y.stride(),
        bias.stride(0) if bias is not None else 1,
        NUM_SMS=sms,
        A_LARGE=x.numel() > 2**31,
        B_LARGE=w.numel() > 2**31,
        C_LARGE=y.numel() > 2**31,
        HAS_BIAS=bias is not None,
        BLOCK_SIZE_M=64,
        BLOCK_SIZE_N=64,
        BLOCK_SIZE_K=32,
        GROUP_SIZE_M=8,
        num_warps=4,
        num_stages=2,
    )
    return y


@stable_proj.register_fake
def _fake(x, w, bias):
    return x.new_empty((x.shape[0], w.shape[0]))


def _gemm(layer, x, w, bias=None):
    if x.ndim == 2 and x.dtype == w.dtype == torch.bfloat16:
        return stable_proj(x, w, bias)
    return layer._qwen4_original_gemm(layer, x, w, bias)


def install():
    from vllm import envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpDecoderLayer, Qwen4ExpModel

    envs.environment_variables.setdefault("VLLM_HCU_QWEN4_STABLE_PREFIX", requested)
    original = Qwen4ExpDecoderLayer.__init__
    if getattr(original, "_hcu_stable", False):
        return

    def stabilize(module):
        for layer in module.modules():
            method = getattr(layer, "quant_method", None)
            if type(method) is UnquantizedLinearMethod:
                layer._qwen4_original_gemm = method._gemm_impl
                layer.quant_method = copy(method)
                layer.quant_method._gemm_impl = _gemm

    @wraps(original)
    def init(self, vllm_config, *args, **kwargs):
        original(self, vllm_config, *args, **kwargs)
        if eligible(vllm_config):
            stabilize(self)

    # The last PP rank owns a separate mixer outside the decoder layers.
    model_init = Qwen4ExpModel.__init__

    @wraps(model_init)
    def init_model(self, *, vllm_config, **kwargs):
        model_init(self, vllm_config=vllm_config, **kwargs)
        mixer = self.hyper_connection_mixer
        if mixer is not None and eligible(vllm_config):
            stabilize(mixer)

    Qwen4ExpModel.__init__ = init_model
    init._hcu_stable = True
    Qwen4ExpDecoderLayer.__init__ = init
