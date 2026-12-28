"""Host launchers for the packaged gfx936 Vision fusions."""

import ctypes
import logging
from functools import lru_cache
from pathlib import Path

import torch
import triton
from triton.language import constexpr

from .aot import BinaryUnavailable, binary_kernel


_NORM_LIBRARY = Path(__file__).resolve().with_name("assets") / "gfx936_layernorm.so"


@binary_kernel("c47c7b8ec7cefc36948ba1b2ab05ed9c18212c773b512d064238c94c5f89982d")
def _bias_gelu_int8(X, B, LUT, Q, S, M, K: constexpr, R: constexpr,
                   C: constexpr, TABLE: constexpr, ERF: constexpr,
                   FULL: constexpr):
    ...


@lru_cache(maxsize=4)
def gelu_lookup(device, activation):
    # The post-bias value is BF16. Applying the installed GELU to every BF16
    # bit pattern yields its exact rounded result in a 128 KiB table.
    bits = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
    return activation(bits.view(torch.bfloat16))


def _quant_output(x):
    return (torch.empty_like(x, dtype=torch.int8, memory_format=torch.contiguous_format),
            torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32))


@lru_cache(maxsize=1)
def _hip_norm_function():
    try:
        library = ctypes.CDLL(str(_NORM_LIBRARY))
        invoke = library.gfx936_ln_add
    except (OSError, AttributeError) as error:
        # Cache a negative lookup too. Exceptions are not cached by lru_cache.
        logging.getLogger(__name__).warning("Skipping gfx936 HIP LayerNorm: %s", error)
        return None
    invoke.argtypes = ([ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_float, ctypes.c_int,
                       ctypes.c_int, ctypes.c_bool, ctypes.c_void_p])
    invoke.restype = ctypes.c_int
    return invoke


def _hip_norm_quant(x, other, weight, bias, residual, rows, eps, cfg):
    invoke = _hip_norm_function()
    if invoke is None:
        raise BinaryUnavailable("gfx936 LayerNorm library or entry point unavailable")
    from lightop.quant import per_token_quant_int8

    output = torch.empty_like(residual)
    pointers = [t.data_ptr() for t in (x, other, weight, bias, residual, output)]
    stream = torch.cuda.current_stream(x.device).cuda_stream
    status = invoke(*pointers, None, rows, eps, cfg["rows"], cfg["hip_quant"],
                    cfg["precise_var"], stream)
    if status:
        raise RuntimeError(f"gfx936 fused LayerNorm launch failed with HIP error {status}")
    return residual, per_token_quant_int8(output)


def gelu_quant(x, bias, activation, cfg):
    k = x.size(-1)
    m = x.numel() // k
    q, scale = _quant_output(x)
    table = gelu_lookup(x.device, activation) if cfg["table"] else bias
    erf = getattr(activation, "approximate", "tanh") == "none"
    r = cfg["rows"]
    _bias_gelu_int8[(triton.cdiv(m, r),)](
        x, bias, table, q, scale, m, k, r, triton.next_power_of_2(k), cfg["table"], erf,
        m % r == 0, num_warps=cfg["warps"], num_stages=1, enable_fp_fusion=cfg["fma"])
    return q, scale


@binary_kernel("c2a276d86a4651902bba915a366d2c23ade388d5e4e172325958e61ec2040cc4")
def _add_layernorm_int8(X, Y, W, B, R0, Q, S, M, EPS, K: constexpr,
                       R: constexpr, C: constexpr, MOMENTS: constexpr,
                       FULL: constexpr):
    ...


def norm_add_quant(x, other, weight, bias, eps, cfg):
    k = x.size(-1)
    m = x.numel() // k
    residual = torch.empty_like(x, memory_format=torch.contiguous_format)
    if "hip_quant" in cfg:
        return _hip_norm_quant(x, other, weight, bias, residual, m, eps, cfg)
    q, scale = _quant_output(x)
    r = cfg["rows"]
    grid = (triton.cdiv(m, r),)
    _add_layernorm_int8[grid](
        x, other, weight, bias, residual, q, scale, m, eps, k, r,
        triton.next_power_of_2(k), cfg["moments"], m % r == 0,
        num_warps=cfg["warps"], num_stages=1, enable_fp_fusion=cfg["fma"])
    return residual, (q, scale)


@binary_kernel("bfc4c6cba5908f3707d96691b7ded10d9c4385b253a45ea664d09bab625c9003")
def _pack_rope(X, C, S, OUT, T, B: constexpr, TILE: constexpr,
                ROUNDED_PRODUCT: constexpr):
    ...


def rope_pack(packed, cosine, sine, cfg):
    t, b, _ = packed.shape
    out = torch.empty((2, b, t, 16, 72), device=packed.device, dtype=packed.dtype)
    options = {"num_warps": cfg["warps"], "num_stages": 1, "enable_fp_fusion": cfg["fma"]}
    tile = cfg["block"]
    _pack_rope[(triton.cdiv(t * 16 * 36, tile), 2 * b)](
        packed, cosine, sine, out, t, b, tile, cfg["rounded_product"], **options)
    q, k = out.unbind(0)
    v = packed.view(t, b, 3, 16, 72)[:, :, 2].transpose(0, 1)
    return q, k, v
