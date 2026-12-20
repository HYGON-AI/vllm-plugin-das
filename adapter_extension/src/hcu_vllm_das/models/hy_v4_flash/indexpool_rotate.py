# SPDX-License-Identifier: Apache-2.0
"""Interleaved three-axis RoPE for 128-wide HY4 IndexPool keys and queries."""

import torch

from vllm.triton_utils import tl, triton


def indexer_inverse(config, device, params, rope_dim, heads):
    """Build the same FP32 inverses as rotate_indexer before graph capture."""
    if (device.type != "cuda" or heads != 16 or rope_dim != 64
            or params.get("rope_type", "default") != "default"
            or params.get("mrope_section") != [12, 10, 10]
            or params.get("mrope_interleaved", True) is not True
            or params.get("rope_theta") != 10000000
            or config.parallel_config.tensor_parallel_size != 4
            or config.attention_config.hisparse_config is None):
        return None
    from hcu_vllm_das.environment import fp8_fusions_enabled

    if not fp8_fusions_enabled():
        return None
    props = torch.cuda.get_device_properties(device)
    if (props.gcnArchName.split(":")[0], props.multi_processor_count) != ("gfx936", 80):
        return None
    return params["rope_theta"] ** (
        -torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64
    )


# M-RoPE plane stride varies with the live token count. It is address
# metadata, not a tiling parameter.
@triton.jit(do_not_specialize=["AXIS"])
def _frequencies(P, I, F, AXIS, TOKEN: tl.constexpr):
    token = tl.program_id(0)
    col = tl.arange(0, 32)
    # Core's interleaved [12, 10, 10] layout ends with two time channels.
    axis = tl.where(col < 30, col % 3, 0)
    pos = tl.load(P + axis.to(tl.int64) * AXIS + token * TOKEN).to(tl.float32)
    tl.store(F + token * 32 + col, pos * tl.load(I + col))


@triton.jit
def _rotate(X, O, C, S, HEADS: tl.constexpr):
    row = tl.program_id(0)
    freq = tl.arange(0, 32)
    src = X + row * 128
    dst = O + row * 128
    nope = tl.arange(0, 64)
    tl.store(dst + nope, tl.load(src + nope))
    even = tl.load(src + 64 + 2 * freq).to(tl.float32)
    odd = tl.load(src + 65 + 2 * freq).to(tl.float32)
    offset = (row // HEADS) * 32 + freq
    cos = tl.load(C + offset)
    sin = tl.load(S + offset)
    tl.store(dst + 64 + freq, even * cos - odd * sin)
    tl.store(dst + 96 + freq, odd * cos + even * sin)


def rotate(x, positions, inverse):
    """Use Torch trigonometry and preserve rounding before the FP8 FWHT."""
    if (inverse is None or not x.is_cuda or x.dtype != torch.bfloat16
            or inverse.device != x.device or inverse.dtype != torch.float32
            or not inverse.is_contiguous() or inverse.shape != (32,)
            or not x.is_contiguous() or x.ndim not in (2, 3)
            or x.shape[1:] not in ((128,), (16, 128))
            or positions.device != x.device or positions.dtype != torch.int64
            or positions.shape != (3, x.shape[0]) or not 0 < x.shape[0] <= 8192):
        return None
    tokens = x.shape[0]
    heads = 1 if x.ndim == 2 else 16
    result = torch.empty_like(x)
    freq = torch.empty((tokens, 32), dtype=torch.float32, device=x.device)
    _frequencies[(tokens,)](
        positions, inverse, freq, positions.stride(0), positions.stride(1), num_warps=1,
    )
    _rotate[(tokens * heads,)](
        x, result, freq.cos(), freq.sin(), heads, num_warps=1, enable_fp_fusion=False,
    )
    return result
