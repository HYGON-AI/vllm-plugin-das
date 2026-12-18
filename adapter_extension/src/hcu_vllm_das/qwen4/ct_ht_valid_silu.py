# SPDX-License-Identifier: Apache-2.0
"""Isolated gfx936 W4A8 packed expert intermediate. No package changes.

Input [n*8,1024] BF16 in original token/slot order, local IDs are int32.
The sorted expert list is truncated by ct_ht_local_routes before both GEMMs.
Only consume a local slot with 0 <= expert < 128. Keep both BF16 roundings
from the installed HIP GLU, then the installed large-row INT8 arithmetic.
Never use the dense down-projection or an unmasked reduction on this output.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _valid_silu_quant(X, IDs, Q, S):
    row = tl.program_id(0)
    expert = tl.load(IDs + row)
    if (expert < 0) | (expert >= 128):
        return
    cols = tl.arange(0, 512)
    gate = tl.load(X + row * 1024 + cols).to(tl.float32)
    up = tl.load(X + row * 1024 + 512 + cols).to(tl.float32)
    # The native HIP GLU multiplies the reciprocal, not an exact division.
    power = tl.inline_asm_elementwise('v_exp_f32 $0, $1', constraints='=v,v',
        args=[-gate * 1.4426950408889634], dtype=tl.float32, is_pure=True, pack=1)
    inv = tl.inline_asm_elementwise('v_rcp_f32 $0, $1', constraints='=v,v',
        args=[1.0 + power], dtype=tl.float32, is_pure=True, pack=1)
    silu = (gate * inv).to(tl.bfloat16).to(tl.float32)
    value = (silu * up).to(tl.bfloat16).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(value)), 1e-10)
    q = libdevice.nearbyint(value * (127 / peak)).to(tl.int8)
    tl.store(Q + row * 512 + cols, q)
    tl.store(S + row, peak / 127)


def fused_local(up, ids, *, warps=1, outputs=None):
    n=ids.shape[0]
    if (not 6104 <= n <= 16384 or up.shape != (8*n,1024) or ids.shape != (n,8)
            or up.dtype != torch.bfloat16 or ids.dtype != torch.int32
            or not up.is_contiguous() or not ids.is_contiguous()
            or not up.is_cuda or up.device != ids.device or warps not in (1,2,4)):
        raise ValueError('requires large local W4A8 packed inputs')
    if outputs is None:
        out=torch.empty((8*n,512),device=up.device,dtype=torch.int8)
        scale=torch.empty((8*n,1),device=up.device,dtype=torch.float32)
    else:
        out,scale=outputs
        if (out.shape!=(8*n,512) or scale.shape!=(8*n,1) or out.dtype!=torch.int8
                or scale.dtype!=torch.float32 or not out.is_contiguous() or not scale.is_contiguous()
                or out.device!=up.device or scale.device!=up.device):
            raise ValueError('incorrect probe buffers')
    _valid_silu_quant[(8*n,)](up, ids, out, scale, num_warps=warps, num_stages=1)
    return out,scale
