# SPDX-License-Identifier: Apache-2.0
"""Optional paired RMSNorm+cat for rank-local HY4-Flash DFly correction."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rms_pair(H, E, WH, WE, Out, stride_h, stride_e, eps,
              DIM: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    part = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    valid = col < DIM
    if part == 0:
        x = tl.load(H + row * stride_h + col, valid, 0.).to(tl.float32)
        weight = tl.load(WH + col, valid, 0.)
    else:
        x = tl.load(E + row * stride_e + col, valid, 0.).to(tl.float32)
        weight = tl.load(WE + col, valid, 0.)
    mean = tl.sum(x * x, 0) / DIM
    # Match native vLLM: weight multiplication follows the cast back to BF16.
    normalized = (x * tl.rsqrt(mean + eps)).to(tl.bfloat16)
    y = normalized.to(tl.float32) * weight.to(tl.float32)
    tl.store(Out + (row * 2 + part) * DIM + col, y, valid)


def supported(hidden, embed, hnorm, enorm):
    if (hidden.ndim != 2 or hidden.shape[1] != 3072 or not 1 <= hidden.shape[0] <= 11
            or embed.shape != hidden.shape or not hidden.is_cuda or torch.is_grad_enabled()):
        return False
    if not all(t.device == hidden.device and t.dtype == torch.bfloat16
               and t.layout == torch.strided and t.stride(-1) == 1 for t in (hidden, embed)):
        return False
    for mod in (hnorm, enorm):
        w = mod.weight
        if (not getattr(mod, "pass_weight", False)
                or getattr(mod, "variance_size_override", None) is not None
                or getattr(mod, "variance_size", None) not in (None, 3072)
                or w.device != hidden.device or w.shape != (3072,)
                or w.dtype != torch.bfloat16 or not w.is_contiguous()
                or mod.variance_epsilon != 1e-5):
            return False
    return True


def launch(hidden, embed, wh, we, eps):
    out = hidden.new_empty((hidden.shape[0], 6144))
    _rms_pair[(hidden.shape[0], 2)](
        hidden, embed, wh, we, out, hidden.stride(0), embed.stride(0),
        eps, DIM=3072, BLOCK=4096, num_warps=4)
    return out
