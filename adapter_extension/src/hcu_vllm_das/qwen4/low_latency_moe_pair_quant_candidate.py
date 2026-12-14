# SPDX-License-Identifier: Apache-2.0
"""One launch for independent shared/routed SiLU quantization, preserving both ABIs."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from vllm.model_executor.layers.quantization.utils.int8_utils import round_int8


@triton.jit
def moe_pair_silu_quant(SHARED, ROUTED, SQ, SS, RQ, RS,
                        M: tl.constexpr, SX: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    if row < M:
        gate = tl.load(SHARED + row * SX + col).to(tl.float32)
        up = tl.load(SHARED + row * SX + 512 + col).to(tl.float32)
        activated = ((gate / (1.0 + libdevice.exp(-gate))) * up).to(tl.bfloat16).to(tl.float32)
        amax = tl.max(tl.abs(activated), 0)
        inv = tl.where(amax == 0.0, 0.0, tl.div_rn(127.0, amax))
        scaled = activated * inv
        nearest = tl.inline_asm_elementwise(
            'v_rndne_f32 $0, $1', constraints='=v,v', args=[scaled],
            dtype=tl.float32, is_pure=True, pack=1)
        q = tl.minimum(tl.maximum(nearest, -128.0), 127.0).to(tl.int8)
        tl.store(SQ + row * 512 + col, q)
        tl.store(SS + row, tl.div_rn(amax, 127.0))
    else:
        routed_row = row - M
        gate = tl.load(ROUTED + routed_row * 1024 + col).to(tl.float32)
        up = tl.load(ROUTED + routed_row * 1024 + 512 + col).to(tl.float32)
        silu = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
        activated = (silu * up).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(activated), 0), 1e-10)
        q = round_int8(activated * (127 / amax))
        tl.store(RQ + routed_row * 512 + col, q)
        tl.store(RS + routed_row, amax / 127)


def quantize_pair(shared, routed):
    m = shared.shape[0]
    if not (1 <= m <= 4 and shared.shape == (m, 1024) and routed.shape == (m*8, 1024)
            and shared.dtype == routed.dtype == torch.bfloat16
            and shared.is_cuda and shared.device == routed.device
            and shared.stride(1) == 1 and routed.is_contiguous()):
        raise ValueError('Unsupported paired MoE activation profile')
    sq = torch.empty((m, 512), device=shared.device, dtype=torch.int8)
    ss = torch.empty((m, 1), device=shared.device, dtype=torch.float32)
    rq = torch.empty((m*8, 512), device=shared.device, dtype=torch.int8)
    rs = torch.empty((m*8, 1), device=shared.device, dtype=torch.float32)
    moe_pair_silu_quant[(m*9,)](shared, routed, sq, ss, rq, rs,
                               m, shared.stride(0), num_warps=2, enable_fp_fusion=False)
    return sq, ss, rq, rs
