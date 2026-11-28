# SPDX-License-Identifier: Apache-2.0
"""Fused wire conversion for GLM-5.3's four-row DP8 MoE dispatch."""

import torch

from .glm53_packed_ag import Glm53PackedAgPrepare

import triton
import triton.language as tl


@triton.jit
def _wire_rows(x, weights, ids, scales, wire, STRIDE: tl.constexpr,
               PACK: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    activation = column < 1024
    weight = (column >= 1024) & (column < 1032)
    index = (column >= 1032) & (column < 1040)
    scale = column == 1040
    dst = wire + row * STRIDE + column
    x_ptr = x + row * 1024 + column
    w_ptr = weights + row * 8 + (column - 1024)
    i_ptr = ids + row * 8 + (column - 1032)
    s_ptr = scales + row + (column - 1040)
    if PACK:
        a = tl.load(x_ptr, mask=activation, other=0)
        w = tl.load(w_ptr, mask=weight, other=0)
        i = tl.load(i_ptr, mask=index, other=0)
        s = tl.load(s_ptr, mask=scale, other=0)
        tl.store(dst, a | w | i | s, column < STRIDE)
    else:
        value = tl.load(dst, column < 1041, other=0)
        tl.store(x_ptr, value, mask=activation)
        tl.store(w_ptr, value, mask=weight)
        tl.store(i_ptr, value, mask=index)
        tl.store(s_ptr, value, mask=scale)


def wire_rows(activation, weights, ids, scales, wire, pack):
    rows, stride = wire.shape
    _wire_rows[(rows, triton.cdiv(stride, 256))](
        activation.view(torch.int32), weights.view(torch.int32),
        ids, scales.view(torch.int32), wire, stride, pack, 256, num_warps=4)


class Glm53TritonPackedAgPrepare(Glm53PackedAgPrepare):
    dispatch_type = "Triton packed"

    def _dispatch(self, group, sizes, activation, weights, ids, scales):
        wire = torch.empty((4, 1044), dtype=torch.int32, device=activation.device)
        wire_rows(activation.contiguous(), weights.contiguous(), ids.contiguous(),
                  scales.contiguous(), wire, True)
        gathered = group.all_gatherv(wire, dim=0, sizes=sizes)
        outputs = [torch.empty((32, *x.shape[1:]), dtype=x.dtype, device=x.device)
                   for x in (activation, weights, ids)]
        output_scales = torch.empty((32, 1), dtype=scales.dtype, device=scales.device)
        wire_rows(*outputs, output_scales, gathered, False)
        return (*outputs, output_scales)
