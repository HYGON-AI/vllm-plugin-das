# SPDX-License-Identifier: Apache-2.0
"""Carry per-row INT8 data and FP32 scales through one SP shared all-gather."""
from __future__ import annotations

import os

import torch
from vllm.triton_utils import tl, triton

from . import _kimi_k3_activation_quant as fusion


def pack_pair(pair):
    """Each rank sends its contiguous INT8 matrix followed by FP32 scales."""
    quantized, scales = pair
    if (quantized.untyped_storage().data_ptr() == scales.untyped_storage().data_ptr()
            and scales.data_ptr() == quantized.data_ptr() + quantized.numel()):
        return quantized.as_strided((quantized.numel() + scales.numel() * 4,), (1,))
    return torch.cat((quantized.view(-1), scales.view(torch.int8).view(-1)))


@triton.jit(do_not_specialize=["ROWS_PER_RANK"])
def _unpack_sp_shared_quant(packet, q, scales, ROWS_PER_RANK,
                            WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rank = row // ROWS_PER_RANK
    local_row = row % ROWS_PER_RANK
    start = rank * ROWS_PER_RANK * (WIDTH + 4)
    cols = tl.arange(0, BLOCK)
    value = tl.load(packet + start + local_row * WIDTH + cols, cols < WIDTH, other=0)
    tl.store(q + row * WIDTH + cols, value, cols < WIDTH)
    scale_address = packet + start + ROWS_PER_RANK * WIDTH + local_row * 4
    scale = tl.load(scale_address.to(tl.pointer_type(tl.float32)))
    tl.store(scales + row, scale)


def unpack_pair(packet, width, tp_size=1):
    rows = packet.numel() // ((width + 4) * tp_size)
    if not packet.is_cuda:
        # CPU reference for byte/row-order tests; serving uses one GPU launch.
        chunks = packet.view(tp_size, rows * (width + 4))
        return (chunks[:, :rows * width].reshape(tp_size * rows, width).contiguous(),
                chunks[:, rows * width:].contiguous().view(torch.float32).view(-1, 1))
    q = torch.empty((rows * tp_size, width), device=packet.device, dtype=torch.int8)
    scales = torch.empty((rows * tp_size, 1), device=packet.device, dtype=torch.float32)
    _unpack_sp_shared_quant[(rows * tp_size,)](
        packet, q, scales, rows, WIDTH=width, BLOCK=triton.next_power_of_2(width),
        num_warps=4)
    return q, scales


def try_shared_mlp(layer, x, tp_size, all_gather):
    """Return TP partials, or decline before communication/GEMM takes place.

    The caller retains its original reduce-scatter and fallback BF16 path.
    No activation is reconstructed from INT8. The existing BF16 row is used
    only as a shape/dtype view for an explicitly prequantized linear consumer.
    """
    if os.environ.get("VLLM_HCU_K3_SP_SHARED_QUANT_GATHER", "1") != "1":
        return None
    if not fusion.enabled() or tp_size < 2 or not fusion._tensor_supported(x):
        return None
    pair = fusion.source_pair(x)
    if pair is None or not fusion.can_consume_pair(layer.gate_up_proj):
        return None
    if fusion._mlp_width(layer, x) is None:
        return None
    quantized, scales = pair
    width = x.shape[-1]
    if (width % 4 or quantized.shape != x.shape
            or scales.shape != (x.shape[0], 1)
            or quantized.dtype != torch.int8 or scales.dtype != torch.float32
            or quantized.device != x.device or scales.device != x.device
            or not quantized.is_contiguous() or not scales.is_contiguous()
            or layer.gate_up_proj.weight.shape[1] != width):
        return None

    gathered = all_gather(pack_pair(pair), tp_size)
    if (gathered.dtype != torch.int8 or gathered.device != x.device
            or gathered.shape != (x.shape[0] * tp_size * (width + 4),)
            or not gathered.is_contiguous()):
        raise RuntimeError("K3 SP shared quantized all-gather layout changed")
    gathered_pair = unpack_pair(gathered, width, tp_size)
    # apply_int8_linear reads this argument's shape/dtype only when the
    # validated explicit pair is present. No BF16 gather or dequant is needed.
    shape_view = x[:1].expand(x.shape[0] * tp_size, -1)
    with fusion.source_scope(shape_view, gathered_pair):
        result = fusion.try_mlp(layer, shape_view)
    if result is None:
        # Communication already happened; never silently execute another AG.
        raise RuntimeError("K3 SP shared MLP admission changed after all-gather")
    return result
