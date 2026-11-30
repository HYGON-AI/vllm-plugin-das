# SPDX-License-Identifier: Apache-2.0
"""Channel-INT8 output projections for the optional V4.1 W4A8 export."""
from functools import lru_cache
from types import MethodType

import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)


@triton.jit
def _grouped_mm(X, W, XS, WS, Y, M, G: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    g = tl.program_id(2)
    k = tl.arange(0, BK)
    x = X + (m[:, None] * G + g) * K + k[None, :]
    w = W + (g * N + n[:, None]) * K + k[None, :]
    acc = tl.full((BM, BN), 0, tl.int32)
    for tile in range(tl.cdiv(K, BK)):
        valid = tile * BK + k < K
        a = tl.load(x, (m[:, None] < M) & valid[None, :], 0)
        b = tl.load(w, (n[:, None] < N) & valid[None, :], 0)
        acc += tl.dot(a, tl.trans(b))
        x += BK
        w += BK
    xs = tl.load(XS + m * G + g, m < M, 0)
    ws = tl.load(WS + g * N + n, n < N, 0)
    y = acc.to(tl.float32) * xs[:, None] * ws[None, :]
    tl.store(Y + (m[:, None] * G + g) * N + n[None, :], y,
             (m[:, None] < M) & (n[None, :] < N))


@lru_cache(maxsize=None)
def _is_gfx938(device):
    properties = torch.cuda.get_device_properties(device)
    return getattr(properties, "gcnArchName", "").split(":")[0] == "gfx938"


def grouped_projection(x, weight, scale):
    from lightop.quant import per_token_quant_int8

    rows, groups, width = x.shape
    rank = weight.shape[0] // groups
    result = x.new_empty((rows, groups, rank))
    if rows:
        codes, scales = per_token_quant_int8(x.reshape(rows * groups, width).contiguous())
        # A full 32K-token PCP8 prefill step supplies 4096 rows per rank.
        # Wider tiles reuse activations across more output channels on gfx938.
        if rows >= 512 and (groups, rank, width) == (8, 1024, 4096) and _is_gfx938(x.device):
            bm, bn, warps = 128, 256, 8
        else:
            bm, bn, warps = 32, 64, 4
        _grouped_mm[(triton.cdiv(rows, bm), triton.cdiv(rank, bn), groups)](
            codes, weight, scales, scale, result, rows, groups, width, rank, bm, bn, 64,
            num_warps=warps)
    return result


class _GroupedInt8Method(CompressedTensorsLinearMethod):
    def process_weights_after_loading(self, layer):
        # Grouped GEMM reads the original [group * rank, width] checkpoint order.
        if (layer.weight.dtype != torch.int8 or not layer.weight.is_contiguous()
                or layer.weight_scale.shape != (layer.weight.shape[0], 1)
                or not layer.weight_scale.is_contiguous()):
            raise ValueError("Invalid channel-INT8 WO-A weights or scales")


def _int8_o_proj(self, attn_out, positions):
    # The AMD attention backend has already applied inverse RoPE to these rows.
    rows = attn_out.shape[0]
    x = attn_out[:, :self.n_local_heads].reshape(rows, self.n_local_groups, self.wo_a.weight.shape[1])
    from ..dsa_prefill_pages import active_prefill_pages
    from ..adapter_api import optional_adapter_module

    pages = active_prefill_pages()
    z = None
    if pages is not None and pages.complete_prompts and pages.has_cached_prefix:
        kernel = optional_adapter_module('hcu_adapter.kernels.dsv41_grouped_int8')
        if kernel is not None:
            z = kernel.try_grouped_projection(x, self.wo_a.weight, self.wo_a.weight_scale)
    if z is None:
        z = grouped_projection(x, self.wo_a.weight, self.wo_a.weight_scale)
    return self._wo_b_after_wo_a(z.flatten(1))


def try_bind_grouped_wo_a(attn, quant_config):
    if not _is_gfx938(attn.wo_a.weight.device):
        return False
    # The grouped kernel consumes checkpoint order. Install its load method
    # together with its forward so the upstream CT transpose cannot intervene.
    attn.wo_a.quant_method = _GroupedInt8Method(quant_config)
    attn._o_proj = MethodType(_int8_o_proj, attn)
    return True
