# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Coarse IndexPool mathematics, independent of cache allocation."""

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope
from vllm.triton_utils import tl, triton
from .runtime import is_hcu_platform

INDEX_DIM = 128
FP8_MAX = 448.0


def fwht_quantize(vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if vectors.ndim != 2 or vectors.shape[1] != INDEX_DIM:
        raise ValueError("IndexPool quantization requires [rows, 128] vectors")
    if vectors.is_cuda and vectors.dtype == torch.bfloat16 and is_hcu_platform():
        from .indexpool_triton import fwht_quantize_triton

        return fwht_quantize_triton(vectors)
    return _fwht_quantize_torch(vectors)


def _fwht_quantize_torch(vectors):
    """Unchanged arithmetic oracle, also used on CPU and non-HCU platforms."""
    x = vectors.float()
    stride = 1
    while stride < INDEX_DIM:
        pairs = x.reshape(-1, 2, stride)
        left, right = pairs[:, 0], pairs[:, 1]
        x = torch.stack((left + right, left - right), dim=1).reshape(vectors.shape)
        stride *= 2
    x = x * INDEX_DIM**-0.5
    scale = torch.exp2(
        torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-4) / FP8_MAX))
    )
    quant = (x / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return quant, scale


def gated_pool(values, gates, ape, norm_weight, eps):
    probabilities = (gates.float() + ape.float()).softmax(1)
    pooled = (values.float() * probabilities).sum(1)
    return F.rms_norm(pooled, (INDEX_DIM,), norm_weight.float(), eps)


def rotate_indexer(x, positions, rope_dim, parameters):
    if rope_dim == 0:
        return x
    if parameters.get("rope_type", "default") != "default":
        raise ValueError("Flash IndexPool currently requires default RoPE")
    theta = parameters.get("rope_theta", 10000.0)
    inverse = theta ** (
        -torch.arange(0, rope_dim, 2, device=x.device, dtype=torch.float32) / rope_dim
    )
    if positions.ndim == 1:
        frequency = positions.float()[:, None] * inverse
    else:
        section = parameters.get("mrope_section")
        if positions.shape[0] != 3 or section is None or sum(section) * 2 != rope_dim:
            raise ValueError("IndexPool requires valid three-axis MRoPE sections")
        planes = positions.float()[:, :, None] * inverse
        if parameters.get("mrope_interleaved", True):
            frequency = apply_interleaved_rope(planes, section)
        else:
            parts, offset = [], 0
            for axis, width in enumerate(section):
                parts.append(planes[axis, :, offset : offset + width])
                offset += width
            frequency = torch.cat(parts, -1)
    nope, pe = x.split((x.shape[-1] - rope_dim, rope_dim), dim=-1)
    pe = (
        pe.reshape(*pe.shape[:-1], rope_dim // 2, 2).transpose(-2, -1).reshape(pe.shape)
    )
    frequency = torch.cat((frequency, frequency), -1)
    if pe.ndim == 3:
        frequency = frequency[:, None]
    left, right = pe.float().chunk(2, dim=-1)
    rotated = (
        pe.float() * frequency.cos() + torch.cat((-right, left), -1) * frequency.sin()
    )
    return torch.cat((nope, rotated.to(x.dtype)), dim=-1)


def expand_groups(group_ids, positions, ratio, active=None):
    if (
        group_ids.is_cuda
        and is_hcu_platform()
        and group_ids.ndim == 2
        and positions.ndim == 1
        and positions.shape[0] == group_ids.shape[0]
        and positions.device == group_ids.device
        and group_ids.dtype in (torch.int32, torch.int64)
        and positions.dtype in (torch.int32, torch.int64)
        and (
            active is None
            or (
                active.shape == positions.shape
                and active.device == positions.device
                and active.dtype == torch.bool
            )
        )
        and isinstance(ratio, int)
        and ratio > 0
        and (group_ids.shape[1] + 1) * ratio <= 8192
    ):
        from .indexpool_triton import expand_groups_triton

        return expand_groups_triton(group_ids, positions, ratio, active)
    return _expand_groups_torch(group_ids, positions, ratio, active)


def _expand_groups_torch(group_ids, positions, ratio, active=None):
    offsets = torch.arange(ratio, device=group_ids.device)
    upper = positions // ratio
    live = positions >= 0
    if active is not None:
        live = live & active
    history = group_ids[..., None] * ratio + offsets
    valid = (group_ids >= 0) & (group_ids < upper[:, None]) & live[:, None]
    history = torch.where(valid[..., None], history, -1)
    tail = upper[:, None] * ratio + offsets
    tail = torch.where(live[:, None] & (tail <= positions[:, None]), tail, -1)
    candidates = torch.cat((history.flatten(1), tail), -1).int()
    valid = candidates >= 0
    destinations = torch.where(
        valid,
        valid.long().cumsum(-1) - 1,
        valid.sum(-1, keepdim=True) + (~valid).long().cumsum(-1) - 1,
    )
    return torch.empty_like(candidates).scatter(-1, destinations, candidates)


def unpruned_indices(positions, width, active=None):
    """All causal tokens, only when every completed group fits the budget."""
    columns = torch.arange(width, device=positions.device)
    live = positions >= 0
    if active is not None:
        live = live & active
    return torch.where(
        live[:, None] & (columns[None] <= positions[:, None]), columns, -1
    ).int()


def select_groups(logits, upper, budget):
    # Historical name: fp8_fusions_enabled is the registered default-on master
    # query only; no FP8-specific child flag controls this FP32 selection path.
    from hcu_vllm_das.environment import fp8_fusions_enabled

    if budget == 511 and logits.is_cuda and is_hcu_platform() and fp8_fusions_enabled():
        from hcu_vllm_das.adapter_api import optional_adapter_module
        from hcu_adapter._base import Missing

        provider = optional_adapter_module('hcu_adapter.kernels.indexer_topk_lightop')
        native = getattr(provider, 'select_indexpool_groups', None)
        if not isinstance(native, Missing) and callable(native):
            selected = native(logits, upper, budget)
            if selected is not None:
                return selected
    columns = torch.arange(logits.shape[1], device=logits.device)
    scores = logits.masked_fill(columns[None] >= upper[:, None], -torch.inf)
    count = min(budget, logits.shape[1])
    values, indices = scores.topk(count, dim=-1)
    sentinel = torch.iinfo(torch.int32).max
    indices = torch.where(values != -torch.inf, indices, sentinel).int()
    indices = indices.sort(dim=-1).values
    indices.masked_fill_(indices == sentinel, -1)
    return F.pad(indices, (0, budget - count), value=-1)


@triton.jit
def _write_pool_rows(
    Cache, Pages, Owner, Group, Live, Keys, Scales,
    n_pages, n_requests, n_columns,
    cache_stride, request_stride, column_stride,
    owner_stride, group_stride, live_stride, key_stride, key_col_stride, scale_stride,
    PAGE: tl.constexpr, WIDTH: tl.constexpr,
):
    i = tl.program_id(0)
    request = tl.load(Owner + i * owner_stride).to(tl.int64)
    logical = tl.load(Group + i * group_stride).to(tl.int64)
    live = tl.load(Live + i * live_stride)
    valid = live & (request >= 0) & (request < n_requests) & (logical >= 0)
    column = logical // PAGE
    valid = valid & (column < n_columns)
    page = tl.load(
        Pages + request * request_stride + column * column_stride,
        mask=valid, other=-1,
    ).to(tl.int64)
    if valid & (page >= 0) & (page < n_pages):
        # A page is laid out as all packed keys followed by all four-byte
        # scales. Cache views may have gaps between physical pages.
        start = page * cache_stride
        slot = logical % PAGE
        lanes = tl.arange(0, WIDTH)
        data = tl.load(Keys + i * key_stride + lanes * key_col_stride)
        tl.store(Cache + start + slot * WIDTH + lanes, data)
        bytes_ = tl.arange(0, 4)
        bits = tl.load(Scales + i * scale_stride).to(tl.uint32)
        byte_values = (bits >> (bytes_ * 8)).to(tl.uint8)
        tl.store(Cache + start + PAGE * WIDTH + slot * 4 + bytes_, byte_values)


def write_pool(cache, table, owners, groups, active, quant, scales):
    """Resolve one page per live group and copy both payloads without conversion."""
    if groups.numel() == 0:
        return
    # Preserve the FP32 or MX scale bit pattern, including strided views.
    scale_bits = scales.view(torch.int32).reshape(-1)
    _write_pool_rows[(groups.numel(),)](
        cache, table, owners, groups, active, quant.view(torch.uint8),
        scale_bits,
        cache.shape[0], table.shape[0], table.shape[1],
        cache.stride(0), table.stride(0), table.stride(1),
        owners.stride(0), groups.stride(0), active.stride(0),
        quant.stride(0), quant.stride(1), scale_bits.stride(0),
        PAGE=cache.shape[1], WIDTH=INDEX_DIM, num_warps=1,
    )
