# SPDX-License-Identifier: Apache-2.0
"""Native AITER W4A8 contract shared by CT and SlimQuant expert methods."""
from types import SimpleNamespace

import torch


def ct_to_aiter_packed(value):
    """Losslessly convert CT offset/low-even nibbles to HIPC signed/high-even."""
    if value.dtype != torch.uint8 or value.ndim != 3 or not value.is_contiguous():
        raise ValueError('AITER packing needs contiguous uint8 [experts, N, K/2]')
    return (((value << 4) | (value >> 4)) ^ 0x88).contiguous()


def vendor_api():
    from aiter.moe import (
        MoeQuantType, MoeSolutionType, aiter_moe, aiter_moe_shfl_weight,
        get_aiter_moe_config,
    )
    from hcu_adapter._base import Missing

    for value in (aiter_moe, aiter_moe_shfl_weight, get_aiter_moe_config):
        if isinstance(value, Missing) or not callable(value):
            raise RuntimeError('Requested AITER W4A8 native API is unavailable')
    return SimpleNamespace(execute=aiter_moe, prepare=aiter_moe_shfl_weight,
                           config=get_aiter_moe_config,
                           w4a8=MoeQuantType.W4A8, moe_c=MoeSolutionType.MOE_C)


class MissingShape(RuntimeError):
    """AITER reported no plan. Malformed plans and launch errors still propagate."""


def resolve_w4a8(query, tokens, experts, intermediate, hidden, topk, quant_type, solution,
                 allow_raw=False):
    ok, config = query(
        tokens, experts, 2 * intermediate, hidden, hidden, topk, 0, torch.bfloat16,
        quant_type, activation='silu', gated=True,
    )
    # Only standard TP can store the unshuffled signed-nibble layout. The
    # tiled loaders have a different ABI and require a shuffled solution.
    if ok and config.solution_type == 'triton' and not allow_raw:
        ok, config = query(
            tokens, experts, 2 * intermediate, hidden, hidden, topk, 0, torch.bfloat16,
            quant_type, activation='silu', gated=True, spec_sol_type=solution,
        )
    if (ok and allow_raw and config.solution_type == 'triton'
            and config.quant_type == quant_type and config.dtype == torch.bfloat16
            and config.need_shuffle is False and config.need_shuffle_scale is False):
        return config
    if (not ok or config.solution_type != solution or config.quant_type != quant_type
            or config.dtype != torch.bfloat16 or not config.need_shuffle
            or config.need_shuffle_scale):
        error = RuntimeError if ok else MissingShape
        layout = 'W4A8' if allow_raw else 'MOE_C W4A8'
        raise error(
            f'AITER {layout} configuration unavailable/incompatible: '
            f'M={tokens}, E={experts}, N={intermediate}, K={hidden}, topk={topk}')
    return config


def execute_w4a8(execute, plan_for, rejected, x, w1, w2, weights, ids, **kwargs):
    """Keep the prepared layout when a tuned prefill mode is absent in the binary.

    MOE_C can return a valid tuning row but reject its GEMM1 mode before
    launch. Only that synchronous rejection is safe to retry. Requery on
    smaller token slices, preserving expert IDs and Core's single reduction.
    """
    start, limit = 0, x.shape[0]
    parts = []
    while start < x.shape[0]:
        stop = min(start + limit, x.shape[0])
        rows = stop - start
        plan = plan_for(rows)
        mode = plan.config.get("MODE") if plan.solution_type == "moe_c" else None
        if mode is not None and mode in rejected and rows > 1:
            limit = rows // 2
            continue
        whole = start == 0 and stop == x.shape[0]
        try:
            if whole:
                return execute(x, w1, w2, weights, ids, moe_config=plan, **kwargs)
            part = execute(x[start:stop], w1, w2, weights[start:stop], ids[start:stop],
                           moe_config=plan, **kwargs)
        except RuntimeError as exc:
            if (rows <= 1 or mode is None or not kwargs["use_weight_shuffle"]
                    or str(exc).partition("\n")[0] != f"unsupported w4a8 GEMM1 prefill kernel mode: {mode}"
                    or torch.cuda.is_current_stream_capturing()):
                raise
            rejected.add(mode)
            limit = rows // 2
            continue
        parts.append(part)
        start = stop
    return torch.cat(parts)
