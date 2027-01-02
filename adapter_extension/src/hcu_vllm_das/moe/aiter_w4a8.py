# SPDX-License-Identifier: Apache-2.0
"""Native AITER W4A8 contract shared by CT and SlimQuant expert methods."""
import re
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
                 allow_raw=False, activation="silu"):
    ok, config = query(
        tokens, experts, 2 * intermediate, hidden, hidden, topk, 0, torch.bfloat16,
        quant_type, activation=activation, gated=True,
    )
    # Only standard TP can store the unshuffled signed-nibble layout. The
    # tiled loaders have a different ABI and require a shuffled solution.
    if ok and config.solution_type == 'triton' and not allow_raw:
        ok, config = query(
            tokens, experts, 2 * intermediate, hidden, hidden, topk, 0, torch.bfloat16,
            quant_type, activation=activation, gated=True, spec_sol_type=solution,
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


_PREFILL_REJECTION = re.compile(r"unsupported w4a8 GEMM1 prefill kernel mode: ([1-9][0-9]*)")


def execute_prepared_w4a8(execute, rejected, x, w1, w2, weights, ids, **kwargs):
    """The prepared API owns dispatch and does not expose its per-call plan."""
    prepared = kwargs["prepared"]
    if (prepared.layout != "marlin" or prepared.decision.family != "moe_c"
            or x.shape[0] <= 1):
        return execute(x, w1, w2, weights, ids, **kwargs)
    return execute_w4a8(execute, None, rejected, x, w1, w2, weights, ids, **kwargs)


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
        # CT exposes MODE. PreparedMoe resolves it inside AITER, so remember
        # only actual rejected row counts for this prepared weight pair.
        key = rows
        if plan_for is not None:
            plan = plan_for(rows)
            kwargs["moe_config"] = plan
            key = plan.config.get("MODE") if plan.solution_type == "moe_c" else None
        if key in rejected and rows > 1:
            limit = rows // 2
            continue
        whole = start == 0 and stop == x.shape[0]
        try:
            if whole:
                return execute(x, w1, w2, weights, ids, **kwargs)
            part = execute(x[start:stop], w1, w2, weights[start:stop], ids[start:stop],
                           **kwargs)
        except RuntimeError as exc:
            match = _PREFILL_REJECTION.fullmatch(str(exc).partition("\n")[0])
            if (rows <= 1 or not match
                    or (plan_for is not None and (
                        not kwargs["use_weight_shuffle"] or str(key) != match[1]))
                    or torch.cuda.is_current_stream_capturing()):
                raise
            rejected.add(key)
            limit = rows // 2
            continue
        parts.append(part)
        start = stop
    return torch.cat(parts)
