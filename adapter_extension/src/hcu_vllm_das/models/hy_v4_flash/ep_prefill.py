# SPDX-License-Identifier: Apache-2.0
"""TP4 decode and TP4/EP4 prefill with AITER W4A8 GEMMs and shared token routing."""
from importlib import import_module
from inspect import signature
from functools import partial

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


def resolve_prefill():
    from hcu_adapter._base import Missing

    try:
        moe = import_module("aiter.fused_moe_c")
    except ImportError:
        return None
    for name in (
        "try_get_optimal_moe_config_marlin", "invoke_fused_moe_kernel_marlin",
        "moe_align_block_size", "triton_moe_sum", "per_token_quant_int8",
        "_validate_prequant_marlin_activation",
    ):
        op = getattr(moe, name, None)
        if isinstance(op, Missing) or not callable(op):
            return None
    try:
        signature(moe.invoke_fused_moe_kernel_marlin).bind(
            *([None] * 15), **_GEMM_ARGS, is_bottom=False, selected_m_key=None,
        )
        signature(moe.try_get_optimal_moe_config_marlin).bind(
            *([None] * 5), is_bottom=False, use_moe_wna16_cuda=True, indtype=None,
        )
        signature(moe.moe_align_block_size).bind(None, None, None, None)
        signature(moe.per_token_quant_int8).bind(None)
        signature(moe.triton_moe_sum).bind(
            None, None, None, topk_ids=None, num_experts=512, expert_mask=None,
        )
    except (TypeError, ValueError):
        return None
    return partial(_run, moe)


_GEMM_ARGS = dict(
    compute_type=tl.bfloat16, use_fp8_w8a8=False, use_int8_w8a8=False,
    use_int8_w4a8=True, use_fp4_w4a8=False, use_int8_w8a16=False,
    use_int4_w4a16=False, use_fp4_w4a16=False, use_int4_w4a16_base=False, use_w16a16=False,
)


@triton.jit
def _local_act_quant(X, Ids, Out, Scale, FIRST: tl.constexpr, LIMIT: tl.constexpr,
                     HIP_SCALE: tl.constexpr):
    row = tl.program_id(0)
    # TP4 owns a slice of every expert. Eliminate the ID load and branch.
    if FIRST is None:
        remote = False
    else:
        expert = tl.load(Ids + row)
        remote = (expert < FIRST) | (expert >= FIRST + 128)
    cols = tl.arange(0, 512)
    valid = cols < 384
    dst = Out + row * 384 + cols
    if remote:
        # Do not expose old Graph payloads or read invalid, non-local FFN rows.
        y = tl.full((512,), 0., tl.float32)
    else:
        src = X + row * 768 + cols
        gate = tl.load(src, mask=valid, other=0.0).to(tl.float32)
        up = tl.load(src + 384, mask=valid, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, LIMIT)
        up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
        y = (gate * (1.0 / (1.0 + tl.exp(-gate)))) * up
        # The existing clamped activation writes BF16 before the INT8 kernel.
        y = y.to(tl.bfloat16).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(y), axis=0), 1.0e-10)
    tl.store(dst, libdevice.nearbyint(y * (127.0 / peak)).to(tl.int8), mask=valid)
    # HIP multiplies by an already rounded reciprocal. The Triton fallback
    # divides instead. Matching the two rounding paths matters for the down GEMM.
    if HIP_SCALE:
        tl.store(Scale + row, peak * (1.0 / 127.0))
    else:
        tl.store(Scale + row, peak / 127.0)


@triton.jit
def _gate_slice(ptr,LIMIT:tl.constexpr):
    g=tl.load(ptr).to(tl.float32)
    u=tl.load(ptr+384).to(tl.float32)
    g=tl.minimum(g,LIMIT)
    u=tl.minimum(tl.maximum(u,-LIMIT),LIMIT)
    y=(g*(1.0/(1.0+tl.exp(-g))))*u
    return y.to(tl.bfloat16).to(tl.float32)

@triton.jit
def _tp4_act_quant(X,Out,S,LIMIT:tl.constexpr,HIP:tl.constexpr,R:tl.constexpr):
    rows=tl.program_id(0)*R+tl.arange(0,R)
    cols=tl.arange(0,128)
    src=X+rows[:,None]*768+cols[None,:]
    y0=_gate_slice(src,LIMIT)
    y1=_gate_slice(src+128,LIMIT)
    y2=_gate_slice(src+256,LIMIT)
    peak=tl.maximum(tl.max(tl.maximum(tl.abs(y0),tl.maximum(tl.abs(y1),tl.abs(y2))),axis=1),1.0e-10)
    dst=Out+rows[:,None]*384+cols[None,:]
    scale=(127.0/peak)[:,None]
    tl.store(dst,libdevice.nearbyint(y0*scale).to(tl.int8))
    tl.store(dst+128,libdevice.nearbyint(y1*scale).to(tl.int8))
    tl.store(dst+256,libdevice.nearbyint(y2*scale).to(tl.int8))
    if HIP:
        tl.store(S+rows,peak*(1.0/127.0))
    else:
        tl.store(S+rows,peak/127.0)

def _activate(gate, ids, mid, scales, first, limit):
    # _prefill_geometry and process_weights_after_loading already qualify
    # TP4, gfx936, BF16, 16 experts per token and clamped SiLU.
    tokens = gate.shape[0]
    hip_scale = mid.numel() < 25_000_000
    if first is None and 96 <= tokens <= 8192:
        # Every token has 16 rows, so there are no incomplete 8-row groups.
        _tp4_act_quant[(tokens * 2,)](
            gate, mid, scales, limit, hip_scale, 8, num_warps=4,
        )
        return
    _local_act_quant[(tokens * 16,)](
        gate, ids, mid, scales, first, limit, HIP_SCALE=hip_scale, num_warps=2,
    )


def _gemm(moe, a, b, out, a_scale, b_scale, weights, ids, routing, config, down):
    moe.invoke_fused_moe_kernel_marlin(
        a, b, out, a_scale, b_scale, None, weights, ids, *routing, down, 16,
        int(config["MODE"]), config, **_GEMM_ARGS, is_bottom=down,
        selected_m_key=config.get("selected_m_key"),
    )


def _known_pair(up, down, key, mode):
    return (up.get("selected_m_key") == down.get("selected_m_key") == key
            and up.get("MODE") == mode and down.get("MODE") == 21201101
            and up.get("BLOCK_SIZE_M") == down.get("BLOCK_SIZE_M") and up.get("BLOCK_SIZE_M", 0) > 0)


def _run(moe, method, layer, x, weights, ids):
    tokens = x.shape[0]
    method._config_for_tokens(tokens)
    w1, w2 = method._native_weights
    ep = method._expert_parallel
    if not ep:
        w1, w2 = (w1,), (w2,)

    def config(down, rows=tokens):
        return moe.try_get_optimal_moe_config_marlin(
            w1[0].shape, w2[0].shape, 16, "int8_w4a8", rows, is_bottom=down,
            use_moe_wna16_cuda=True, indtype=str(torch.bfloat16),
        )

    up, down = config(False), config(True)
    if (not ep and tokens in (96, 144, 168, 192)
            and _known_pair(up, down, 128, 11001104)):
        # Query AITER for the qualified up mode only. Do not rewrite
        # the global tuning table or alter the real number of tokens.
        trial = config(False, 256), config(True, 256)
        if _known_pair(*trial, 256, 11201101):
            up, down = trial
    if up["BLOCK_SIZE_M"] != down["BLOCK_SIZE_M"]:
        return None
    mapping = layer.expert_map if ep else None
    routing = moe.moe_align_block_size(ids, up["BLOCK_SIZE_M"], 512, mapping)
    local = (mapping >= 0).to(torch.int32) if ep else None
    first = method.moe.ep_rank * 128 if ep else None
    q, scale = moe.per_token_quant_int8(x)
    # The down projection can reuse the gate buffer after the activation.
    scratch = x.new_empty((tokens, 16, 1536))
    gate = scratch.view(-1)[:tokens * 16 * 768].view(tokens, 16, 768)
    mid = torch.empty((tokens * 16, 384), dtype=torch.int8, device=x.device)
    ms = torch.empty((tokens * 16, 1), dtype=torch.float32, device=x.device)
    part = torch.empty_like(x)
    scales = layer.w13_weight_scale.view(method._partitions, method._experts, -1, 1)
    acc = None
    for i in range(method._partitions):
        _gemm(moe, q, w1[i], gate, scale, scales[i], weights, ids, routing, up, False)
        _activate(gate, ids, mid, ms, first, method._limit)
        _gemm(moe, mid, w2[i], scratch, ms, layer.w2_weight_scale, weights, ids, routing, down, True)
        moe.triton_moe_sum(scratch, part, 1., topk_ids=ids, num_experts=512, expert_mask=local)
        if not ep:
            return part
        if acc is None:
            acc = part.float()
        else:
            acc.add_(part)
    return acc.to(x.dtype)
