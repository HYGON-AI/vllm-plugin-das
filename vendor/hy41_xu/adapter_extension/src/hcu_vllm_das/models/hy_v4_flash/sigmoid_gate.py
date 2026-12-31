# SPDX-License-Identifier: Apache-2.0
"""Stable single-group sigmoid top-16 for the admitted Flash HCU route."""

from triton.language.extra import libdevice

from vllm.triton_utils import tl, triton


@triton.jit
def _flash_sigmoid_gate(Logits, Bias, Weights, Indices, SCALE: tl.constexpr,
                        PRECOMPUTED: tl.constexpr = False):
    row = tl.program_id(0)
    expert = tl.arange(0, 512)
    raw = tl.load(Logits + row * 512 + expert)
    if PRECOMPUTED:
        sigmoid = raw
    else:
        sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-raw))
    selection = sigmoid + tl.load(Bias + expert)
    selection = tl.where(selection == 0.0, 0.0, selection)
    bits = selection.to(tl.uint32, bitcast=True)
    ordered = bits ^ tl.where((bits & 0x80000000) != 0, 0xffffffff, 0x80000000)
    ordered = tl.where(selection != selection, 0xffffffff, ordered).to(tl.uint32)
    # Ordered score bits plus inverse expert ID preserve stable descending
    # argsort, including ties. SGLang gate_topk uses the same key strategy.
    key = (ordered.to(tl.uint64) << 16) | (512 - expert).to(tl.uint64)
    selected = tl.sort(tl.topk(key, 16, dim=0), dim=0, descending=True)
    ids = 512 - (selected & 0xffff).to(tl.int32)
    scores = tl.gather(sigmoid, ids, axis=0)
    # Preserve the native AITER gate's FP32 accumulation order.
    denominator = tl.full((1,), 0.0, tl.float32)
    for index in tl.static_range(16):
        denominator += tl.gather(scores, tl.full((1,), index, tl.int32), axis=0)
    weights = tl.div_rn(scores, denominator) * SCALE
    slot = tl.arange(0, 16)
    tl.store(Indices + row * 16 + slot, ids)
    tl.store(Weights + row * 16 + slot, weights)


def flash_sigmoid_gate(logits, bias, weights, indices, scale, *, precomputed=False):
    _flash_sigmoid_gate[(logits.shape[0],)](
        logits, bias, weights, indices, scale, precomputed,
        num_warps=4, enable_fp_fusion=False,
    )
