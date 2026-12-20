# SPDX-License-Identifier: Apache-2.0
"""Reuse iHC weights across tokens without changing Core's FP32 reduction tree."""

from functools import lru_cache

import torch
from vllm.models.hy_v4.amd import triton_ihc as core
from vllm.triton_utils import tl, triton

from ...environment import fp8_fusions_enabled
from ...hy4_constructor import bind_constructor


def _rows(tokens):
    # One row already fills the device for short decode. Use a smaller
    # tile for medium batches to retain enough independent programs.
    if not 96 <= tokens <= 8192:
        return 0
    if tokens < 768:
        return 2
    return 4 if tokens < 4096 else 8


@triton.jit
def _pre_rows(X, W, Partial, tokens, ROWS: tl.constexpr):
    split = tl.program_id(1)
    col = split * 1024 + tl.arange(0, 1024)
    channel = tl.arange(0, 4)
    index = channel[:, None] * 12288 + col[None, :]
    pre = tl.load(W + index)
    post = tl.load(W + 4 * 12288 + index)
    for row in tl.static_range(ROWS):
        token = tl.program_id(0) * ROWS + row
        x = tl.load(X + token * 12288 + col, mask=token < tokens, other=0.).to(tl.float32)
        part = Partial + (token * 12 + split) * 9
        tl.store(part, tl.sum(x * x, axis=0), mask=token < tokens)
        tl.store(part + 1 + channel, tl.sum(pre * x[None, :], axis=1), mask=token < tokens)
        tl.store(part + 5 + channel, tl.sum(post * x[None, :], axis=1), mask=token < tokens)


class _StageOne:
    """Substitute only the reviewed Core launch. Keep its layout and stage two."""

    def __getitem__(self, grid):
        def launch(x, weight, partial, *args, **kwargs):
            tokens = x.shape[0]
            rows = _rows(tokens)
            if (rows and grid == (tokens, 12) and not args
                    and partial.shape == (tokens, 12, 9) and partial.is_contiguous()
                    and partial.dtype == torch.float32 and kwargs == dict(
                        K_TOTAL=12288, HC_MULT=4, HC_POW2=4, NUM_SPLITS=12,
                        BLOCK_K=1024, PARTIAL_STRIDE=9, num_warps=8, enable_fp_fusion=False)):
                from . import wave30

                if rows and tokens >= 192 and wave30.supported(x, weight):
                    partial.copy_(wave30.operator(x, weight))
                    return
                return _pre_rows[(triton.cdiv(tokens, rows), 12)](
                    x, weight, partial, tokens, rows, num_warps=8, enable_fp_fusion=False,
                )
            return core._ihc_pre_stage1[grid](x, weight, partial, *args, **kwargs)

        return launch


@lru_cache(maxsize=1)
def _bound_pre():
    if "_ihc_pre_stage1" not in core.triton_ihc_pre.__code__.co_names:
        return core.triton_ihc_pre
    return bind_constructor(core.triton_ihc_pre, {"_ihc_pre_stage1": _StageOne()})


def select_pre(x):
    if (_rows(x.shape[0]) and x.is_cuda and x.dtype == torch.bfloat16
            and x.shape[1:] == (4, 3072) and fp8_fusions_enabled()):
        props = torch.cuda.get_device_properties(x.device)
        if (props.gcnArchName.split(":")[0], props.multi_processor_count) == ("gfx936", 80):
            return _bound_pre()
    return core.triton_ihc_pre
