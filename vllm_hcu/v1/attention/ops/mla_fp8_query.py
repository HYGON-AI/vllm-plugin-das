# SPDX-License-Identifier: Apache-2.0
"""Preserve the gfx938 CAT kernel's BF16-to-e4m3 query conversion."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _cast_cat_query_fp8(Q, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(Q + offsets, offsets < N, other=0).to(tl.float32)
    # CAT uses a nonsaturating round-to-nearest e4m3 conversion. This HCU
    # torch build saturates finite overflow in Tensor.to(fp8), so reproduce
    # CAT's NaN above the 464 midpoint explicitly, including +/-infinity.
    # The midpoint itself rounds to the even 448 representation.
    values = tl.where(tl.abs(values) > 464.0, float("nan"), values)
    tl.store(OUT + offsets, values.to(OUT.dtype.element_ty), offsets < N)


def cast_cat_query_fp8(query: torch.Tensor) -> torch.Tensor:
    """Cast Q exactly as CAT does; descale_q is applied by attention later.

    Do not divide by q_scale here: the existing CAT kernel directly casts
    its BF16 input and then applies descale_q to the attention computation.
    """
    if query.dtype != torch.bfloat16:
        raise TypeError("CAT query conversion requires BF16 input")
    query = query.contiguous()
    output = torch.empty(query.shape, device=query.device,
                         dtype=torch.float8_e4m3fn)
    if query.numel():
        _cast_cat_query_fp8[(triton.cdiv(query.numel(), 1024),)](
            query, output, query.numel(), BLOCK=1024, num_warps=4)
    return output
