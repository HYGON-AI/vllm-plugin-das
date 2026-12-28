"""Compare the measured 8 x 1024 convolution on one idle gfx936 device."""
from types import SimpleNamespace

import torch

from hcu_vllm_das.lab28_bounded import run
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    NULL_BLOCK_ID,
    causal_conv1d_fn,
)
from vllm.third_party.flash_linear_attention.ops import fused_post_conv_prep


def rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


@torch.inference_mode()
def check(n, resume, shuffled):
    data = rand(n + 24, 12288)[:, :8192]
    ids = torch.arange(16, n + 16, dtype=torch.long, device="cuda")
    if shuffled:
        ids = ids[torch.randperm(n, device="cuda")]
    w = rand(8192, 4)
    original = rand(8, 6, 8192).transpose(1, 2)
    a, b = rand(n, 32), rand(n, 32)
    al, db = rand(32).float(), rand(32).float()
    slot = torch.tensor([3], device="cuda", dtype=torch.int32)
    loc = torch.tensor([0, n], device="cuda", dtype=torch.int32)
    init = torch.tensor([resume], device="cuda", dtype=torch.bool)
    ptr = torch.zeros(n // 8, device="cuda", dtype=torch.int32)
    offset = torch.arange(n // 8, device="cuda", dtype=torch.int32)
    meta = SimpleNamespace(
        nums_dict={8: dict(tot=n // 8, mlist=None, mlist_len=n // 8,
                           offsetlist=None, batch_ptr=ptr, token_chunk_offset_ptr=offset)},
        batch_ptr=ptr, token_chunk_offset_ptr=offset,
    )
    ref_state = original.clone()
    new_state = original.clone()
    y = causal_conv1d_fn(
        data.index_select(0, ids).T, w, None, ref_state, loc, slot, init, metadata=meta
    )
    ref = fused_post_conv_prep(y.T, a, b, al, db, 16, 128, 128)
    actual = run(data, ids, w, new_state, slot, init, NULL_BLOCK_ID, a, b, al, db, 8, 1024, 2)
    for left, right in zip(ref, actual, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    torch.testing.assert_close(ref_state.view(torch.int16), new_state.view(torch.int16),
                               rtol=0, atol=0)


if __name__ == "__main__":
    torch.manual_seed(23)
    for rows in (2048, 8192, 15232, 16384):
        for resume in (False, True):
            for shuffled in (False, True):
                check(rows, resume, shuffled)
    print("16 convolution cases passed")
