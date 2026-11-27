# SPDX-License-Identifier: Apache-2.0
"""The PR output-buffer API over the deployed HCU FlashMLA wrapper.

UNTESTED ON DEVICE. The wheel returns (output, max_logits, lse) and has no
``out`` argument; preserve that ordering and honor the caller's buffer.
"""
from vllm_hcu.v1.attention.ops.flashmla import flash_mla_sparse_fwd as native_sparse_fwd


def flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v=512, attn_sink=None,
                         topk_length=None, *, out=None):
    output, max_logits, lse = native_sparse_fwd(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length)
    if out is not None:
        target = out[:output.shape[0], :output.shape[1], :output.shape[2]]
        if target.shape != output.shape or target.dtype != output.dtype or target.device != output.device:
            raise ValueError('HiSparse sparse-prefill output buffer geometry differs from the kernel output')
        target.copy_(output)
        output = target
    return output, max_logits, lse
