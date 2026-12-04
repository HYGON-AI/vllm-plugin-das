# SPDX-License-Identifier: Apache-2.0
"""Optional FlashMLA prefill for GLM-5.3 on ROCm gfx938."""

import os

import torch
import triton
import triton.language as tl

from flash_mla import flash_mla_sparse_fwd
from vllm.v1.attention.backends.mla.rocm_aiter_mla import AiterMLAHelper
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import ROCMAiterMLASparseImpl


@triton.jit
def _expand_indices(indices, indptr, dense, lengths, width: tl.constexpr,
                    tile: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * tile + tl.arange(0, tile)
    lo = tl.load(indptr + row)
    hi = tl.load(indptr + row + 1)
    size = tl.minimum(hi - lo, width)
    slots = tl.load(indices + lo + col, mask=col < size, other=-1)
    tl.store(dense + row * width + col, slots, mask=col < width)
    if tl.program_id(1) == 0:
        tl.store(lengths + row, size)


def flashmla_prefill(q, kv, ragged, indptr, width, scale, sink):
    rows = q.shape[0]
    dense = torch.empty((rows, 1, width), dtype=torch.int32, device=q.device)
    lengths = torch.empty((rows,), dtype=torch.int32, device=q.device)
    _expand_indices[(rows, triton.cdiv(width, 256))](
        ragged, indptr, dense, lengths, width, 256,
    )
    output, _, _ = flash_mla_sparse_fwd(q, kv, dense, scale, 512, sink, lengths)
    return output


class Glm53FlashMLAPrefill(ROCMAiterMLASparseImpl):
    def _forward_mla(self, layer, q, cache, metadata):
        if not self._use_flashmla(q, cache, metadata):
            return super()._forward_mla(layer, q, cache, metadata)
        compare = os.environ.get("GLM53_FLASHMLA_COMPARE") == "1"
        if compare and torch.cuda.is_current_stream_capturing():
            return super()._forward_mla(layer, q, cache, metadata)
        sink = self.sinks
        if sink is not None:
            sink = AiterMLAHelper.get_mla_padded_q(
                self.num_heads, sink.reshape(1, self.num_heads, 1), q.shape[1],
            ).reshape(-1).contiguous()
        output = flashmla_prefill(
            q, cache.view(-1, 1, 512), metadata.paged_kv_indices,
            metadata.paged_kv_indptr, metadata.topk_tokens, self.scale, sink,
        )
        result = AiterMLAHelper.get_mla_unpadded_o(self.num_heads, output)
        if compare:
            reference, lse = super()._forward_mla(layer, q, cache, metadata)
            if (not getattr(self, "_glm53_flashmla_compared", False)
                    and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0)):
                delta = result.float() - reference.float()
                nrmse = (delta.norm() / reference.float().norm().clamp_min(1e-12)).item()
                print("GLM53 FlashMLA layer comparison", getattr(layer, "prefix", None),
                      tuple(q.shape), q.stride(), cache.stride(), nrmse, delta.abs().amax().item(),
                      flush=True)
                self._glm53_flashmla_compared = True
            return reference, lse
        return result, None

    def _use_flashmla(self, q, cache, metadata):
        if q.ndim != 3:
            return False
        heads = q.shape[1]
        return (
            self.dcp_world_size == 1
            and (self.pcp_world_size, heads) in ((1, 16), (8, 64))
            and metadata.num_prefills > 0
            and metadata.num_decode_tokens == 0
            and metadata.topk_tokens == 2048
            and metadata.attn_out_dtype == torch.bfloat16
            and self.kv_lora_rank == 512
            and self.qk_rope_head_dim == 0
            and q.shape[0] >= 512 and q.shape[2] == 512
            and cache.shape[-1] == 512
            and q.dtype == cache.dtype == torch.bfloat16
            and q.stride(-1) == cache.stride(-1) == 1
            and metadata.paged_kv_indices.is_contiguous()
            and metadata.paged_kv_indptr.is_contiguous()
            and metadata.paged_kv_indptr.numel() == q.shape[0] + 1
        )
