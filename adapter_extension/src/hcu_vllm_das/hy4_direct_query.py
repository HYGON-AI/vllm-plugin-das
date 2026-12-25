# SPDX-License-Identifier: Apache-2.0
"""Project sparse BF16 queries directly into FlashMLA's concat workspace."""
import torch


def direct_attention(base):
    class DirectAttention(base):
        def forward_impl(self, q, kv_c_normed, k_pe, kv_cache, attn_metadata,
                         output, *args, **kwargs):
            n = q.shape[0]
            w_uk_t = getattr(self, 'W_UK_T', None)
            if (getattr(attn_metadata, 'hyv4_long_d576_prefill', False)
                    and not args and all(v is None for v in kwargs.values())
                    and self.use_pcp and self.impl.dcp_world_size == 1
                    and self.impl.is_sparse and not self._use_sparse_mha(attn_metadata)
                    and attn_metadata.num_decode_tokens == 0
                    and attn_metadata.num_actual_tokens == n
                    and self.q_pad_num_heads is None
                    and self.kv_cache_dtype in ('auto', 'bfloat16')
                    and q.dtype == output.dtype == kv_cache.dtype == torch.bfloat16
                    and q.shape == (n, 64, 256) and output.shape == (n, 16384)
                    and output.is_contiguous() and isinstance(w_uk_t, torch.Tensor)
                    and w_uk_t.dtype == q.dtype and w_uk_t.device == q.device
                    and w_uk_t.shape == (64, 192, 512)
                    and not torch.cuda.is_current_stream_capturing()):
                from vllm.v1.worker.workspace import current_workspace_manager
                scratch, *_ = current_workspace_manager().get_simultaneous(
                    *self.impl.workspace_specs)
                joined = scratch[:n]
                if (joined.shape == (n, 64, 576) and joined.is_contiguous()
                        and joined.dtype == q.dtype):
                    torch.bmm(q[:, :, :192].transpose(0, 1), w_uk_t,
                              out=joined[:, :, :512].transpose(0, 1))
                    joined[:, :, 512:].copy_(q[:, :, 192:])
                    result, _ = self.impl.forward_mqa(joined, kv_cache, attn_metadata, self)
                    self._v_up_proj(result, out=output)
                    return output
            return super().forward_impl(q, kv_c_normed, k_pe, kv_cache,
                                        attn_metadata, output, *args, **kwargs)

    return DirectAttention
