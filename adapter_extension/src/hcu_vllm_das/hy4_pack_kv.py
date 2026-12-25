# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl
from vllm.distributed import get_pcp_group
from vllm.logger import init_logger

logger = init_logger('vllm.' + __name__)


@triton.jit
def _write_kv(src, slots, cache):
    row = tl.program_id(0)
    slot = tl.load(slots + row)
    if slot >= 0:
        col = tl.arange(0, 1024)
        x = tl.load(src + row * 576 + col, col < 576, 0.)
        tl.store(cache + slot.to(tl.int64) * 576 + col, x, col < 576)


@triton.jit
def _write_kv_four_rows(src, slots, cache):
    rows = tl.program_id(0) * 4 + tl.arange(0, 4)
    slot = tl.load(slots + rows)
    dst = cache + slot.to(tl.int64) * 576
    inp = src + rows * 576
    latent = tl.arange(0, 512)
    rope = tl.arange(0, 64) + 512
    x = tl.load(inp[:, None] + latent[None, :])
    y = tl.load(inp[:, None] + rope[None, :])
    tl.store(dst[:, None] + latent[None, :], x, slot[:, None] >= 0)
    tl.store(dst[:, None] + rope[None, :], y, slot[:, None] >= 0)


def packed_attention(base):
    class PackedAttention(base):
        def update_kv_cache(self, kv_c_normed, k_pe, kv_cache, slot_mapping,
                            attn_metadata, kv_cache_dtype, k_scale):
            n = kv_c_normed.shape[0]
            if (self.use_pcp and self.hisparse_cache is None and n > 0
                    and getattr(attn_metadata, 'num_decode_tokens', None) == 0
                    and slot_mapping is not None and slot_mapping.ndim == 1
                    and slot_mapping.is_contiguous()
                    and slot_mapping.numel() >= n * get_pcp_group().world_size
                    and kv_c_normed.shape == (n, 512) and k_pe.shape == (n, 1, 64)
                    and kv_cache_dtype in ('auto', 'bfloat16')
                    and kv_cache.dtype == k_pe.dtype == kv_c_normed.dtype == torch.bfloat16
                    and kv_cache.is_contiguous() and kv_cache.shape[-1] == 576
                    and not torch.cuda.is_current_stream_capturing()):
                logger.info_once('HY4 PCP BF16 packed KV active')
                local = torch.cat((kv_c_normed, k_pe[:, 0]), dim=1)
                full = get_pcp_group().all_gather(local, dim=0)
                if full.shape[0] == 49152:
                    _write_kv_four_rows[(full.shape[0] // 4,)](
                        full, slot_mapping, kv_cache, num_warps=8)
                    logger.info_once('HY4 four-row KV write active')
                else:
                    _write_kv[(full.shape[0],)](full, slot_mapping, kv_cache, num_warps=2)
                return
            return super().update_kv_cache(kv_c_normed, k_pe, kv_cache, slot_mapping,
                                           attn_metadata, kv_cache_dtype, k_scale)

    return PackedAttention
