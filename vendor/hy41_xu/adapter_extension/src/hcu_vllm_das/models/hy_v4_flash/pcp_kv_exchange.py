# SPDX-License-Identifier: Apache-2.0
"""P16-only candidate: exchange the native cache representation once per layer.

Core 0.33 gathers 512 and 64 BF16 columns separately, then encodes every
rank's rows locally. The same row-wise native writer can encode before the
gather. The cache keeps its original interleaved page strides, scales and
BF16 RoPE. Never compress an already quantized cache a second time.
"""
import os
from types import MethodType

import torch

from .fp8_ds_mla_cache import _scatter_656, _validate_inputs


def write_packed(write, gather, latent, rope, cache, slots, scale):
    """Input rows are PCP-padded identically on all ranks, including idle ranks."""
    n = latent.shape[0]
    if not (n > 0 and slots.ndim == 1 and slots.numel() >= 16*n
            and cache.shape[1:] == (64, 656) and cache.shape[0] > 0
            and cache.stride(1) == 656 and cache.stride(0) % (64*656) == 0
            and rope.shape[0] == n):
        raise ValueError("unexpected PCP16 MLA page, slot mapping or rank size")
    _validate_inputs(latent, rope, cache, slots[:n])
    scratch = cache.new_empty(((n+63)//64, 64, 656))
    ids = torch.arange(n, device=cache.device, dtype=torch.int64)
    write(latent.contiguous(), rope.contiguous(), scratch, ids, "fp8_ds_mla", scale, False)
    rows = gather(scratch.view(-1, 656)[:n], dim=0)
    if (rows.shape != (16*n, 656) or not rows.is_contiguous()
            or rows.device != cache.device or rows.dtype != torch.uint8):
        raise ValueError("unexpected packed all-gather result")
    _scatter_656[(16*n,)](
        rows, slots, cache, 64, cache.stride(0), cache.stride(1),
        cache.shape[0]*64, 1024, num_warps=4,
    )


def _update(self, kv_c_normed, k_pe, kv_cache, slot_mapping,
            attn_metadata, kv_cache_dtype, k_scale):
    # Preserve Core behavior for profile runs and dummy, empty or local-only
    # cache mappings. Only use this for the PCP-sharded branch, never DCP.
    if (slot_mapping is None or attn_metadata is None
            or attn_metadata.num_decode_tokens is None
            or kv_c_normed.shape[0] == 0 or slot_mapping.shape[0] <= kv_c_normed.shape[0]
            or kv_cache.numel() == 0):
        return type(self).update_kv_cache(
            self, kv_c_normed, k_pe, kv_cache, slot_mapping, attn_metadata, kv_cache_dtype, k_scale
        )
    from vllm.distributed import get_pcp_group

    group = get_pcp_group()
    if (group.world_size != 16 or self.hisparse_cache is not None
            or not self.use_pcp or not self.pcp_shard_decode_requests
            or kv_cache_dtype != "fp8_ds_mla"):
        raise RuntimeError("packed cache path requires replicated PCP16 DS MLA cache")
    write_packed(self.impl.do_kv_cache_update, group.all_gather, kv_c_normed, k_pe,
                 kv_cache, slot_mapping, k_scale)
    if not self._hcu_packed_cache_logged:
        print(f'HY4 P packed KV pid={os.getpid()} layer={self.layer_name} rows={kv_c_normed.shape[0]}',
              flush=True)
        self._hcu_packed_cache_logged = True


def install(layer, cfg):
    from .supernode16 import enabled
    p = cfg.parallel_config
    if not (enabled(cfg) and p.prefill_context_parallel_size == 16
            and p.tensor_parallel_size == p.decode_context_parallel_size == 1
            and p.pipeline_parallel_size == p.data_parallel_size == 1 and p.enable_expert_parallel
            and cfg.speculative_config is None and cfg.use_v2_model_runner
            and getattr(cfg.kv_transfer_config, "kv_role", None) == "kv_producer"
            and cfg.cache_config.cache_dtype == "fp8_ds_mla"
            and cfg.attention_config.hisparse_config is None
            and torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0] == "gfx938"
            and "update_kv_cache" not in vars(layer)
            and layer.use_pcp and layer.pcp_shard_decode_requests):
        raise RuntimeError("unsupported configuration for P16 packed KV exchange")
    layer._hcu_packed_cache_logged = False
    layer.update_kv_cache = MethodType(_update, layer)
