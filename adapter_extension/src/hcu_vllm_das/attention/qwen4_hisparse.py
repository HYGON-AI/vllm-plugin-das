# SPDX-License-Identifier: Apache-2.0
"""HiSparse operator binding and Qwen4 physical-row attention."""

import torch

from hcu_vllm_das.environment import optional_custom_ops_allowed


def select_hisparse_ops(device, capacity, topk, rows_per_request):
    """Bind the resolver and compact gather together, before graph capture."""
    from hcu_adapter.kernels import hisparse

    if not optional_custom_ops_allowed():
        hisparse.ensure_hisparse_ops()
        core = torch.ops._C_cache_ops
        return core.hisparse_resolve_residency, core.hisparse_gather_compact

    resolve = hisparse.select_hisparse_resolver(device, capacity, topk, rows_per_request)
    gather = torch.ops._C_cache_ops.hisparse_gather_compact
    # Only the Adapter's private resolver has validated and loaded the
    # companion library. Never import it just to replace a Core operation.
    if resolve is getattr(hisparse, "_private_resolve", None):
        private = getattr(torch.ops.hcu_hisparse, "hisparse_gather_compact", None)
        if callable(private):
            gather = private
    return resolve, gather


class QsaPhysicalReader:
    """Bind once per attention cache, outside capture.

    The resolver already includes page padding in physical row numbers.
    Address attention_cache with an identity table, never the request table.
    """

    def __init__(self, view, max_rows, kv_heads, kv_dtype):
        cache = view.attention_cache
        if kv_dtype not in ("fp8_e5m2", "fp8_e4m3"):
            raise ValueError("QSA physical reader needs an explicit FP8 format")
        if (kv_heads not in (1, 2) or cache.dtype != torch.uint8 or cache.ndim != 3
                or cache.shape[-1] != kv_heads * 512 or cache.stride(-1) != 1
                or cache.stride(1) != cache.shape[-1]
                or cache.stride(0) < cache.shape[1] * cache.shape[2]
                or cache.shape[1] != view.block_size or not cache.shape[0]
                or max_rows <= 0):
            raise ValueError("QSA requires packed [page, token, KV * 2 * 256] rows")
        if cache.shape[0] * cache.shape[1] > 2**31 - 1:
            raise ValueError("QSA physical rows must fit int32")
        self.k, self.v = cache.unflatten(-1, (kv_heads, 512)).chunk(2, -1)
        self.table = torch.arange(
            cache.shape[0], device=cache.device, dtype=torch.int32
        ).unsqueeze(0)
        self.requests = torch.zeros(max_rows, dtype=torch.int32, device=cache.device)
        self.kv_dtype = kv_dtype
        self.view = view

    def read(self, query, physical, out, k_scale, v_scale):
        from flash_attn import sparse_gqa_paged_attn_fp8_func

        n = query.shape[0]
        if (not 0 < n <= self.requests.numel() or physical.ndim != 2
                or physical.shape[0] != n or physical.dtype != torch.int32
                or physical.stride(-1) != 1 or query.shape[1:] != (8 * self.k.shape[2], 256)
                or query.dtype != torch.bfloat16 or out.shape != query.shape
                or out.dtype != query.dtype
                or not query.device == physical.device == out.device == self.k.device):
            raise ValueError("Invalid QSA physical decode batch")
        return sparse_gqa_paged_attn_fp8_func(
            query, self.k, self.v, physical, self.table, self.requests[:n],
            out=out, k_scale=k_scale, v_scale=v_scale, kv_cache_dtype=self.kv_dtype,
        )

    def decode(self, handle, query, logical, metadata, out, k_scale, v_scale):
        """One Core index-group leader per layer, including draft layers."""
        if (not handle.decode_batch or not handle.runtime.is_group_leader
                or handle.runtime.hot is not self.view
                or handle.host_block_table is None
                or metadata.block_size != self.view.block_size
                or logical.ndim != 2 or logical.shape[0] != query.shape[0]
                or not 0 < query.shape[0] <= self.requests.numel()):
            raise ValueError("HiSparse QSA requires the bound decode-only index group")
        # Core copies into a fixed row slice. A singleton would broadcast
        # request zero to every row before graph padding is masked.
        request_ids = getattr(metadata, "req_id_per_token", None)
        if (not isinstance(request_ids, torch.Tensor)
                or request_ids.shape != (query.shape[0],)
                or request_ids.device != logical.device
                or request_ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("req_id_per_token must contain one request ID per QSA row")
        physical = handle.resolve_residency(
            request_ids, handle.host_block_table, logical,
            block_size=metadata.block_size, num_valid_rows=metadata.query_start_loc[-1:],
            return_valid_counts=True,
        )[0]
        return self.read(query, physical, out, k_scale, v_scale)
