# SPDX-License-Identifier: Apache-2.0
"""Scoped GLM5Next KPool4 bindings for the 1221 HCU image."""
from __future__ import annotations
import inspect
from functools import partial
from types import SimpleNamespace

import torch
from vllm.models.glm5next.amd import sparse_indexer as core
from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops


def specialize(fn, changes, **deps):
    # Compile a private binding only. Reject a different Core call surface.
    src = inspect.getsource(fn)
    env = dict(inspect.unwrap(fn).__globals__, **deps)
    for old, new in changes:
        if src.count(old) != 1:
            raise RuntimeError(f"Unexpected {fn.__name__} contract: {old}")
        src = src.replace(old, new)
    exec(compile(src, '<glm5next-normal-'+fn.__name__+'>', 'exec'), env)
    return env[fn.__name__]


pool = SimpleNamespace(**vars(core.kpool_ops))
for name in ('kpool_compress_and_write_cache','kpool_decode_update_and_maybe_write_cache_batched'):
    setattr(pool, name, specialize(getattr(pool,name), [('PRESHUFFLE=page_size > 1','PRESHUFFLE=False')]))
gather = partial(ops.cp_gather_indexer_k_quant_cache_triton, cache_layout='NORMAL')


_small_page = specialize(ops.rocm_fp8_paged_mqa_logits_triton,
                         [('BLOCK_KV = 64', 'BLOCK_KV = block_size')])


def paged(q, cache, weights, lengths, table, schedule, *, max_model_len):
    if cache.shape[1] not in (16,32) and cache.shape[1] % 64:
        raise ValueError(f"GLM5Next unsupported KPool cache {cache.shape}")
    fn = _small_page if cache.shape[1] in (16,32) else ops.rocm_fp8_paged_mqa_logits_triton
    return fn(q, cache, weights, lengths, table,
                                                max_model_len, cache_layout="NORMAL")


def prefill(q, kv, weights, start, end):
    from aiter.ops.triton.attention.fp8_mqa_logits import fp8_mqa_logits
    return fp8_mqa_logits(q, *kv, weights, start, end)


run = specialize(core.sparse_attn_indexer_kpool, [
    ("cp_gather_indexer_k_quant_cache_triton(\n","_normal_gather(\n"),
    ("logits = rocm_fp8_mqa_logits(", "logits = _hcu_prefill("),
    ("logits = rocm_fp8_paged_mqa_logits(", "logits = _normal_decode("),
], kpool_ops=pool, _normal_gather=gather,
   _normal_decode=paged, _hcu_prefill=prefill)


@core.eager_break_during_capture
def _normal_pooled(hidden_states, prefix, cache, q_quant, *args,
                   tail_kv_cache, tail_prefix, topk_backend):
    from .glm5next_kpool import _bind_metadata

    # Bind after entering the graph break so replay sees this batch's slots.
    bound, _ = _bind_metadata(
        inspect.unwrap(run), prefix, q_quant, tail_kv_cache, tail_prefix,
        normal_writer=pool.kpool_compress_and_write_cache)
    return bound(hidden_states, prefix, cache, q_quant, *args,
                 tail_kv_cache, tail_prefix, topk_backend)


def forward(self, hidden_states, q_quant, k, weights, gate_score, compress_ape, index_kpool, positions):
    if not isinstance(q_quant, torch.Tensor):
        raise TypeError("Expected FP8 index query")
    tail = self.tail_cache
    return _normal_pooled(
        hidden_states, self.k_cache.prefix, self.k_cache.kv_cache, q_quant, None,
        k, weights, self.quant_block_size, self.scale_fmt, self.topk_tokens, self.head_dim,
        self.max_pool_len, self.max_total_seq_len, self.topk_indices_buffer,
        self.skip_k_cache_insert, False, gate_score, compress_ape, index_kpool, positions,
        tail_kv_cache=tail.kv_cache if tail is not None else None,
        tail_prefix=tail.prefix if tail is not None else None,
        topk_backend=self.topk_backend,
    )
