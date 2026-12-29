# SPDX-License-Identifier: Apache-2.0
"""Optional PCP4 pure-prefill sharing of complete *physical* DSA KV pages.

This path shares no state between steps or layers. Each layer still gathers
its own BF16 values, using one plan per freshly constructed FP8 metadata.
Only identical physical prefixes of complete 256-row pages qualify. The
final partial page remains separate for each sequence. First use per process
and bucket replays stock Core and requires exact output agreement.
"""
import hashlib
import os
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch

FLAG = 'HCU_HY4_FLASH_DSA_SHARED_PREFIX'
_SEEN = set()
_REMAP = '37ac8964d9133f9c0a69659aa0838f653f4d804dd9d1d77feb239e5298bda231'


def build_arrays(table, lengths, starts, request_ids, chunks, capacity, num_pages):
    """Create native gather tables and fast logical-row remap. CPU only."""
    block = 256
    if table.ndim != 2 or request_ids.ndim != 1 or not len(request_ids):
        return None
    n, width = table.shape
    if (not 2 <= n <= 32 or not 1 <= width <= 8192 or lengths.shape != (n,)
            or starts.shape != (n,) or not chunks
            or any(x.dtype != np.int32 for x in (table, lengths, starts, request_ids))
            or np.any(lengths <= 0) or np.any(lengths > width * block)
            or np.any(request_ids < 0) or np.any(request_ids >= n)
            or np.any(request_ids[1:] < request_ids[:-1])
            or np.any(np.bincount(request_ids, minlength=n) == 0)):
        return None
    # Validate the original workspace layout, including chunk-local resets.
    prev = end = 0
    for lo, hi, qlo, qhi, count in chunks:
        if not (lo == prev < hi <= n and qlo == end < qhi <= len(request_ids)
                and request_ids[qlo] == lo and request_ids[qhi - 1] == hi - 1
                and starts[lo] == 0 and count == int(lengths[lo:hi].sum())
                and np.array_equal(starts[lo + 1:hi], np.cumsum(lengths[lo:hi - 1]))):
            return None
        prev, end = hi, qhi
    if prev != n or end != len(request_ids):
        return None
    cols = np.arange(width, dtype=np.int32)
    live = cols[None, :] * block < lengths[:, None]
    # Null blocks and host slot encodings are unsupported.
    if np.any(live & ((table <= 0) | (table >= num_pages))):
        return None
    # Keep one or more tail rows for each request. Stop at first divergence.
    limit = (int(lengths.min()) - 1) // block
    mismatch = np.flatnonzero(np.any(table[:, :limit] != table[:1, :limit], axis=0))
    pages = int(mismatch[0]) if len(mismatch) else limit
    prefix = pages * block
    offsets = np.cumsum(lengths - prefix, dtype=np.int32)
    packed = prefix + int(offsets[-1])
    # Demand at least 25% savings before paying for the new mapping.
    if (pages == 0 or packed > min(655360, capacity)
            or packed * 4 > int(lengths.sum()) * 3):
        return None
    gather = np.full((n + 1, width), table[0, 0], dtype=np.int32)
    gather[0, :pages] = table[0, :pages]
    gather[1:, :width - pages] = np.where(
        live[:, pages:], table[:, pages:], table[:, pages:pages + 1])
    bases = np.zeros(n + 1, dtype=np.int32)
    bases[1] = prefix
    bases[2:] = prefix + offsets[:-1]
    # Core BLOCK_STRIDE_ROWS=1 interprets entries as physical *row* origins,
    # even when compacted private tails have non-page-aligned starts.
    virtual = np.tile(cols * block, (n, 1))
    virtual[:, pages:] += bases[1:, None] - prefix
    virtual[~live] = 0
    return packed, gather, bases, virtual


@lru_cache(maxsize=1)
def _remap():
    from vllm.v1.attention.backends.mla import sparse_utils
    if hashlib.sha256(Path(sparse_utils.__file__).read_bytes()).hexdigest() != _REMAP:
        raise RuntimeError('DSA shared prefix requires the reviewed Core remap')
    return sparse_utils.triton_convert_req_index_to_global_index


def prepare(builder, meta):
    """Queue one small async metadata snapshot before the first attention op."""
    extra = getattr(meta, 'fp8_extra_metadata', None)
    pf = getattr(extra, 'prefill', None)
    if (pf is None or getattr(builder, '_window_owned_kv', True)
            or not builder._hcu_pcp_bf16_prefill or builder.pcp_dcp_kv_gather
            or builder.use_hisparse or extra.num_decodes or extra.num_decode_tokens
            or meta.block_size != 256 or meta.num_actual_tokens != extra.num_prefill_tokens
            or not 1024 <= meta.num_actual_tokens <= 10240
            or not 1 <= len(pf.chunks) <= 8 or torch.cuda.is_current_stream_capturing()):
        return
    _remap()
    ids = pf.request_ids
    chunks = pf.chunks
    starts = pf.workspace_starts
    if (not ids.is_cuda or not ids.is_contiguous() or ids.shape != (meta.num_actual_tokens,)
            or starts.ndim != 1 or not 2 <= len(starts) <= 32
            or chunks[0].block_table.ndim != 2):
        return
    width = chunks[0].block_table.shape[1]
    if not 1 <= width <= 8192:
        return
    layout = []
    fields = [ids, starts]
    for c in chunks:
        if (c.seq_lens is None or c.seq_lens.ndim != 1
                or c.block_table.shape != (len(c.seq_lens), width)
                or c.tokens_slice.step not in (None, 1) or c.tokens_slice.start is None
                or c.tokens_slice.stop is None or c.req_start_idx is None):
            return
        lo = int(c.req_start_idx)
        hi = lo + len(c.seq_lens)
        if (not 0 <= lo < hi <= len(starts)
                or c.workspace_starts.shape != (hi-lo,)
                or c.workspace_starts.stride() != starts.stride()
                or c.workspace_starts.data_ptr() != starts[lo:hi].data_ptr()):
            return
        layout.append((lo, hi, c.tokens_slice.start, c.tokens_slice.stop,
                       int(c.chunk_tot_seqlen)))
        fields.append(c.seq_lens)
    fields.extend(c.block_table.flatten() for c in chunks)
    if (sum(len(c.seq_lens) for c in chunks) != len(starts)
            or any(x.dtype != torch.int32 or x.device != ids.device for x in fields)):
        return
    flat = torch.cat(fields)
    cpu = torch.empty_like(flat, device='cpu', pin_memory=True)
    cpu.copy_(flat, non_blocking=True)
    done = torch.cuda.Event()
    done.record(torch.cuda.current_stream(ids.device))
    # No global pointer cache. Core creates a fresh extra object each build.
    extra._hy4_shared = (cpu, done, layout, width, len(starts))


def _plan(extra, q, limit, num_pages):
    state = extra._hy4_shared
    if state is None or len(state) == 4:
        return state
    cpu, done, layout, width, n = state
    # Timings are emitted only during the separate profile replay.
    if os.path.isfile(os.path.join(os.environ["HY4_FRESH_CACHE"],"trace_slots.enabled")):
        import time
        begin=time.perf_counter_ns()
        done.synchronize()
        print("DSA_BARRIER71 pid=%d rows=%d wait_us=%d" %
              (os.getpid(), len(q), (time.perf_counter_ns()-begin)//1000),flush=True)
    else:
        done.synchronize()
    data = cpu.numpy()
    ids, starts, lengths, table = np.split(data, [len(q), len(q) + n, len(q) + 2 * n])
    arrays = build_arrays(table.reshape(n, width), lengths, starts, ids,
                          layout, limit, num_pages)
    if arrays is None:
        extra._hy4_shared = None
        if 'skip' not in _SEEN:
            print('HY4_DSA_SHARED skipped pid=%d request_rows=%d q=%d raw=%d limit=%d' %
                  (os.getpid(), n, len(q), int(lengths.sum()), limit), flush=True)
            _SEEN.add('skip')
        return None
    packed, gather, bases, virtual = arrays
    # Transfer just the remap tables. No KV, prompt or activation leaves device.
    wire = torch.empty(gather.size + bases.size + virtual.size, device='cpu',
                       dtype=torch.int32, pin_memory=True)
    wire.numpy()[:] = np.concatenate((gather.ravel(), bases, virtual.ravel()))
    device = wire.to(q.device, non_blocking=True)
    g, b, v = device.split((gather.size, bases.size, virtual.size))
    extra._hy4_shared = (packed, g.view(n + 1, width), b, v.view(n, width))
    tag = ('plan', int(lengths.max()) > 200000, len(layout) > 1)
    if tag not in _SEEN:
        print('HY4_DSA_SHARED plan pid=%d requests=%d chunks=%d q=%d raw=%d shared=%d packed=%d' %
              (os.getpid(), n, len(layout), len(q), int(lengths.sum()), bases[1], packed),
              flush=True)
        _SEEN.add(tag)
    return extra._hy4_shared


def try_forward(layer, original, q, cache, topk, meta):
    from vllm import _custom_ops as ops
    from vllm.forward_context import get_forward_context
    from vllm.v1.worker.workspace import current_workspace_manager
    extra = meta.fp8_extra_metadata
    if (getattr(extra, '_hy4_shared', None) is None
            or layer._hcu_dsa_resident32 is None or not layer._hcu_p_dsa_resident_prefill
            or layer._hcu_use_resident_hisparse or layer.pcp_dcp_kv_gather
            or layer.kv_cache_dtype != 'fp8_ds_mla' or meta.block_size != 256
            or q.shape != (extra.num_prefill_tokens, 32, 576) or not q.is_cuda
            or q.dtype != torch.bfloat16 or topk.shape != (len(q), 2048)
            or topk.dtype != torch.int32 or cache.device != q.device
            or cache.ndim < 2 or not cache.shape[0] or topk.device != q.device
            or getattr(get_forward_context().cudagraph_runtime_mode, 'name', None)
            not in ('NONE', 'PIECEWISE') or torch.cuda.is_current_stream_capturing()):
        return None
    _, space, *_, padded, compact = current_workspace_manager().get_simultaneous(
        *layer.workspace_specs)
    if compact.shape[1:] != (32, 512) or compact.shape[0] < len(q):
        return None
    plan = _plan(extra, q, len(space), len(cache))
    if plan is None:
        return None
    rows, table, starts, virtual = plan
    if rows > len(space):
        return None
    indices, counts = _remap()(extra.prefill.request_ids, virtual, topk,
        BLOCK_SIZE=256, BLOCK_STRIDE_ROWS=1, NUM_TOPK_TOKENS=2048, return_valid_counts=True)
    ops.cp_gather_and_upconvert_fp8_kv_cache(cache, space[:rows], table, starts, len(table))
    output, _ = layer._bf16_flash_mla_kernel(
        q, space[:rows], indices, counts, out=compact[:len(q)])
    key = ('check', os.getpid(), len(extra.prefill.chunks) > 1, len(q) >= 9000)
    if key not in _SEEN or os.environ[FLAG] == 'verify':
        actual = output.clone()
        expected, lse = original(q, cache, topk, meta)
        if lse is not None or not torch.equal(actual, expected):
            raise RuntimeError('DSA shared KV differs from original Core output')
        if key not in _SEEN:
            print('HY4_DSA_SHARED exact pid=%d q=%d packed=%d' %
                  (os.getpid(), len(q), rows), flush=True)
            _SEEN.add(key)
        return expected, None
    return output, None
