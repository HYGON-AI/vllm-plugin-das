# SPDX-License-Identifier: Apache-2.0
"""Plan the gfx938 shared-map prefix launches once per P16 attention step.

Only page numbers and query ranges can survive across layers. The cache payload
is gathered from the current layer every time.
"""
import os

import torch


_reported_pid = None


# Upper bound on temporary packed KV at a time. Each page is 64 FP8 keys followed
# by 64 FP32 scales, regardless of the byte stride of the original layer.
MAX_PACKED_PAGES = (64 << 20) // 8448


def _ranges(sizes, pages, matches, shared):
    """Merge only pairs whose entire overlap is identical, in original row order."""
    i = first = 0
    while i < len(sizes):
        src = i
        end = first + sizes[i]
        # A PCP request generally has two consecutive segments with different
        # causal bounds. Never infer identity from adjacency or request count.
        if (i + 1 < len(sizes) and pages[i] and pages[i+1] and matches[i]):
            if pages[i+1] > pages[i]:
                src = i + 1
            end += sizes[i+1]
            i += 1
        if pages[src]:
            yield (first, end, src, pages[src], shared[src])
        first = end
        i += 1


def plan_pages(table, owner, upper, capacity, columns):
    """One explicit sync, as in the separate-segment control. Ignore dead columns."""
    n = table.shape[0]
    safe = owner.clamp(0, n - 1)
    maxima = upper.new_zeros(n)
    maxima.scatter_reduce_(0, safe, upper, reduce="amax", include_self=True)
    sizes = upper.new_zeros(n)
    sizes.scatter_add_(0, safe, torch.ones_like(upper))
    pages = (maxima + 63) // 64
    ids = table[:, :columns.numel()]
    live = columns[None, :] < pages[:, None]
    bad = (((ids <= 0) | (ids >= capacity)) & live).any()
    bad |= (owner != safe).any() | (owner[1:] < owner[:-1]).any()
    bad |= (upper < 0).any() | (upper > columns.numel() * 64).any()
    differs = ((ids[1:] != ids[:-1]) & live[1:] & live[:-1]).any(dim=1)
    # Reuse the consecutive prefix of physical pages matching row 0. The
    # first difference ends sharing even if later page IDs happen to match.
    same = (ids == ids[:1]) & live & live[:1]
    shared = torch.where(same, columns.numel(), columns[None, :]).amin(dim=1)
    ok, lengths, counts, prefix, pair = _host_fields(bad, sizes, pages, shared, differs)
    if not ok:
        raise ValueError("DeepGEMM MQA invalid owner, causal prefix or live page")

    spans = list(_ranges(lengths, counts, pair, prefix))
    global _reported_pid
    if table.is_cuda and _reported_pid != os.getpid() and len(spans) < sum(v > 0 for v in counts):
        _reported_pid = os.getpid()
        print(f"HY4 P MQA joined pid={_reported_pid} live={sum(v > 0 for v in counts)} "
              f"groups={len(spans)}", flush=True)
    offset = 0
    first_pack = True
    pieces, launches = [], []
    for start, end, src, count, common in spans:
        # The first packed row covers row 0 even if the second segment had
        # the longer bound. Later packs have no anchor, so copy all their pages.
        skip = common if offset and first_pack else 0
        if offset + count - skip > MAX_PACKED_PAGES:
            yield torch.cat(pieces).long(), tuple(launches)
            offset, skip = 0, 0
            first_pack = False
            pieces, launches = [], []
        if count > MAX_PACKED_PAGES:
            raise ValueError("one prefix exceeds the packed page budget")
        if count > skip:
            pieces.append(ids[src, skip:count])
        logical = columns.clamp_max(count-1)
        if skip and skip < count:
            remap = torch.where(logical < skip, logical, logical + (offset-skip))
        elif not skip and offset:
            remap = logical + offset
        else:
            remap = logical
        launches.append((start, end, remap))
        offset += count - skip
    if launches:
        yield torch.cat(pieces).long(), tuple(launches)


def _host_fields(bad, sizes, pages, shared, differs):
    n = sizes.numel()
    values = torch.cat((bad.int().reshape(1), sizes, pages, shared, differs.int())).tolist()
    return (not values[0], values[1:1+n], values[1+n:1+2*n], values[1+2*n:1+3*n],
            [not x for x in values[1+3*n:]])


def score_plan(api, q, cache, weights, upper, width, chunk, select, plan, *, select_into=None):
    metadata, score = api
    raw = cache.as_strided((cache.shape[0], 8448), (cache.stride(0), 1))
    groups = upper.new_full((upper.numel(), 511), -1)
    calls = 0
    for ids, launches in plan:
        packed = raw.index_select(0, ids).view(-1, 64, 1, 132)
        for start, end, remap in launches:
            for first in range(start, end, chunk):
                sl = slice(first, min(first + chunk, end))
                bounds = upper[sl]
                lens = bounds.reshape(-1, 1).contiguous()
                logits = score((q[sl], None), packed, weights[sl], lens,
                               remap.expand(lens.shape[0], -1), metadata(lens, 64),
                               width, is_prefill=True)
                if logits.shape != (lens.shape[0], width) or logits.dtype != torch.float32:
                    raise ValueError("unexpected DeepGEMM MQA output")
                destination = groups[sl]
                if select_into is None or not select_into(logits, bounds, 511, destination):
                    destination.copy_(select(logits, bounds, 511))
                calls += 1
                del logits
        del packed
    return groups, calls
