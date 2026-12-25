# SPDX-License-Identifier: Apache-2.0
"""Private FP8 histories for DP-sharded, synchronous GLM decode."""
import torch
import triton
import triton.language as tl


@triton.jit
def _score(Q, K, W, Out, length, stride, pitch, Dynamic: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(1)
    if Dynamic:
        length = tl.load(length)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = tl.arange(0, 128)
    h = tl.arange(0, 32)
    k = tl.load(K + (b * stride + i[:, None]) * 128 + j[None, :], i[:, None] < length, 0.)
    q = tl.load(Q + (b * 32 + h[:, None]) * 128 + j[None, :])
    w = tl.load(W + b * 32 + h)
    prod = tl.maximum(tl.dot(k, tl.trans(q)), 0.) * 0.08838834764831845
    score = tl.sum(prod * w[None, :], 1)
    tl.store(Out + b * pitch + i, tl.where(i < length, score, -float("inf")), i < pitch)


def select(q, keys, weights, length):
    b = len(q)
    dynamic = isinstance(length, torch.Tensor)
    if dynamic:
        if length.numel() != 1 or length.device != keys.device or length.dtype != torch.long:
            raise ValueError("invalid graph cursor")
        torch._assert_async(((length >= 2048) & (length <= keys.size(1))).all(), "invalid length")
    pitch = keys.size(1) if dynamic else length
    if (keys.shape[0] != b or not 2048 <= pitch <= keys.size(1)
            or q.shape != (b, 32, 128) or weights.shape != (b, 32)
            or keys.size(2) != 128 or not keys.is_contiguous()):
        raise ValueError("invalid GLM DSA history")
    scores = q.new_empty(b, pitch, dtype=torch.float32)
    _score[(triton.cdiv(pitch, 128), b)](q.contiguous(), keys, weights.contiguous(),
                                         scores, length, keys.size(1), pitch, dynamic, 128)
    return scores.topk(2048, dim=1, sorted=False).indices


@triton.jit
def _read(Host, Tail, Ids, Out, prefix, stride, steps, count):
    i = tl.program_id(0)
    b = tl.program_id(1)
    row = tl.load(Ids + b * count + i)
    c = tl.arange(0, 1024)
    if row < prefix:
        v = tl.load(Host + (b * stride + row) * 576 + c, c < 576, 0)
    else:
        v = tl.load(Tail + (b * steps + row - prefix) * 576 + c, c < 576, 0)
    tl.store(Out + (b * count + i) * 576 + c, v, c < 576)


def read(host, tail, ids, written, prefix=None):
    b, n = ids.shape
    prefix = host.size(1) if prefix is None else prefix
    if isinstance(written, torch.Tensor):
        torch._assert_async(((written >= 0) & (written <= tail.size(1))).all(), "invalid tail extent")
    elif not 0 <= written <= tail.size(1):
        raise ValueError("invalid tail extent")
    if (host.shape != (b, host.size(1), 576) or tail.shape != (b, tail.size(1), 576)
            or not 1 <= prefix <= host.size(1) or not host.is_pinned()
            or not host.is_contiguous() or not tail.is_contiguous()
            or host.dtype != torch.uint8 or tail.dtype != torch.uint8
            or not tail.is_cuda or ids.device != tail.device or ids.dtype != torch.long):
        raise ValueError("invalid private history")
    torch._assert_async(((ids >= 0) & (ids < prefix + written)).all(), "invalid selected row")
    out = tail.new_empty(b, n, 576)
    _read[(n, b)](host, tail, ids.contiguous(), out, prefix, host.size(1), tail.size(1), n)
    return out
