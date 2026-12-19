"""Triton QSA top-512 stable select/expand for the gfx936 HT prefill path."""
import torch
from vllm.triton_utils import tl, triton

_BLOCK = 16384


@triton.jit
def _key_of(v):
    b = v.to(tl.int32, bitcast=True).to(tl.int64) & 0xffffffff
    mag = b & 0x7fffffff
    b = tl.where(mag == 0, 0, b)
    b = tl.where(mag > 0x7f800000, 0xff800000, b)
    return tl.where((b & 0x80000000) != 0, b ^ 0xffffffff, b ^ 0x80000000)


@triton.jit
def _upper_bin(k):
    neg = (k & 0x80000000) != 0
    m = tl.where(neg, k ^ 0x80000000, 0x7fffffff - k)
    a = (m >> 18).to(tl.int32) - 3584
    a = tl.minimum(tl.maximum(a, 0), 1023)
    return tl.where(neg, 1023 - a, 1024 + a)


@triton.jit
def _bounds(b):
    a = tl.where(b < 1024, 1023 - b, b - 1024)
    m0 = tl.where(a == 0, 0, (a + 3584).to(tl.int64) << 18)
    m1 = tl.where(a == 1023, 0x7fffffff,
                  (((a + 1 + 3584).to(tl.int64) << 18) - 1))
    lo = tl.where(b < 1024, 0x80000000 | m0, 0x7fffffff - m1)
    hi = tl.where(b < 1024, 0x80000000 | m1, 0x7fffffff - m0)
    return lo, hi


@triton.jit
def _qsa_top512_triton_kernel(
    LOGIT, VIS, POS, LEN, REQ, OUT,
    columns, in_stride, out_stride, nreq,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    visible = tl.minimum(columns, tl.maximum(tl.load(VIS + row), 0))
    selected = tl.minimum(visible, 512)

    pos = tl.load(POS + row).to(tl.int64)
    upto = pos + 1
    starttail = (upto // 4) * 4
    ntail = upto - starttail

    req = tl.load(REQ + row)
    valid_req = (req >= 0) & (req < nreq)
    length = tl.load(LEN + req, mask=valid_req, other=0).to(tl.int64)

    off = i - 4 * selected
    vtail = starttail + off
    tv = tl.where((off >= 0) & (off < ntail) & (off < 3)
                  & (vtail >= 0) & (vtail < length), vtail, -1).to(tl.int32)
    base = OUT + row.to(tl.int64) * out_stride
    tl.store(base + i, tv, mask=(i >= 4 * selected) & (i < 2051))

    if visible <= 512:
        sm = i < visible
        for j in tl.static_range(4):
            tok = 4 * i + j
            val = tl.where(tok < length, tok, -1).to(tl.int32)
            tl.store(base + 4 * i + j, val, mask=sm)
    else:
        valid = i < visible
        v = tl.load(LOGIT + row.to(tl.int64) * in_stride + i,
                    mask=valid, other=0.0)
        keys = _key_of(v)

        ar = tl.arange(0, 2048)
        h = tl.histogram(_upper_bin(keys), 2048, mask=valid)
        pref = tl.cumsum(h, axis=0)
        bidx = tl.min(tl.where(pref >= 512, ar, 2048))
        before = tl.sum(tl.where(ar < bidx, h, 0))
        cnt = tl.sum(tl.where(ar == bidx, h, 0))
        lo, hi = _bounds(bidx)
        left = 512 - before
        allsel = cnt == left

        for _ in tl.static_range(2):
            active = (lo < hi) & (allsel == 0)
            rng = tl.maximum(hi - lo, 1)
            bitlen = tl.floor(tl.log2(rng.to(tl.float32))).to(tl.int32) + 1
            sh = tl.maximum(bitlen - 11, 0)
            use = valid & (lo <= keys) & (keys <= hi) & active
            bins = tl.where(use, ((hi - keys) >> sh).to(tl.int32), 0)
            h2 = tl.histogram(bins, 2048, mask=use)
            pref2 = tl.cumsum(h2, axis=0)
            b2 = tl.min(tl.where(pref2 >= left, ar, 2048))
            before2 = tl.sum(tl.where(ar < b2, h2, 0))
            cnt2 = tl.sum(tl.where(ar == b2, h2, 0))
            nhi = hi - (b2.to(tl.int64) << sh)
            width = (1 << sh) - 1
            nlo = tl.where(nhi - lo > width, nhi - width, lo)
            hi = tl.where(active, nhi, hi)
            lo = tl.where(active, nlo, lo)
            left = tl.where(active, left - before2, left)
            allsel = tl.where(active, left == cnt2, allsel)

        better = valid & (keys > hi)
        ties = valid & (keys >= lo) & (keys <= hi)
        nbetter = tl.sum(better.to(tl.int32))
        left = 512 - nbetter
        cs = tl.cumsum(ties.to(tl.int32), axis=0)
        take = better | (ties & (cs <= left))
        rank = tl.cumsum(take.to(tl.int32), axis=0) - 1
        for j in tl.static_range(4):
            tok = 4 * i + j
            val = tl.where(tok < length, tok, -1).to(tl.int32)
            tl.store(base + 4 * rank + j, val, mask=take)


class Candidate:
    @staticmethod
    def refused(s, v, p, n, r, out):
        rows, cols = s.shape
        if not 0 < rows <= 8192 or not 512 < cols <= 16384 or (
                s.stride(0) % 4 or s.data_ptr() % 16 or s.stride(1) != 1):
            return 'scores_strides_or_shape'
        if (s.dtype is not torch.float32
                or p.dtype not in (torch.int64, torch.int32)
                or any(x.dtype is not torch.int32 for x in (v, n, r, out))):
            return 'metadata_dtype'
        if any(x.device != s.device for x in (v, p, n, r, out)) or not s.is_cuda:
            return 'device'
        if (not all(x.shape == (rows,) and x.stride() == (1,)
                    for x in (v, p, r))
                or n.ndim != 1 or n.stride() != (1,) or n.numel() <= 0):
            return 'metadata_strides_or_shape'
        if out.shape != (rows, 2051) or out.stride(1) != 1 or out.stride(0) < 2051:
            return 'out_shape'
        if torch.cuda.is_current_stream_capturing():
            return 'capture'
        return None

    def run(self, s, v, p, n, r, out):
        _qsa_top512_triton_kernel[(s.shape[0],)](
            s, v, p, n, r, out,
            s.shape[1], s.stride(0), out.stride(0), n.numel(),
            BLOCK=_BLOCK, num_warps=8,
        )
