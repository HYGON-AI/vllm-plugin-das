"""Bounded HT qualification only: audit valid source and destination routes.

Preserve slot, global expert and the exact FP32 bits of its routing weight.
Use two additive 64-bit fingerprints, so peer aggregation is independent of
row order. Never include padding. No device copy or audit in measured runs.
"""
import numpy as np
import os,json
from pathlib import Path

_MASK = (1 << 64) - 1

def digest(ids, weights, offset=0):
    assert ids.ndim == 2 and ids.shape[1] == 8 and ids.shape == weights.shape
    idx = ids.detach().cpu().numpy()
    val = weights.detach().cpu().numpy()
    if idx.dtype != np.int64 or val.dtype != np.float32:
        raise RuntimeError(('HT_AUDIT_DTYPE', idx.dtype, val.dtype))
    if idx.size and (idx.min() < -1 or idx.max() >= (128 if offset is not None else 256)):
        raise RuntimeError(('HT_AUDIT_SOURCE_IDS', offset, int(idx.min()), int(idx.max())))
    good = idx >= 0
    if not np.isfinite(val[good]).all():
        raise RuntimeError('nonfinite valid HT weights')
    valid = idx[good].astype(np.uint64) + np.uint64(offset or 0)
    slot = np.flatnonzero(good).astype(np.uint64) % np.uint64(8)
    bits = val[good].view(np.uint32).astype(np.uint64)
    v = ((valid * np.uint64(8) + slot) << np.uint64(32)) | bits
    v = (v ^ (v >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    v = (v ^ (v >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    v = v ^ (v >> np.uint64(31))
    return [len(v), int(v.sum(dtype=np.uint64)), int((v*v).sum(dtype=np.uint64))]

class RouteLog:
    def __init__(self):
        self.pending = None
        self.n = 0
        self.fd = None
    def sent(self, rank, context, counts, kind, ids, weights):
        if self.pending or len(ids) != counts[rank]:
            raise RuntimeError(('HT_OUTSTANDING', rank, context, counts))
        if self.fd is None:
            root = Path(os.environ['W4A8_LONG_PROMPT_EXPERIMENT_ROOT'])
            self.fd = (root / ('route-proof-dp%d.log' % rank)).open('x',buffering=1)
        self.pending = [self.n, rank, context, list(counts), kind, digest(ids, weights, None)]
    def received(self, path, ids, weights):
        if not self.pending or self.pending[4] != path:
            raise RuntimeError(('HT_PATH_MISMATCH', self.pending, path))
        row = self.pending
        if len(ids)>sum(row[3]) or (path=='fixed' and len(ids)!=sum(row[3])):
            raise RuntimeError(('HT_ROUTE_EXTENT',row,len(ids)))
        obs = digest(ids, weights, row[1]*128)
        print(json.dumps(row + [len(ids), obs],separators=(',',':')), file=self.fd)
        self.n += 1
        self.pending = None

run = RouteLog()
