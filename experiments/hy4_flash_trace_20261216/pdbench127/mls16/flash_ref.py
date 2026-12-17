"""Device-independent oracle for the first routed Flash W4A8 layer.

Read only requested tensors via the safetensors index. No model execution,
network access, PyTorch, or device imports. Scale rows are BF16 on disk.
"""
import hashlib
import json
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

H = 1536
K = 16
E = 512
WORLD = 16
LOCAL = E // WORLD
INDEX_SHA = "128c9cfc49a6d643fc2827787d45d4a8a9a0a73438415a9073526d9fb3b2f366"
CONFIG_SHA = "1799c0d7856749442af751f6c8a2b1836af0c3f1b9ca7d1c4fa6f85ec93aa3ca"
PROJS = ("gate", "up", "down")
PREFIX = "model.layers.1.mlp.experts."
FIELDS = {
    "weight_packed": ("I32", (H, H // 8), "<i4"),
    "weight_scale": ("BF16", (H, 1), "<u2"),
    "weight_shape": ("I64", (2,), "<i8"),
}
# One sentinel expert per destination. Rotating the weights and activations
# across origins and iterations makes remote routing and stale outputs visible.
SENTINELS = np.arange(WORLD) * LOCAL + ((np.arange(WORLD) * 5 + 3) % LOCAL)
TRACE_ROWS = (296, 888, 1190, 1482, 2074, 2562)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_checked(path, sha):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha, f"unexpected {path.name}")
    return raw


class Layer:
    def __init__(self, model):
        self.model = Path(model)
        read_checked(self.model / "config.json", CONFIG_SHA)
        index = json.loads(read_checked(self.model / "model.safetensors.index.json", INDEX_SHA))
        self.location = {name: shard for name, shard in index["weight_map"].items()
                         if name.startswith(PREFIX)}
        self.entries = {}
        for shard in sorted(set(self.location.values())):
            require(shard == Path(shard).name and shard.endswith(".safetensors"), "bad shard path")
            path = self.model / shard
            with path.open("rb") as stream:
                length, = struct.unpack("<Q", stream.read(8))
                require(1 < length <= 32 * 1024**2, f"invalid header {shard}")
                hdr = json.loads(stream.read(length))
            start = length + 8
            size = path.stat().st_size
            for name, loc in self.location.items():
                if loc != shard:
                    continue
                meta = hdr[name]
                dtype, shape, storage = FIELDS[name.rsplit(".", 1)[1]]
                require(meta["dtype"] == dtype and tuple(meta["shape"]) == shape, name)
                a, b = meta["data_offsets"]
                require(0 <= a < b <= size-start and
                        b-a == int(np.prod(shape)) * np.dtype(storage).itemsize, name)
                self.entries[name] = path, start+a, b-a, shape, storage
        expected = {f"{PREFIX}{i}.{proj}_proj.{field}"
                    for i in range(E) for proj in PROJS for field in FIELDS}
        require(set(self.entries) == expected, "incomplete expert projections")

    def read(self, name):
        path, start, size, shape, storage = self.entries[name]
        with path.open("rb") as f:
            f.seek(start)
            return np.frombuffer(f.read(size), dtype=storage).reshape(shape)

    def raw(self, expert, projection):
        name = f"{PREFIX}{expert}.{projection}_proj."
        require(tuple(self.read(name+"weight_shape")) == (H, H), name)
        words = self.read(name+"weight_packed")
        bits = self.read(name+"weight_scale").reshape(H).astype("<u4") << 16
        scale = bits.view("<f4")
        require(np.isfinite(scale).all() and (scale > 0).all(), "invalid channel scales")
        return words, scale

    @lru_cache(maxsize=K*3)
    def decoded(self, expert, projection):
        words, scale = self.raw(expert, projection)
        return decode_int4(words), scale

    def reference(self, x, ids, weights):
        require(x.ndim == 2 and x.shape[1] == H and x.dtype == np.float32, "input shape")
        require(ids.shape == weights.shape == (len(x), K), "routing shape")
        require(np.all(ids == SENTINELS[None, :]), "sentinel IDs changed")
        qx, sx = quantize(x)
        result = np.zeros_like(x)
        for j, expert in enumerate(SENTINELS):
            def project(which, q, scale):
                w, sw = self.decoded(int(expert), which)
                # Integer products and sums are exactly representable for these dimensions.
                return (q @ w.T) * scale * sw
            gate = np.minimum(bf16(project("gate", qx, sx)), 10)
            up = np.clip(bf16(project("up", qx, sx)), -10, 10)
            with np.errstate(over="ignore"):
                activation = (gate / (1 + np.exp(-gate))) * up
            out = project("down", *quantize(activation))
            result += out * weights[:, j:j+1]
        return bf16(result)


def decode_int4(words):
    """The low nibble contains the first CT value. Stored zero is 8."""
    packed = words.view(np.uint8)
    out = np.empty((*packed.shape[:-1], packed.shape[-1]*2), dtype=np.float32)
    out[..., ::2] = packed & 15
    out[..., 1::2] = packed >> 4
    return out - 8


def bf16(x):
    bits = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    rounded = bits + np.uint32(0x7fff) + ((bits >> 16) & 1)
    return (rounded & np.uint32(0xffff0000)).view("<f4")


def quantize(x):
    scale = np.maximum(np.abs(x).max(axis=-1, keepdims=True), 1e-4) / np.float32(127)
    return np.clip(np.rint(x / scale), -127, 127), scale


def probes(rank, epoch):
    require(0 <= rank < WORLD and 0 <= epoch < 256, "bad rank or epoch")
    rng = np.random.default_rng(24031 + 256*rank + epoch)
    x = bf16(rng.standard_normal((3, H), dtype=np.float32) * np.float32(.125))
    ids = np.tile(SENTINELS, (3, 1))
    weights = rng.uniform(.05, 1, (3, K)).astype(np.float32)
    weights /= weights.sum(-1, keepdims=True)
    return x, ids, weights


def positions(rows):
    return sorted({0, rows // 2, rows-1}) if rows else []


def workload(rows, rank, epoch):
    """Replay the row count, not the private request or its routing distribution."""
    require(0 <= rows <= 4608, "invalid row count")
    i = np.arange(rows, dtype=np.int64)[:, None]
    j = np.arange(K, dtype=np.int64)[None, :]
    ids = (i*29 + j*31 + rank*17 + epoch*7) % E
    weights = np.full((rows, K), 1. / K, dtype=np.float32)
    sample = positions(rows)
    x, wanted, factors = probes(rank, epoch)
    ids[sample] = wanted[:len(sample)]
    weights[sample] = factors[:len(sample)]
    return ids, weights, sample, x[:len(sample)]


def errors(actual, expected):
    require(actual.shape == expected.shape and actual.shape[1] == H, "output geometry")
    require(np.isfinite(actual).all() and np.isfinite(expected).all(), "nonfinite output")
    if len(expected)==0:
        return {"probes": 0}
    denom = np.linalg.norm(expected, axis=1)
    require((denom > 1e-7).all(), "zero reference")
    delta = actual-expected
    rel = np.linalg.norm(delta, axis=1)/denom
    worst = float(rel.max())
    require(worst < .04, f"per-probe relative L2 {worst:.7g} >= 0.04")
    return {"probes": len(expected), "worst_relative_l2": worst,
            "max_abs": float(np.max(np.abs(delta)))}
