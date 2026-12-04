# SPDX-License-Identifier: Apache-2.0
"""Read-only metadata and scale-value audit for a SlimQuant W8A8 checkpoint."""

from pathlib import Path
import argparse, collections, fnmatch, hashlib, json, math, re, struct


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check-scales", action="store_true")
    a = p.parse_args()
    cfg = json.loads((a.model / "config.json").read_text())
    q = cfg["compression_config"]
    assert q["quant_method"] == "slimquant_w8a8"
    index = json.loads((a.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    specs = {}
    issues = []
    total = 0
    sizes = {"I8": 1, "BF16": 2, "F32": 4, "I64": 8, "I32": 4}
    for shard in sorted(set(index.values())):
        path = (a.model / shard).resolve()
        assert path.is_relative_to(a.model.resolve())
        with path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        assert set(header) == {k for k, v in index.items() if v == shard}
        intervals = []
        for name, info in header.items():
            begin, end = info["data_offsets"]
            assert 0 <= begin <= end <= path.stat().st_size - 8 - n
            assert end - begin == math.prod(info["shape"]) * sizes[info["dtype"]]
            intervals.append((begin, end))
        intervals.sort()
        assert all(x[1] <= y[0] for x, y in zip(intervals, intervals[1:]))
        specs.update(header)
        total += path.stat().st_size

    def matches(name, patterns):
        return any(
            (
                re.match(pattern[3:], name)
                if pattern.startswith("re:")
                else fnmatch.fnmatchcase(name, pattern)
            )
            for pattern in patterns
        )

    quantized = collections.Counter()
    scale_count = 0
    for name, info in specs.items():
        if info["dtype"] != "I8":
            continue
        base = name.removesuffix(".weight")
        scale = base + ".weight_scale"
        assert scale in specs, (name, "missing scale")
        si = specs[scale]
        assert si["dtype"] == "F32" and si["shape"] == info["shape"][:-1] + [1], name
        assert not matches(base, q["ignore"]), name
        groups = [
            group
            for group, policy in q["mixed_precision"].items()
            if matches(base, policy["modules"])
        ]
        assert len(groups) == 1, (name, groups)
        quantized[groups[0]] += 1
    if a.check_scales:
        import torch
        from safetensors import safe_open

        torch.set_num_threads(4)
        for shard in sorted(set(index.values())):
            with safe_open(str(a.model / shard), framework="pt", device="cpu") as f:
                for name in f.keys():
                    if not name.endswith(".weight_scale"):
                        continue
                    scale = f.get_tensor(name)
                    assert torch.isfinite(scale).all() and (scale > 0).all(), name
                    scale_count += 1
    report = {
        "complete": True,
        "shards": len(set(index.values())),
        "tensors": len(specs),
        "bytes": total,
        "dtypes": dict(collections.Counter(x["dtype"] for x in specs.values())),
        "quantized_groups": dict(quantized),
        "checked_positive_finite_scales": scale_count,
        "config_sha256": hashlib.sha256(
            (a.model / "config.json").read_bytes()
        ).hexdigest(),
        "index_sha256": hashlib.sha256(
            (a.model / "model.safetensors.index.json").read_bytes()
        ).hexdigest(),
        "issues": issues,
    }
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
