#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read-only, post-run check of the targeted kernels in a worker cache."""
import argparse
import json
from collections import Counter
from pathlib import Path

from warm29 import files, plan, require


def expected_keys(report):
    require(report.get("complete") is True, "incomplete precompile")
    summary = report["summary"]
    require(summary["cuda_initialized"] is False, "CPU-only check failed")
    manifest = report["manifest"]
    planned = list(plan(any(entry["name"] == "_ihc29_post_pre" for entry in manifest)))
    require(len(manifest) == len(planned) == summary["keys"], "unexpected plan size")
    keys = set()
    for row, (name, ptr, args, _) in zip(manifest, planned):
        require((row["name"], row["pointers"], tuple(row["args"])) == (name, ptr, args),
                "manifest does not match the original plan")
        keys.add((name, row["hash"]))
    require(len(keys) == len(manifest), "duplicate specialization")
    return keys


def compare(report):
    expected = expected_keys(report)
    directory = Path(report["summary"]["cache"])
    require(directory.is_absolute() and directory.is_dir(), "cache does not exist")
    paths = files(directory)
    real = set()
    for path in paths.values():
        require(path.with_suffix(".hsaco").is_file(), f"missing binary for {path}")
        real.add((path.stem, json.loads(path.read_text())["hash"]))
    require(len(real) == len(paths), "duplicate cache entries")
    missing, additional = expected - real, real - expected
    return {
        "cache": str(directory),
        "precompiled": dict(sorted(Counter(name for name, _ in expected).items())),
        "after_run": dict(sorted(Counter(name for name, _ in real).items())),
        "missing": sorted(missing),
        "additional": sorted(additional),
        "unchanged": not missing and not additional,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    results = compare(json.loads(args.report.read_text()))
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if results["unchanged"] else 1)
