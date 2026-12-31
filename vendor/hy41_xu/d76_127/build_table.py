#!/usr/bin/env python3
"""Build a D76 table from probe JSON-lines logs.

The probe deliberately emits one JSON object per event instead of writing a
table itself.  Keeping this conversion separate makes the raw measurements an
auditable artifact and prevents a stale table from silently being reused after
a DTK or device change.

Run this in the same image as the service when possible.  ``--offline`` is
provided for assembling an artifact on a host without HCU libraries.  An
offline table is only a draft and must pass ``D76_READY`` in the target image
before it is installed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

from bind76 import CHOICES, digest, hardware, static_hash


def read_events(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    out: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{no}: invalid JSON: {exc}") from exc
            if not isinstance(event, dict):
                raise SystemExit(f"{path}:{no}: JSON event is not an object")
            event["_source"] = str(path)
            event["_line"] = no
            out.append(event)
    return out


def finite_number(event: dict[str, Any], key: str) -> float:
    value = event.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise SystemExit(
            f"{event['_source']}:{event['_line']}: exact event has invalid {key}={value!r}"
        )
    return float(value)


def exact_candidates(events: Iterable[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    choices = set(CHOICES)
    candidates: dict[int, list[dict[str, Any]]] = {}
    for event in events:
        if event.get("event") != "exact":
            continue
        m = event.get("m")
        if not isinstance(m, int) or m not in choices:
            raise SystemExit(f"{event['_source']}:{event['_line']}: exact event has invalid m={m!r}")
        provider = event.get("provider")
        layout = event.get("layout")
        if provider not in {"roc", "lt"} or layout not in {"NN", "TN"}:
            raise SystemExit(
                f"{event['_source']}:{event['_line']}: invalid provider/layout {provider!r}/{layout!r}"
            )
        idx = event.get("idx")
        if not isinstance(idx, int) or isinstance(idx, bool):
            raise SystemExit(f"{event['_source']}:{event['_line']}: invalid idx={idx!r}")
        us = finite_number(event, "us")
        torch_us = finite_number(event, "torch_us")
        if us <= 0 or torch_us <= 0 or us >= torch_us:
            raise SystemExit(
                f"{event['_source']}:{event['_line']}: native is not faster than torch "
                f"(us={us}, torch_us={torch_us})"
            )
        exact = event.get("exact", 0)
        if not isinstance(exact, int) or exact < 1:
            raise SystemExit(f"{event['_source']}:{event['_line']}: exact count is invalid: {exact!r}")
        # Keep only the runtime fields plus measurements useful for audit.  Do
        # not carry source path/line into table.json, since that would make a
        # table differ merely because the log was moved.
        rec = {
            key: value
            for key, value in event.items()
            if key not in {"_source", "_line"}
        }
        candidates.setdefault(m, []).append(rec)
    return candidates


def choose(candidates: dict[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    missing = sorted(set(CHOICES) - set(candidates))
    if missing:
        raise SystemExit(f"missing exact D76 rows ({len(missing)}): {','.join(map(str, missing))}")
    # The probe checks eager and graph correctness before emitting exact.  Use
    # the fastest measured exact candidate, preferring rocBLAS on exact ties so
    # a run with an equal LT result remains stable across logs.
    rows: list[dict[str, Any]] = []
    for m in CHOICES:
        opts = candidates[m]
        best = min(
            opts,
            key=lambda r: (
                float(r["us"]),
                0 if r["provider"] == "roc" else 1,
                0 if r["layout"] == "NN" else 1,
                int(r["idx"]),
            ),
        )
        rows.append(best)
    return rows


def metadata(events: list[dict[str, Any]], offline: bool) -> tuple[dict[str, Any], str]:
    metas = [event for event in events if event.get("event") == "meta"]
    if not metas:
        raise SystemExit("probe logs contain no meta event")
    # Probe logs from two providers should identify exactly the same runtime.
    hw_values = {json.dumps(event.get("hardware"), sort_keys=True) for event in metas}
    sha_values = {event.get("sha256") for event in metas}
    if len(hw_values) != 1 or len(sha_values) != 1:
        raise SystemExit("roc/lt probe logs disagree on hardware or static digest")
    hw = json.loads(next(iter(hw_values)))
    static_sha = next(iter(sha_values))
    if not isinstance(hw, dict) or not isinstance(static_sha, str):
        raise SystemExit("invalid probe meta hardware/static digest")
    if offline:
        return hw, static_sha
    try:
        current_hw = hardware()
        current_sha = digest(static_hash())
    except Exception as exc:  # pragma: no cover - only hit outside HCU image
        raise SystemExit(
            f"cannot fingerprint current runtime ({exc}); use --offline only for a draft"
        ) from exc
    if current_hw != hw or current_sha != static_sha:
        raise SystemExit(
            "probe metadata does not match current runtime. Re-run probe in this image "
            "instead of combining logs from different DTK/device fingerprints"
        )
    return current_hw, current_sha


def write_table(path: Path, table: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roc-log", type=Path, required=True)
    parser.add_argument("--lt-log", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("table.json"))
    parser.add_argument(
        "--offline",
        action="store_true",
        help="use probe meta instead of current HCU fingerprint; preflight is mandatory",
    )
    args = parser.parse_args()
    events = read_events(args.roc_log) + read_events(args.lt_log)
    hw, static_sha = metadata(events, args.offline)
    rows = choose(exact_candidates(events))
    table = {"hardware": hw, "mapping": rows, "sha256": static_sha, "version": 76}
    write_table(args.out, table)
    providers = ",".join(sorted({row["provider"] for row in rows}))
    print(f"D76_TABLE_WRITTEN path={args.out} rows={len(rows)} providers={providers}")
    if args.offline:
        print("D76_TABLE_DRAFT offline=1; run runtime preflight in target image before install", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
