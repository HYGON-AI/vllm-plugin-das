# SPDX-License-Identifier: Apache-2.0
"""Collect internal EP8 calibration after a prefill, outside the performance sweep."""

import argparse
import json
import time
from pathlib import Path
from urllib.request import urlopen

import ep8_replay_routes as routes
from pressure_d5 import geometry, snapshot
from replay import load_kit


def wait(check, limit, what):
    deadline = time.monotonic() + limit
    while not check():
        if time.monotonic() > deadline:
            raise TimeoutError(what)
        time.sleep(0.5)


def marks(path, label, folders):
    if label not in ("begin", "end") or (path / "errors").exists():
        raise ValueError("Invalid marker or failed calibration")
    (path / label).touch(exist_ok=False)

    def ready():
        if (path / "errors").exists():
            raise RuntimeError("Inspect worker snapshot errors")
        return all(
            (path / k / f"rank_{r:02d}.{suffix}").is_file()
            for k, suffix in folders.items()
            for r in range(8)
        )

    wait(ready, 120, label)


def main(args):
    trial = json.loads(args.trial.read_text())
    cfg, dp, cap, cards, al, tokens, _ = geometry(trial, args.bucket)
    argv = trial["argv"]
    extra = json.loads(argv[argv.index("--additional-config") + 1])
    opt = extra["hy4_flash_static_eplb"]
    dest = Path(opt["record_dir"])
    if (
        not 0 < args.concurrency <= cap
        or dp != 8
        or cards != 8
        or trial["ep"] != 8
        or opt != {"record_dir": str(dest), "role": "d"}
        or trial["env"]["HY4_EP8_LIVE"] != "1"
        or dest.resolve() != args.trial.resolve().parent / "routes"
        or any(dest.iterdir())
    ):
        raise ValueError("Need a fresh calibration service with the correct capacity")
    kit = load_kit(args.kit, args.bucket, args.datasets)
    ds = args.datasets / kit.D_FILE
    n = min(kit.n_lines(str(ds)), kit.PROTO["fill_n_max"])
    if (
        n != 200
        or tokens != kit.PROTO["d_output_len"]
        or kit.PROTO["d_hit_min"] < 0.999
    ):
        raise ValueError("Wrong D profile")
    out = dest.parent / "calibration"
    out.mkdir()
    c = args.concurrency

    def drained():
        with urlopen(cfg.base_url + "/metrics", timeout=6) as f:
            snap = snapshot(f.read().decode(), dp)
        return not any(
            sum(v) > 0 for k, v in snap.items() if k.startswith("num_requests")
        )

    def bench(name, k, length, count):
        print("route probe", name, k, length, count, flush=True)
        r = kit.bench(
            cfg,
            str(ds),
            k,
            length,
            count,
            2,
            str(out),
            name,
            "ttft,e2el" if length == 1 else "ttft,tpot,itl,e2el",
        )
        if r["completed"] != count or r["total_output_tokens"] != length * count:
            raise RuntimeError("Incomplete calibration")
        wait(drained, 90, name)

    if not drained():
        raise ValueError("Other requests in flight")
    bench("fill", 8, 1, n)
    bench("reuse", 4, 1, n)
    marks(dest, "begin", {"ready": "json"})
    bench("routes_only", c, tokens, min(n, c * args.waves))
    marks(dest, "end", {"counts": "json", "steps": "npz", "padding": "json"})
    (out / "protocol.json").write_text(
        json.dumps(
            {
                "internal_only": True,
                "calibration_only": True,
                "concurrency": c,
                "capacity": cap,
                "waves": args.waves,
                "model": "hy4_flash",
                "bucket": args.bucket,
                "synthetic_acceptance_length": al,
            },
            indent=2,
        )
    )
    planner = (
        Path(trial["env"]["PYTHONPATH"])
        / "hcu_vllm_das/models/hy_v4_flash/flash_static_calibration.py"
    )
    routes.main(dest, out / "plans", planner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("trial", "kit", "datasets"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--bucket", choices=["1m", "256k"], required=True)
    parser.add_argument(
        "--concurrency", type=int, choices=[8, 16, 24, 32, 48, 64], required=True
    )
    parser.add_argument("--waves", type=int, choices=[1, 2, 3], default=3)
    main(parser.parse_args())
