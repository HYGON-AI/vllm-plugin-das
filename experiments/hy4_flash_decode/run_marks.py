# SPDX-License-Identifier: Apache-2.0
"""Collect diagnostic events from one isolated HY4 window trial."""

import argparse
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from audit import audit
from decode_marks import LAYERS, SAMPLES, WIDTH, N
from replay import check_capacity, load_kit, read, require, save, warm
from stage_ihc import ROOT


def summarize(path):
    samples = defaultdict(list)
    layout = None
    for rank in range(4):
        for i in range(SAMPLES):
            d = read(path / f"rank{rank}_{i:02d}.json")
            require(
                (d["rank"], d["sample"], d["rows"], d["num_reqs"])
                == (rank, i, N * WIDTH, N),
                "Wrong graph capture",
            )
            signature = [(layer, name) for layer, name, _ in d["markers"]]
            require(
                layout is None or signature == layout, "Inconsistent event sequence"
            )
            layout = signature
            require(
                [l for l, n in signature if n == "index"] == list(LAYERS),
                "Missing layer",
            )
            for layer in LAYERS:
                names = [n for l, n in signature if l == layer]
                expected = ["index"]
                if layer % 4 == 1:
                    expected += ["pool", "tail", "query", "mqa", "topk", "expand"]
                expected += [
                    "mla",
                    "attn_out",
                    "chain",
                    "chain_done",
                    "route",
                    "route_done",
                    "prepare",
                    "experts",
                    "experts_done",
                    "post",
                    "post_done",
                ]
                require(names == expected, f"Layer {layer} {names}")
            transitions = [
                (a, left, right)
                for (a, left), (b, right) in itertools.pairwise(signature)
                if b in (a, a + 1)
            ]
            require(
                [tuple(r[:3]) for r in d["intervals_us"]] == transitions,
                "Unexpected transitions",
            )
            for layer, start, end, t in d["intervals_us"]:
                if t is not None:
                    require(math.isfinite(t) and t >= 0, "Invalid interval")
                    samples[rank, layer, start, end].append(t)
    result = []
    for (rank, layer, start, end), v in sorted(samples.items()):
        require(len(v) == SAMPLES, "Partial stream measurements")
        result.append(
            {
                "rank": rank,
                "layer": layer,
                "start": start,
                "end": end,
                "median_us": statistics.median(v),
                "min_us": min(v),
                "max_us": max(v),
            }
        )
    require(
        all(
            any(r["rank"] == k and r["start"] == "experts" for r in result)
            for k in range(4)
        ),
        "Missing expert intervals",
    )
    return result


def run(args):
    t = read(args.trial)
    argv = t["argv"]

    def flag(name):
        return argv[argv.index("--" + name) + 1]

    spec = json.loads(flag("speculative-config"))
    require(
        t["tp"] == 4
        and t["dp"] == 1
        and t["cards"] == 4
        and flag("host") == "127.0.0.1"
        and spec["method"] == "dfly"
        and spec["num_speculative_tokens"] == WIDTH - 1
        and spec["draft_sample_method"] == "probabilistic"
        and spec["rejection_sample_method"] == "standard"
        and "synthetic_acceptance_length" not in spec
        and "--enable-prefix-caching" in argv,
        "Wrong diagnostic source",
    )
    src = Path(t["env"]["PYTHONPATH"])
    path = src / ROOT / "diagnostics"
    require(
        (src / ROOT / "decode_marks.py").is_file() and not path.exists(),
        "Need fresh diagnostic tree",
    )
    require(
        "HY4 source " + str(src) in args.log.read_text(errors="replace"),
        "Inactive source",
    )
    args.tiers = [N]
    args.bucket = "256k"
    args.warm_samples = 16
    args.warm_rounds = 5
    args.out.mkdir(parents=True)
    kit = load_kit(args.kit, args.bucket, args.datasets)
    check_capacity(args, kit)
    client = SimpleNamespace(
        model_path=flag("tokenizer"),
        base_url="http://127.0.0.1:" + flag("port"),
        served_model_name=flag("served-model-name"),
        keep_texts=False,
    )
    warm(args, kit, client, 1)
    path.mkdir()
    (path / "arm").touch(exist_ok=False)

    def snap(label):
        return kit.scrape_snapshot(
            client.base_url + "/metrics",
            kit.HIT + kit.PRE + kit.SPEC,
            str(args.out / f"probe_{label}.txt"),
        )[0]

    a = snap("before")
    res = kit.bench(
        client,
        str(args.datasets / kit.D_FILE),
        N,
        kit.PROTO["d_output_len"],
        2 * N,
        2,
        str(args.out),
        "probe",
        "ttft,tpot,itl,e2el",
    )
    b = snap("after")
    hit = kit.ratio(kit.delta(a, b, kit.HIT[0]), kit.delta(a, b, kit.HIT[1]))
    require(
        res["completed"] == 2 * N
        and not res["failed"]
        and hit >= kit.PROTO["d_hit_min"]
        and kit.delta(a, b, kit.PRE[0]) == 0
        and audit(args.out, 1)["probe"]["clean"],
        "Incomplete D replay",
    )
    save(
        args.out / "summary.json",
        {"scope": "diagnostic only", "pc": hit, "intervals": summarize(path)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("kit", "trial", "log", "datasets", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    run(p.parse_args())
