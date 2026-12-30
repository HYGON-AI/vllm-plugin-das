# SPDX-License-Identifier: Apache-2.0
"""Offline single-node decode sizing sweep. One target token, no DFly."""

import contextlib
import io
import json
import math
import sys
from pathlib import Path

# One group per row. BS is the total target batch for that group, not client concurrency.
PLANS = [
    (2, 4, True),
    (1, 8, True),
    (4, 1, False),
    (2, 8, True),
    (1, 16, True),
    (4, 2, True),
    (1, 4, True),
    (2, 2, True),
    (8, 1, False),
    (4, 4, True),
    (2, 2, False),
    (2, 1, False),
    (1, 2, True),
]
BATCHES = (
    1,
    2,
    4,
    6,
    8,
    10,
    12,
    16,
    20,
    24,
    32,
    40,
    48,
    56,
    64,
    80,
    96,
    112,
    128,
    160,
    192,
    224,
    256,
    320,
)


def params_for(ref, bucket, plan, bs):
    tp, dp, ep = plan
    if bs < dp or bs % dp:
        raise ValueError("Use integral row counts per DP")
    if ref["seq_len"] != {"256k": 103680, "1m": 306688}[bucket]:
        raise ValueError("Wrong profile")
    kw = dict(ref)
    for side in ("decode", "prefill"):
        kw.update({side + "_tp": tp, side + "_dp": dp, side + "_nodes": 1})
    kw.update(
        gpu="bw1301_96",
        gpus_per_node=tp * dp,
        batch_size=bs,
        enable_expert_parallel=ep,
        all2all_backend="deepep_low_latency" if ep else "allgather_reducescatter",
        output_length=848 if bucket == "256k" else 524,
        memory_ratio=0.9,
        chunk_prefill_size=128,
        prefix_cache_hit_rate=0.9991 if bucket == "256k" else 0.9998,
        engram_table="device",
        skip_memory_check=True,
        dspark_param="",
        mtp_param="",
    )
    return kw


def record(bucket, plan, bs, kw, r):
    tp, dp, ep = plan
    cards = tp * dp
    if r["decode_world_size"] != cards or r["decode_effective_ep"] != (
        cards if ep else 1
    ):
        raise ValueError(
            ("geometry", tp, dp, ep, r["decode_world_size"], r["decode_effective_ep"])
        )
    ms = r["decode_latency_ns"] * 1e-6
    if not math.isclose(bs * 1000 / ms, r["decode_tps_per_step"], rel_tol=0.001):
        raise ValueError("Unexpected throughput unit")
    return {
        "bucket": bucket,
        "tp": tp,
        "dp": dp,
        "ep": cards if ep else 1,
        "bs": bs,
        "bs_per_dp": bs // dp,
        "cards": cards,
        "bs_per_eight": 8 * bs / cards,
        "non_spec_step_ms": ms,
        "non_spec_tpm_per_card": r["decode_tps_per_step"] * 60 / cards,
        "raw_device_gib": r.get("decode_total_memory_with_act_gb"),
        "raw_memory_ok": r.get("decode_memory_feasible_with_act"),
        "raw": {
            k: v
            for k, v in r.items()
            if k.startswith("decode_") and isinstance(v, (int, float, str))
        },
        "inputs": kw,
    }


def run(refs, dest):
    from hcusim import hcusim

    with dest.open("x") as output:
        for plan in PLANS:
            tp, dp, ep = plan
            for bucket in ("256k", "1m"):
                for bs in BATCHES:
                    if bs < dp or bs % dp:
                        continue
                    kw = params_for(refs[bucket], bucket, plan, bs)
                    try:
                        with (
                            contextlib.redirect_stdout(io.StringIO()),
                            contextlib.redirect_stderr(io.StringIO()),
                        ):
                            r = hcusim(**kw)
                        info = record(bucket, plan, bs, kw, r)
                    except (ValueError, RuntimeError, KeyError, TypeError) as e:
                        info = {
                            "error": repr(e),
                            "tp": tp,
                            "dp": dp,
                            "ep": tp * dp if ep else 1,
                            "bs": bs,
                            "bucket": bucket,
                        }
                    print(json.dumps(info), file=output, flush=True)
                    if "error" in info:
                        print(info, flush=True)
                        break


if __name__ == "__main__":
    refs = json.loads(Path(sys.argv[1]).read_text())
    run(refs, Path(sys.argv[2]))
