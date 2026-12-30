# SPDX-License-Identifier: Apache-2.0
"""Qualify a local DP8 service before accepting its latency measurements."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from ep8_act_config import audit_capture, selection
from ep8_draft_heads import audit_draft
from ep8_tail_checks import ROWS, audit


def read_flags(trial, bucket):
    def arg(key):
        k = "--" + key
        if trial["argv"].count(k) != 1:
            raise ValueError("Require one " + key)
        return trial["argv"][trial["argv"].index(k) + 1]

    if [trial[k] for k in ("tp", "dp", "ep", "cards")] != [1, 8, 8, 8]:
        raise ValueError("Require standalone TP1 DP8 EP8")
    spec = json.loads(arg("speculative-config"))
    expected = {"256k": 4.4575, "1m": 4.042}[bucket]
    if (
        spec["method"] != "dfly"
        or spec["draft_sample_method"] != "greedy"
        or spec["num_speculative_tokens"] != 5
        or spec["rejection_sample_method"] != "synthetic"
        or spec["synthetic_acceptance_length"] != expected
    ):
        raise ValueError("Wrong DFly benchmark")
    env = trial["env"]
    packed_ids = env.get("HCU_HY4_FLASH_PACKED_TOKEN_IDS", "0")
    if packed_ids not in ("0", "1"):
        raise ValueError("Invalid packing mode")
    apis = env.get("HY4_EP8_APIS", "1")
    if apis not in ("1", "2", "4", "8") or arg("api-server-count") != apis:
        raise ValueError("Invalid API worker count")
    if apis != "1" and (
        arg("renderer-num-workers") != "2"
        or env.get("VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT") != "120"
        or env.get("VLLM_HTTP_TIMEOUT_KEEP_ALIVE") != "120"
    ):
        raise ValueError("Check API configuration")
    variant = int(env["HY4_EP8_TARGET"])
    chain = env.get("HY4_EP8_CHAIN", "0")
    if chain not in ("0", "2048"):
        raise ValueError("Unexpected iHC variant")
    shared = env["HCU_HY4_FLASH_DP_METADATA_SHM"]
    vote = env.get("HY4_EP8_CPU_VOTE", "0")
    if vote not in ("0", "1") or (vote == "1" and shared != "1"):
        raise ValueError("Vector voting requires the shared memory SUM")
    slots = env.get("HY4_EP8_SLOTS", "0")
    if slots not in ("0", "1"):
        raise ValueError("Wrong slot policy")
    index_fused = env.get("HY4_EP8_INDEX_FUSED", "0")
    if index_fused not in ("0", "1"):
        raise ValueError("Wrong IndexPool variant")
    masked = env.get("HY4_EP8_MASK_OUT", "0")
    if masked not in ("0", "1"):
        raise ValueError("Wrong route output mask")
    score_cap = env.get("HY4_EP8_SCORE_CAP", "0")
    if score_cap != "0" and (
        bucket != "256k" or score_cap != "131072" or shared != "1"
    ):
        raise ValueError("Unexpected H16 score bound")
    live = env.get("HY4_EP8_LIVE", "0")
    active = int(arg("max-num-active-seqs"))
    comp = json.loads(arg("compilation-config"))
    fx = env.get("HY4_EP8_FX", "0")
    act = env.get("HY4_EP8_ACT")
    rotary = env.get("HY4_EP8_ROTARY")
    if rotary is not None:
        from ep8_rotary_plan import parse

        parse(rotary)
        if fx != "0" or comp.get("mode") != 3:
            raise ValueError("Need compiled Inductor rotary")
    draft = env.get("HY4_EP8_DRAFT_HEADS")
    if draft not in (None, "32") or (
        draft is not None and env.get("FLASH_MLA_FP8_FIXED_SPLITS")
    ):
        raise ValueError("Unexpected draft attention profile")
    if act is not None:
        selection(act)
        if fx != "0" or comp.get("mode") != 3:
            raise ValueError("Activation fusion expects the Inductor graph")
    if fx not in ("0", "1"):
        raise ValueError("Unknown compilation control")
    if fx == "1":
        if (
            comp.get("mode") != 3
            or comp.get("backend") != "eager"
            or comp.get("custom_ops") != ["none"]
            or env.get("VLLM_USE_AOT_COMPILE") != "0"
            or "--enforce-eager" in trial["argv"]
            or spec.get("enforce_eager", False)
        ):
            raise ValueError("FX control requires graph capture and the eager backend")
    elif comp.get("backend", "inductor") != "inductor":
        raise ValueError("Unexpected compiler backend")
    ceiling = env.get("HY4_EP8_ADMISSION")
    if ceiling is not None:
        from stage_ep8_admission import BASE, WIDE

        sizes = WIDE if ceiling == "128" else BASE
        if (
            ceiling not in ("48", "128")
            or comp["cudagraph_capture_sizes"] != sizes
            or comp.get("max_cudagraph_capture_size", int(ceiling)) != int(ceiling)
        ):
            raise ValueError("Unexpected mixed graph capture policy")
    profiled = "--profiler-config" in trial["argv"]
    stages = env.get("HY4_EP8_SAMPLE_EVENTS", "0")
    if stages not in ("0", "1") or (stages == "1" and profiled):
        raise ValueError("Invalid stage sampling")
    if (
        int(arg("tensor-parallel-size")) != 1
        or int(arg("data-parallel-size")) != 8
        or int(arg("max-num-seqs")) != 8
        or active not in range(1, 9)
        or int(arg("max-num-batched-tokens")) != 128
        or int(arg("max-model-len")) != {"256k": 262144, "1m": 327680}[bucket]
        or "--enable-expert-parallel" not in trial["argv"]
        or "--enable-prefix-caching" not in trial["argv"]
        or variant not in (3, 5)
        or env["DG_HY41_EP8_TAIL"] != str(variant)
        or env["DG_HY41_EP8_DIRECT"] != "1"
        or env["DG_HY41_EP8_COOP_A"] != "1"
        or env["VLLM_HCU_USE_CUSTOM_OPS"] != "1"
        or shared not in ("0", "1")
        or env["HY41_D8_LOCAL_SUM"] != shared
        or live not in ("0", "1")
        or comp["cudagraph_mode"] != "FULL_AND_PIECEWISE"
        or not all(n in comp["cudagraph_capture_sizes"] for n in ROWS)
        or (profiled and env.get("HIP_GRAPH_ACCUMULATE_DISPATCH") != "0")
    ):
        raise ValueError("Unexpected EP8 runtime options")
    opt = json.loads(arg("additional-config")).get("hy4_flash_static_eplb")
    if opt is not None and (live != "1" or opt["role"] != "d"):
        raise ValueError("Placement requires guarded EP8 row selection")
    mode = "scalar"
    if live == "1":
        mode = "keep"
        if opt is not None:
            if set(opt) == {"record_dir", "role"}:
                mode = "count"
            elif set(opt) == {"expert_map_path", "sha256", "role"}:
                mode = "move"
            else:
                raise ValueError("Unknown placement")
    return {
        "bucket": bucket,
        "per_dp": active,
        "max_concurrency": 8 * active,
        "acceptance_length": expected,
        "mode": mode,
        "variant": variant,
        "api_count": int(apis),
        "packed_ids": packed_ids == "1",
        "fx": fx == "1",
        "act": act,
        "rotary": rotary,
        "vote": vote == "1",
        "draft32": draft == "32",
        "chain": chain == "2048",
        "score_cap": int(score_cap),
        "slots": slots == "1",
        "masked": masked == "1",
        "index_fused": index_fused == "1",
        "profiled": profiled,
        "events": stages == "1",
        "admission": int(ceiling) if ceiling else None,
        "diagnostic_only": profiled or stages == "1" or mode == "count",
        "shared": shared == "1",
        "placement": opt,
    }


def check_text(text, info):
    ranks = set(range(8))
    from ep8_rotary_plan import audit as audit_rotary

    audit_rotary(text, info.get("rotary"), ROWS)
    audit_capture(text, info.get("act"), ROWS)
    audit_draft(text, info.get("draft32", False))
    if info.get("fx"):
        backends = re.findall(r"compilation_config=\{[^\n]*?'backend': '([^']+)'", text)
        if set(backends) != {"eager"}:
            raise ValueError("Check actual compilation backend")

    def markers(name):
        return {int(r) for r in re.findall(r"\b" + name + r" +([0-9]+)\b", text)}

    actual_admission = {
        (int(r), int(limit))
        for r, limit in re.findall(r"EP8_ADMISSION_BOUND +(\d+) +(\d+)", text)
    }
    expected_admission = (
        {(r, info["admission"]) for r in ranks} if info.get("admission") else set()
    )
    if actual_admission != expected_admission:
        raise ValueError("Check target graph coverage on all ranks")
    if markers("EP8_IDS_BOUND") != (ranks if info.get("packed_ids") else set()):
        raise ValueError("Incomplete ID staging setup")
    if markers("EP8_VOTE_SUM") != (ranks if info.get("vote") else set()):
        raise ValueError("Incomplete CPU vote coverage")
    if markers("FLASH_D8_TIMER_ENABLED") != (ranks if info.get("events") else set()):
        raise ValueError("Mismatched stage instrumentation")
    captures = {
        (int(p), int(m))
        for p, m in re.findall(r"HY4_EP8_CHAIN_CAPTURE +(\d+) +(\d+)", text)
    }
    owners = {int(p) for p in re.findall(r"HY4_EP8_CHAIN_BOUND +(\d+) +42\b", text)}
    if info.get("chain"):
        if len(owners) != 8 or any(
            (p, m) not in captures for p in owners for m in ROWS
        ):
            raise ValueError("Unconfirmed iHC paths or graph sizes")
    elif owners or captures:
        raise ValueError("Unexpected iHC fusion flags")
    private = {
        (int(p), int(m), int(k))
        for p, m, k in re.findall(r"EP8_OWNED_SLOTS +(\d+) +(\d+) +(\d+)\b", text)
    }
    if info.get("slots"):
        pids = {p for p, _, _ in private}
        if len(pids) != 8 or private != {
            (p, m, k) for p in pids for m in ROWS for k in (512, 2048)
        }:
            raise ValueError("Missing EP8 direct slot captures")
    elif private:
        raise ValueError("Unexpected direct slot conversion")
    index_ops = {
        (int(p), int(m), kind)
        for p, m, kind in re.findall(
            r"EP8_INDEX_CAPTURE +(\d+) +(\d+) +(query|keys)\b", text
        )
    }
    if info.get("index_fused"):
        pids = {p for p, _, _ in index_ops}
        if len(pids) != 8 or index_ops != {
            (p, m, k) for p in pids for m in ROWS for k in ("query", "keys")
        }:
            raise ValueError("Missing fused EP8 IndexPool captures")
    elif index_ops:
        raise ValueError("Unexpected IndexPool variant")
    fused_route = {
        (int(p), int(m))
        for p, m in re.findall(r"EP8_MASKED_OUTPUT +(\d+) +(\d+)\b", text)
    }
    if info.get("masked"):
        pids = {p for p, _ in fused_route}
        if len(pids) != 8 or fused_route != {(p, m) for p in pids for m in ROWS}:
            raise ValueError("Missing masked routing captures")
    elif fused_route:
        raise ValueError("Unexpected routing variant")
    guards = {int(r) for r in re.findall(r"EP8_SCORE_GUARD +(\d+) +131072\b", text)}
    if info.get("score_cap"):
        captured = [
            (int(pid), int(width))
            for pid, width in re.findall(r"HY4_H16_FULL +(\d+) +12 +(\d+) +\d+", text)
        ]
        if (
            guards != ranks
            or len({pid for pid, _ in captured}) != 8
            or {width for _, width in captured} != {32768}
        ):
            raise ValueError("H16 scoring path or DP guard not confirmed")
    elif guards:
        raise ValueError("Unexpected narrow scoring path")
    shared = markers("DP8_LOCAL_SUM_READY")
    if shared != (ranks if info["shared"] else set()):
        raise ValueError(f"Wrong shared memory participation {shared}")
    if (
        markers("HY41_COMPARE") != ranks
        or markers("D8_WIRE_EXACT rank") != ranks
        or markers("D8_SPLIT64_EXACT rank") != ranks
    ):
        raise ValueError("Missing numerical comparisons")
    pattern = r" +(\d+) +(?:[\w.]+\.)?layers\.(\d+)\.mlp\.experts +(\w+)"
    expected = {(r, i) for r in ranks for i in range(1, 42)}

    def all_layers(key, mode):
        entries = re.findall(key + pattern, text)
        seen = Counter((int(r), int(i), s) for r, i, s in entries)
        if seen != Counter((r, i, mode) for r, i in expected):
            raise ValueError(f"Incomplete or mixed {key} ({len(entries)} records)")

    all_layers("QUALIFIED_EP8", "mls")
    if info["mode"] != "scalar":
        if markers("EP8_LIVE_BOUND") != ranks:
            raise ValueError("Missing per-row mask")
        all_layers("EP8_LIVE_MODE", info["mode"])
    if (
        text.count("DP8 dummy capture mask cleared") < 8
        or len(markers("HY4_H16_FULL")) != 8
    ):
        raise ValueError("Check the graph mask and H16 selection")
    if (
        text.count("DG80_CAPTURE router 12 ") < 8
        or text.count("D76_HIT capture=True m=2 ") < 8
    ):
        raise ValueError("Missing router or shared head graph markers")
    count = info.get("api_count", 1)
    front = [
        tuple(map(int, r))
        for r in re.findall(r"EP8_API_ATTACHED +(\d+) +(\d+) +(\d+)", text)
    ]
    if count > 1:
        if (
            markers("EP8_API_PARENT") != {count}
            or len(front) != count
            or len({pid for _, _, pid in front}) != count
            or {(i, n) for i, n, _ in front} != {(i, count) for i in range(count)}
        ):
            raise ValueError("Incomplete multi-API setup")
    elif front or markers("EP8_API_PARENT"):
        raise ValueError("Unexpected API fan-out")
    if "HY4 bounded replay queue 8" not in text:
        raise ValueError("Missing cache affinity")
    return {"moe": len(expected), "participants": len(shared), "h16": 8}


def check_sources(parent, src, digests, count):
    multi = count > 1
    root = (
        src / "hcu_vllm_das/models/hy_v4_flash"
        if multi
        else parent / "eval/experiments/hy4_flash_decode"
    )
    expected = {"ep8_frontend.py" if multi else "serve.py", "local_route.py"}
    if set(digests) != expected:
        raise ValueError("Check actual frontend manifest")
    for name, hexdigest in digests.items():
        f = root / name
        if f.resolve() != f or hashlib.sha256(f.read_bytes()).hexdigest() != hexdigest:
            raise ValueError("Check replay source")


def verify(directory, bucket):
    trial = json.loads((directory / "trial.json").read_text())
    meta = read_flags(trial, bucket)

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    env = trial["env"]
    src = Path(env["PYTHONPATH"])
    if (
        src.resolve() != src
        or not src.is_relative_to(directory.parent)
        or Path(env["HY4_EP8_CHECK_ROOT"]) != directory / "dispatch_checks"
    ):
        raise ValueError("Unknown code or log path")
    current = {
        str(f.relative_to(src)): sha(f)
        for f in src.rglob("*.py")
        if f.is_file() and not f.is_symlink()
    }
    if current != trial["files"]:
        raise ValueError("Source changed after launch")
    if (
        meta["mode"] == "move"
        and sha(directory / "map.json") != meta["placement"]["sha256"]
    ):
        raise ValueError("Map changed after launch")
    check_sources(directory.parent, src, trial["replay_sources"], meta["api_count"])
    proof = audit(directory / "dispatch_checks", variant=meta["variant"])
    log = (directory.parent / (directory.name + ".log")).read_text(errors="replace")
    if meta["api_count"] > 1 and (
        "HY4 source " + str(src) + "/" not in log
        or {
            int(i)
            for i in re.findall(
                r"HY4 local full-prompt affinity enabled DP8 API +(\d+)", log
            )
        }
        != set(range(meta["api_count"]))
    ):
        raise ValueError("Check source and per-worker affinity installation")
    return dict(
        **meta,
        dispatch=proof,
        bindings=check_text(log, meta),
        manifest_sha256=sha(directory / "trial.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("bucket", choices=["256k", "1m"])
    args = parser.parse_args()
    print(json.dumps(verify(args.directory.resolve(), args.bucket)))
