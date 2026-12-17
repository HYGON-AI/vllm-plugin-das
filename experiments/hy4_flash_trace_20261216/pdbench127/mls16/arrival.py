"""Attribute the first Engram IPC arrival skew to wall-clock intervals, not causes."""
import csv
import gzip
import json
from pathlib import Path
import re
import statistics
import sys


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def one(path, kind="Int"):
    rank = int(re.search(r"_rank(\d+)\.", path.name)[1])
    with gzip.open(path) as f:
        meta = json.load(f)
    trace = meta["traceEvents"]
    anchors = sorted((e for e in trace if e.get("cat") == "kernel"
                      and e.get("args", {}).get("Collective name") == "all_to_allv"
                      and e["args"]["dtype"] == kind and e["args"]["In msg nelems"] > 0),
                     key=lambda e: e["ts"])
    labels=[e['name'] for e in trace if e.get('cat')=='user_annotation' and e['name'].startswith('execute_context_')]
    require(len(labels)==5 and 4<=len(anchors)==5-labels.count('execute_context_0(0)_generation_0(0)'),
            "expected one Engram exchange per nonempty step")
    corrs = {a["args"]["correlation"] for a in anchors}
    calls = {e["args"]["correlation"]: e for e in trace if e.get("cat") == "cuda_runtime"
             and e.get("args", {}).get("correlation") in corrs}
    ops = sorted((e for e in trace if e.get("cat") in ("cpu_op","cuda_runtime")
                  and e.get("dur",0)>0), key=lambda e:e["ts"])
    rows = []
    for event in anchors:
        api = calls[event["args"]["correlation"]]
        t = api["ts"]
        def owner(name):
            return [e for e in trace if e.get("tid") == api["tid"] and e.get("name","").startswith(name)
                    and e["ts"] <= t < e["ts"] + e.get("dur", 0)]
        (step,) = owner("execute_context_")
        (op,) = owner("vllm::hcu_hyv4_flash_engram_ep16")
        hashes = [e for e in trace if e.get("tid") == api["tid"] and
                  e.get("name") == "vllm::hcu_hyv4_flash_engram_hashes" and step["ts"] <= e["ts"] < t]
        require(len(hashes) == 1 and hashes[0]["ts"] <= op["ts"], "missing or ambiguous hash")
        # Measure only wall time outside recorded ATen/runtime ranges. Unobserved
        # intervals may still be busy on CPU, on other threads or on the device.
        end = step["ts"]
        previous = None
        gap = 0.
        for op_event in ops:
            if op_event["ts"] >= hashes[0]["ts"]:
                break
            if op_event["tid"] != api["tid"] or op_event["ts"] < step["ts"]:
                continue
            if previous == op_event["name"] == "aten::slice":
                gap = max(gap, op_event["ts"]-end)
            if op_event["ts"] + op_event["dur"] > end:
                end = op_event["ts"] + op_event["dur"]
                previous = op_event["name"]
        nelem = event["args"]["In msg nelems"]
        unit = 64 * (1 if kind=="Int" else 96)
        require(nelem % unit == 0 and event["args"]["Out msg nelems"]==nelem,"bad all_to_all shape")
        rows.append(dict(gap=gap, rank=rank, slots=nelem//unit, seq=event["args"]["Seq"], batch=step["name"],
                         step=step["ts"], hashes=hashes[0]["ts"], op=op["ts"], api=t,
                         gpu=event["ts"], end=event["ts"] + event["dur"]))
    return meta["baseTimeNanoseconds"], rows


def analyze(folder,kind="Int"):
    ranks = {}
    bases = set()
    for path in sorted(folder.glob("*.pt.trace.json.gz")):
        base, rows = one(path,kind)
        bases.add(base)
        rank = rows[0]["rank"]
        require(rank not in ranks, "duplicate rank")
        ranks[rank] = rows
    require(set(ranks)==set(range(16)) and len(bases)==1, "incomplete or mixed clocks")
    require(len({len(r) for r in ranks.values()})==1,'inconsistent exchanges')
    for i in range(len(ranks[0])):
        g = [ranks[r][i] for r in range(16)]
        require(len({(r["seq"],r["batch"],r["slots"]) for r in g})==1, "mismatched steps")
        first = min(g, key=lambda r:r["api"])
        last = max(g, key=lambda r:r["api"])
        def spread(name):
            return (last[name]-first[name])/1000
        def interval(a,b):
            return spread(b)-spread(a)
        def avg(fn):
            return statistics.mean(fn(row) for row in g)/1000
        yield dict(sample=folder.name,step=i,seq=first["seq"],kind=kind,slots=first["slots"],first=first["rank"],last=last["rank"],
                   call_range_ms=spread("api"),step_entry_delta_ms=spread("step"),
                   before_hash_delta_ms=interval("step","hashes"),
                   hash_to_op_delta_ms=interval("hashes","op"),op_to_call_delta_ms=interval("op","api"),
                   first_slice_gap_ms=first["gap"]/1000, last_slice_gap_ms=last["gap"]/1000,
                   first_prehash_ms=(first["hashes"]-first["step"])/1000,
                   last_prehash_ms=(last["hashes"]-last["step"])/1000,
                   mean_device_ms=avg(lambda r:r["end"]-r["gpu"]),
                   before_last_cpu_ms=avg(lambda r:max(0,min(last["api"],r["end"])-r["gpu"])),
                   common_ms=max(0,min(r["end"] for r in g)-max(r["gpu"] for r in g))/1000)


if __name__ == "__main__":
    writer = None
    for folder in sys.argv[1:]:
        for row in analyze(Path(folder)):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow({k:round(v,5) if type(v) is float else v for k,v in row.items()})
            sys.stdout.flush()
