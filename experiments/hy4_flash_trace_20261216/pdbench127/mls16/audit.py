"""Summarize only the expected shape fields in saved 20261217 device diagnostics."""
import csv
import json
from pathlib import Path
import re
import struct
import sys

from flash_ref import E, H, K, LOCAL, WORLD, TRACE_ROWS, require

PARAMS = re.compile(
    r'kernel name: [^\n]*w4a8_mls_fused_kernel[^\n]*\n[^\n]*ARGS: size: (\d+)[^\n]*\n'
    r'\s*((?:[a-fA-F0-9]{2}\s+)+)'
)


def capacity(tokens, seqs):
    # For this PCP16 path with moe.max_num_tokens >= bound. The plugin
    # aligns to 4 first and the pinned wheel rounds up to 64.
    require(tokens > 0 and seqs > 0, "invalid scheduler dimensions")
    local = min(tokens, (tokens + WORLD - 1) // WORLD + 2 * seqs)
    return (local + 63) // 64 * 64


def validate_record(record, rank, cap):
    require(len(record) == 480, "unrecognized parameter length")
    # Empirical consistency check only. No published ABI or inference of
    # actual rows, layer, faulting instruction, or rank causality.
    dims = struct.unpack_from("<7I", record, 184)
    require(dims == (rank, WORLD, LOCAL, cap, H, H, K), "unexpected shape signature")
    require(struct.unpack_from("<f", record, 220)[0] == 10., "unexpected clamp signature")


def audit(folder, shapes):
    folder = Path(folder)
    run = json.loads((folder / "state.json").read_bytes())
    require((run["role"], run["phase"]) == ("p", "failed"), "expected failed P run")
    argv = run["argv"]
    def arg(name):
        require(argv.count(name) == 1, "ambiguous command")
        return int(argv[argv.index(name) + 1])
    budget = arg("--max-num-batched-tokens")
    seqs = arg("--max-num-seqs")
    require((budget, seqs, arg("--prefill-context-parallel-size")) == (40960, 1024, WORLD),
            "different launch settings")
    cap = capacity(budget, seqs)
    log = (folder / "server.log").read_text(errors="replace")
    require("HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION" in log, "unexpected failure")
    observed = re.findall(
        r"\[rank (\d+)\] SymmBuffer W4A8-MLS \(ipc, cached_combine=0\): P2P=([\d.]+) MB "
        r"\(2-slot ring\), Local=([\d.]+) MB \(1-slot\), ranks=16 experts=512 "
        fr"T_max={cap} topk=16 H=1536 IH=1536", log)
    require({int(r[0]) for r in observed} == set(range(WORLD)) and
            len({r[1:] for r in observed}) == 1, "workspace not confirmed on all ranks")
    owners = {}
    for entry in json.loads((folder / "ranks.json").read_bytes()):
        rank = int(entry["rank"])
        require(rank in range(WORLD) and owners.setdefault(entry["pid"], rank) == rank,
                "inconsistent rank map")
    per_rank = {}
    empty = 0
    for path in sorted((folder / "dumps").glob("*.txt")):
        if not path.stat().st_size:
            empty += 1
            continue
        text = path.read_text(errors="replace")
        rank = owners[path.name.split("_")[1]]
        count = len(re.findall(r"kernel name: [^\n]*w4a8_mls_fused_kernel", text))
        matches = PARAMS.findall(text)
        require(count and count == len(matches), "missing kernel records")
        for n, hex_data in matches:
            require(int(n) == 480, "unrecognized kernel record")
            validate_record(bytes.fromhex(hex_data), rank, cap)
        per_rank[rank] = per_rank.get(rank, 0) + count
    require(per_rank, "no diagnostic records")
    with Path(shapes).open() as f:
        rows = [int(r["pcp_padded_rows"]) for r in csv.DictReader(f)]
    require(set(TRACE_ROWS) <= set(rows), "replay includes unobserved rows")
    return dict(source="ef0832 startup failure", rank_records=per_rank,
                empty_dumps=empty, checked_parameter_records=sum(per_rank.values()),
                hypothesis_only=True, faulting_rows=None, root_cause=None,
                logged=dict(budget=budget, seqs=seqs, capacity=cap, ranks=WORLD,
                            p2p_mib=float(observed[0][1]), local_mib=float(observed[0][2])),
                old_trace=dict(samples=len(rows), max_padded_rows=max(rows),
                               distinct_rows=sorted(set(rows))),
                capacity_scenarios=[dict(max_num_seqs=c, capacity=capacity(budget, c),
                                         covers_old_samples=capacity(budget, c) >= max(rows))
                                    for c in (64, 128, 1024)])


if __name__ == "__main__":
    print(json.dumps(audit(*sys.argv[1:]), indent=2))
