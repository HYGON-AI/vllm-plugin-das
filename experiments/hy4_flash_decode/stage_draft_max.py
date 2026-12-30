# SPDX-License-Identifier: Apache-2.0
"""Make an isolated TP4 candidate after an exact four-rank selection benchmark."""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from statistics import median

from bench_draft_max import cases
from stage_d8_peer import ROOT, change, checked

DRAFT = "b3a59d8ccfcbd38c65d100429d275b1c30dd22fd5003caaa8f1060a5258a8881"
PROC = "895f13753feb1e7a13c783bb43cb980593801bb092742894ce178acc44d311ec"
SPEC = "3f5a98f8f5d1e982f6bfa25684a75bfcc4aac58d6254ec0e0718862a6a80d02c"
ROWS = (1, 2, 4, 8, 16, 24, 32, 48, 64)


def select(reports):
    """Use a tested row count only, and demand a robust win over its original path."""
    if [r["rows"] for r in reports] != list(ROWS):
        raise ValueError("Missing TP4 rows")
    table = {}
    for r in reports:
        m = r["rows"]
        cfg = {f"tile{b}x{w}_pack{int(p)}": (b, p, w) for b, p, w in cases(m)}
        raw = r["raw_us"]
        if r["checks"] != 16 or set(raw) != set(cfg) | {"full", "partial"}:
            raise ValueError("Missing checks or variants")
        ref = "partial" if m <= 16 else "full"
        costs = {}
        for name, vals in raw.items():
            if len(vals) != 9 or not all(
                math.isfinite(x) and 0 < x < 100000 for x in vals
            ):
                raise ValueError("Timing record")
            costs[name] = median(vals)
        valid = []
        for name in [*cfg, "partial"]:
            if (
                costs[name] < 0.95 * costs[ref]
                and sum(t < b for t, b in zip(raw[name], raw[ref], strict=True)) >= 7
            ):
                valid.append(name)
        if valid:
            best = min(valid, key=lambda name: costs[name])
            table[m] = cfg.get(best, "partial")
    return table


BRANCH = """            # No logit correction, padding or stochastic path is changed.
            if (head.tp_size == 4 and head.org_vocab_size == 120832
                    and head.num_embeddings_per_partition == 30208
                    and hidden_states.is_cuda and hidden_states.ndim == 2
                    and processor.head_dtype == torch.float32
                    and not torch.compiler.is_compiling() and not torch.is_grad_enabled()
                    and not torch.is_autocast_enabled("cuda")):
                rows = hidden_states.shape[0]
                choice = __TABLE__.get(rows)
                if choice and choice != "partial":
                    from vllm.distributed import tensor_model_parallel_all_gather
                    from .draft_max import tile_max
                    offset = head.shard_indices.org_vocab_start_index
                    logits = processor._apply_head(head, hidden_states, None)
                    if torch.cuda.is_current_stream_capturing():
                        print("TP4_DRAFT_MAX", rows, choice, offset, flush=True)
                    return tile_max(logits, offset, tensor_model_parallel_all_gather, *choice)
            return reduce_top_tokens(head, hidden_states)
"""


def patch(body, table):
    if not table:
        raise ValueError("No validated winner")
    selected = tuple(sorted(x for x in table if x > 16))
    body = change(
        body,
        "and 1 <= hidden_states.shape[0] <= 16",
        "and (1 <= hidden_states.shape[0] <= 16 or (head is not None and head.tp_size == 4\n"
        f"                 and hidden_states.shape[0] in {selected!r} and head.org_vocab_size == 120832))",
    )
    return change(
        body,
        "            return reduce_top_tokens(head, hidden_states)\n",
        BRANCH.replace("__TABLE__", repr(table)),
    )


def stage(root, srcname, name, report):
    if not srcname.isalnum() or not name.isalnum():
        raise ValueError("Use local tree names")
    source = root / srcname
    d = source / ROOT
    checked(d / "local_head.py", PROC)
    checked(d / "dfly_speculator.py", SPEC)
    if (d / "draft_max.py").exists() or (d / "draft_max.py").is_symlink():
        raise FileExistsError("draft_max.py")
    kernel = Path(__file__).with_name("draft_max.py").read_bytes()
    bundle = json.loads(report.read_text())
    if bundle["sha256"] != hashlib.sha256(kernel).hexdigest():
        raise ValueError("Probe implementation changed")
    table = select(bundle["records"])
    body = patch(checked(d / "dfly.py", DRAFT).decode(), table)
    compile(body, "dfly.py", "exec")
    dest = root / name
    run = root / f"go{name}.sh"
    if dest.exists() or run.exists() or run.is_symlink():
        raise FileExistsError(name)
    cmd = change(
        (root / f"go{srcname}.sh").read_text(), "$PWD/" + srcname, "$PWD/" + name
    )
    shutil.copytree(
        source,
        dest,
        symlinks=True,
        ignore=shutil.ignore_patterns("triton_tmp_dir", "__pycache__", "*.pyc"),
    )
    (dest / ROOT / "dfly.py").write_text(body)
    (dest / ROOT / "draft_max.py").write_bytes(kernel)
    with run.open("x") as f:
        f.write(cmd)
    print(name, table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("srcname")
    p.add_argument("name")
    p.add_argument("report", type=Path)
    args = p.parse_args()
    stage(Path.cwd(), args.srcname, args.name, args.report)
