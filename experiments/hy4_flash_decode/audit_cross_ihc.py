# SPDX-License-Identifier: Apache-2.0
"""Check rank-specific backbone and compiled partitions separately for TP4."""

import json
import re
from pathlib import Path


def check_layers(text, engram):
    if tuple(engram) != (2, 12, 22, 32):
        raise ValueError("Unexpected checkpoint boundaries")
    expected = {(i, "mlp") for i in range(42)}
    expected.update((i, "attn") for i in range(1, 42) if i + 1 not in engram)
    actual = []
    for line in text.splitlines():
        if (
            line.lstrip().startswith("#")
            or "torch.ops.vllm.hcu_hy4_d_ihc_chain(" not in line
        ):
            continue
        match = re.search(r"layers_modules_(\d+)_modules_hc_(attn|mlp)_layer", line)
        if match is None:
            raise ValueError("Unidentified chain")
        actual.append((int(match[1]), match[2]))
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Wrong layer or repeated iHC invocation")
    return len(actual)


def check(run, files):
    cfg = json.loads((run / "hf/config.json").read_text())
    layers = cfg["text_config"]["engram_layer_ids"]
    counts = {}
    for rank in range(4):
        key = f"cc/graphs/rank_{rank}_0/backbone/computation_graph.py"
        path = Path(run) / key
        if path.resolve(strict=True) != path.absolute():
            raise ValueError("Expected local rank graph")
        count = check_layers(path.read_text(), layers)
        device = f"cuda:{rank}"
        if files[key]["calls"] != count or files[key]["devices"] not in ([], [device]):
            raise ValueError("Wrong rank graph")
        compiled = [
            f
            for k, f in files.items()
            if "/inductor_cache/" in k and f["devices"] == [device] and f["calls"] > 0
        ]
        if not compiled:
            raise ValueError("No compiled partition on expected rank")
        counts[device] = {"chains": count, "compiled_files": len(compiled)}
    return counts
