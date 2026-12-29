# SPDX-License-Identifier: Apache-2.0
"""Apply a single trial after serve.py has verified the original plugin."""
import hashlib
import json
from pathlib import Path
import shutil

from head.stage import stage as stage_head
from . import adapt, adapt_idx

MODEL = Path("hcu_vllm_das/models/hy_v4_flash")


def stage(src, dest, variant, trial):
    if variant not in {"t34", "matched", "combo_matched"}:
        raise ValueError("Use a t34, matched or combo_matched producer")
    if dest.exists() or src.resolve() in dest.resolve().parents:
        raise ValueError("Use an independent new destination")
    env = {}
    if trial in ("head", "head-engram", "head-indexpool") and variant == "t34":
        stage_head(src, dest)
        env["HY4_P_HEAD_WORKSPACE"] = "1"
        if trial == "head-engram":
            adapt.apply(dest / MODEL)
            env["HY4_P_ENGRAM_FUSE29"] = "1"
        elif trial == "head-indexpool":
            adapt_idx.apply(dest / MODEL)
            env["HY4_P_EXPAND29"] = "1"
    elif trial == "indexpool":
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        adapt_idx.apply(dest / MODEL)
        env["HY4_P_EXPAND29"] = "1"
    else:
        raise ValueError("Incompatible trial and producer")
    hashes = {
        str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(dest.rglob("*")) if p.is_file()
    }
    manifest = dict(variant=variant, trial=trial, env=env, hashes=hashes)
    dest.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    return dest, env
