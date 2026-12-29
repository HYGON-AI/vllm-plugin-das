# SPDX-License-Identifier: Apache-2.0
"""Isolated DSA query packing trial from the TP4 rotation snapshot."""

import argparse
import hashlib
import shutil
import textwrap
from pathlib import Path

import stage_pool_write as pool
from stage_ihc import ROOT, check
from stage_pool_write import PINS
from stage_score_bank import once

MODEL = "compressed_indexer.py"
BEGIN = "        quant_q = quant_q.view(torch.uint8)"
END = "        quant_q = quant_q[:, None]"
PROJ = "self.head_weight_projection(hidden_states)[0][:tokens]"
ENTRY = """        d_prepared = None
        d_head_weights = self.head_weight_projection(hidden_states)[0][:tokens]
        if (not use_g4 and not use_lightop and not use_aiter and not self.use_mx_scales
                and self.num_heads == 16 and heads == 32 and tokens <= 128
                and width * tokens <= self.logits_budget and km.pcp is None):
            from ._d_score_pack import try_pack
            d_prepared = try_pack(quant_q, d_head_weights, scales_q, km.block_table, owner, upper)
        if d_prepared is not None:
            quant_q, weights, d_table, d_lengths = d_prepared
        else:
"""
META = """            if not expand:
                table = score_table[owner[begin:end]]
            if not use_g4:
                lengths = bounds.clamp_min(1).int()[:, None].contiguous()
"""
REUSE = """            if d_prepared is not None:
                table, lengths = d_table[begin:end], d_lengths[begin:end]
            else:
"""


def rewrite(src):
    block = src[src.index(BEGIN) : src.index(END)]
    body = once(block, PROJ, "d_head_weights")
    src = once(src, block, ENTRY + textwrap.indent(body, "    "))
    return once(src, META, REUSE + textwrap.indent(META, "    "))


def stage(src, dst, *, packed_write=False):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Expected a fresh sibling")
    check(src / ROOT, PINS)
    edited = rewrite((src / ROOT / MODEL).read_text())
    compile(edited, MODEL, "exec")
    if packed_write:
        # Both edits are derived from the same checked rotation snapshot.
        pool.stage(src, dst)
    else:
        shutil.copytree(
            src,
            dst,
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    path = dst / ROOT / MODEL
    extra = path.with_name("_d_score_pack.py")
    with extra.open("xb") as f:
        f.write(Path(__file__).with_name("d_score_pack.py").read_bytes())
    path.write_text(edited)
    for item in (path, extra):
        print(item.name, hashlib.sha256(item.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    a = p.parse_args()
    stage(a.src, a.dst)
