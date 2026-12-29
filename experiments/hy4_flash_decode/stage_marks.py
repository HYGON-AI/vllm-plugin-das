# SPDX-License-Identifier: Apache-2.0
"""Instrument only a private, disposable copy of the TP4 DFly3 SWA trial."""

import argparse
import hashlib
import shutil
from pathlib import Path

from stage_ihc import ROOT, check
from stage_score_bank import PINS as ORIGINAL
from stage_score_bank import once

PINS = {
    **ORIGINAL,
    "attention.py": "ddab50a6afba4fe32a91f96f5b6cddf09062716d30331ed3130df0e9a947de07",
    "dfly_speculator.py": "3f5a98f8f5d1e982f6bfa25684a75bfcc4aac58d6254ec0e0718862a6a80d02c",
    "aiter_w4a8_moe.py": "87ee87410762538f9cd06aacb3a0ca8fc086c7707be4f9d77d55ba09c096f46d",
    "flash_ihc_backend.py": "0ffaa509cf57990a97d016fa475f38d356c6ea9f85d5b459be93d396241b38f3",
    "fused_routing.py": "671b5e910045da6b8645062162ef7ae1dbd0cb5823abe221794b64f5f49bdbe3",
}


def before(src, anchor, body):
    space = anchor[: len(anchor) - len(anchor.lstrip())]
    return once(src, anchor, space + body.replace("\n", "\n" + space) + "\n" + anchor)


def edits(load):
    result = {}
    a = before(
        load("attention.py"),
        "    owner._indexer_and_attn(",
        'from .decode_marks import mark\nmark("index", hidden_states, layer_name)',
    )
    a = before(
        a,
        "        out.copy_(self.mla_attn(",
        'from .decode_marks import mark\nmark("mla", q)',
    )
    result["attention.py"] = before(
        a,
        "\n\ndef _flash_indexer_and_attn_fake(",
        '    mark("attn_out", hidden_states)',
    )
    h = before(
        load("flash_ihc_backend.py"),
        "    return rounded_chain(",
        'from .decode_marks import mark\nmark("chain", x)',
    )
    h = once(h, "    return rounded_chain(", "    y = rounded_chain(")
    h = before(h, "\n\ndef _d_fake(", "    mark('chain_done', x)\n    return y")
    h = once(
        h,
        "    return triton_ihc_post(x, residual, gates)",
        """    from .decode_marks import mark
    mark("post", x)
    y = triton_ihc_post(x, residual, gates)
    mark("post_done", x)
    return y""",
    )
    result["flash_ihc_backend.py"] = h
    g = before(
        load("fused_routing.py"),
        "    self._hcu_flash_fused_gate(",
        'from .decode_marks import mark\nmark("route", router_logits)',
    )
    result["fused_routing.py"] = before(
        g, "    return weights, ids", 'mark("route_done", router_logits)'
    )
    m = before(
        load("aiter_w4a8_moe.py"),
        "        experts = layer.w13_weight_packed.shape[0]\n        torch._assert_async",
        'from .decode_marks import mark\nmark("prepare", x)',
    )
    m = before(
        m,
        "            result = self._api.execute(\n                values, *native_weights, weights, ids,\n                moe_config=",
        'mark("experts", x)',
    )
    result["aiter_w4a8_moe.py"] = before(
        m, "        return torch.where(active, result, 0)", 'mark("experts_done", x)'
    )
    idx = load("compressed_indexer.py")
    for anchor, label in [
        ("        if raw.shape[0]:", "pool"),
        ("        write_tails(", "tail"),
        ("        query = self.query_projection(", "query"),
        ("        for begin in range(0, tokens, chunk):", "mqa"),
        ("            recalled = select_groups(", "topk"),
        ("            output[begin:end].copy_(", "expand"),
    ]:
        idx = before(
            idx,
            anchor,
            f'from .decode_marks import mark\nmark("{label}", hidden_states)',
        )
    result["compressed_indexer.py"] = idx
    result["dfly_speculator.py"] = before(
        load("dfly_speculator.py"),
        "        # Core's dummy target step is capped",
        "from .decode_marks import snapshot\nsnapshot(input_batch, dummy_run, is_profile)",
    )
    for f, s in result.items():
        compile(s, f, "exec")
    return result


def stage(src, dst):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Need an independent destination")
    check(src / ROOT, PINS)
    updates = edits(lambda f: (src / ROOT / f).read_text())
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    with (dst / ROOT / "decode_marks.py").open("xb") as f:
        f.write(Path(__file__).with_name("decode_marks.py").read_bytes())
    for f, body in updates.items():
        (dst / ROOT / f).write_text(body)
        print(f, hashlib.sha256(body.encode()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    args = p.parse_args()
    stage(args.src, args.dst)
