# SPDX-License-Identifier: Apache-2.0
"""Stage new diagnostic trees alongside the original DFly5 builds. Never start a service."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from stage_d8_peer import ROOT, change, checked
from stage_reference_rates import RATES

SHARED = {
    "model.py": "0c43476c60432e925808dbbc5b320a23caaf775cf932cdaba84a1ba069155364",
    "flash_ihc_backend.py": "8fbcd14a6f1cadc47b78016f4d0d23addf8d7cce5f9739c7aec4f21cd9af6719",
    "quantization.py": "ed3fd400560b0267fc8d783687430e9443a4262177d0bb12d3729a67bfdc4f11",
}
FILES = {
    "256k": (
        "f720d573e1fc1721d01fc99983fe0d77a088b75fcff6577fef80c56d6f4b0d6b",
        "117495df7effff783c9be1f7f707bf06b1de53051a2a8c65b0f122b2a13ad874",
        "129048d1c12f6bb4e10b2eb7d6580f44ae9924a4d93cdfaeb0aa157b81d97f7d",
        "c1948cd6fd09a728bbe91798a380661284c0f69d671e650b960408dff5396750",
    ),
    "1m": (
        "737119da0446581f3fabf6dac9893a3930b3afcedf147183440a104b43a4831b",
        "85caf2b0d8c40a432112cb7aea1fd16fce7d0dbde6c9a4bfee6a893f1fd53bda",
        "6346d7639ad6128ca312bce09504d0a25517fc4e1b45269d13b66d36abb78573",
        "5f4ca34875e1213bf368b427e7da9ec30342e6f5fadf869d4a38a54b5697862b",
    ),
}
BASE = (
    (4, 1536),
    (4, 3072),
    (12, 1536),
    (12, 3072),
    (24, 1536),
    (32, 3072),
    (48, 3072),
    (64, 1536),
    (64, 3072),
)
AR6 = tuple(sorted((*BASE, *((m, n) for m in (6, 18, 36) for n in (1536, 3072)))))
NATIVE = "HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS=1 HCU_HY4_FLASH_LL_ACTIVATION_WORKERS=16 HCU_HY4_FLASH_LL_GEMM_HINT=16"


def update(text, name, bucket, k):
    if k not in (5, 7, 9, 11):
        raise ValueError(k)
    _, bps = RATES[bucket]
    if name == "candidate.py" and bucket == "256k":
        text = change(text, '"327680"', '"262144"')
    if k == 5:
        return change(text, str(BASE), str(AR6)) if name == "model.py" else text
    if name in ("model.py", "flash_ihc_backend.py"):
        text = change(
            text,
            "spec.num_speculative_tokens == 5",
            f"spec.num_speculative_tokens == {k}",
        )
    elif name == "dfly_config.py":
        text = change(
            text, "and not ep_graph and n == 5", "and not ep_graph and n == " + str(k)
        )
    elif name == "quantization.py":
        text = change(text, "(2, 3, 5)", f"(2, 3, 5, {k})")
    elif name == "candidate.py":
        text = change(text, '(4,1,False,5,"greedy")', f'(4,1,False,{k},"greedy")')
        text = change(
            text,
            "Supported draft counts are 2, 3 and 5",
            f"Supported draft counts are 2, 3, 5 and {k}",
        )
        text = change(text, "default=5)", f"default={k})")
        text = text.replace("(2, 3, 5)", f"(2, 3, 5, {k})")
    elif name == "replay_big.py":
        text = change(
            text,
            'spec["num_speculative_tokens"] == 5',
            f'spec["num_speculative_tokens"] == {k}',
        )
    else:
        raise ValueError(name)
    return text.replace("DFly5", f"DFly{k}").replace(
        str(1 + 5 * bps / 10000), str(1 + k * bps / 10000)
    )


def make_plan(work, bucket, k):
    suffix = RATES[bucket][0]
    name = ("ar6q" if k == 5 else f"k{k}q") + ("1m" if bucket == "1m" else "")
    src = work / ("tp_" + suffix)
    dst = work / ("tp_" + name)
    config, candidate, replay, launch = FILES[bucket]
    outputs = {}
    for file, digest in {**SHARED, "dfly_config.py": config}.items():
        text = checked(src / ROOT / file, digest).decode()
        after = update(text, file, bucket, k)
        if text != after:
            outputs[dst / ROOT / file] = after
    for file, digest in (("candidate.py", candidate), ("replay_big.py", replay)):
        text = checked(work / f"tp{suffix}_{file}", digest).decode()
        outputs[work / f"{name}_{file}"] = update(text, file, bucket, k)
    run = checked(work / f"go{suffix}.sh", launch).decode()
    outputs[work / f"go{name}.sh"] = change(
        change(run, "tp_" + suffix, "tp_" + name),
        f"tp{suffix}_candidate",
        name + "_candidate",
    )
    for path, content in outputs.items():
        if path.suffix == ".py":
            compile(content, str(path), "exec")
    return src, dst, outputs


def native(work):
    script = checked(
        work / "god8verified.sh",
        "23e8addc741347894b9b16628720209a5d7f5ea15eed00900b15d46a4b8c0faa",
    ).decode()
    return change(
        script,
        " env HCU_HY4_FLASH_TUNE_IHC_PRE=1",
        " env " + NATIVE + " HCU_HY4_FLASH_TUNE_IHC_PRE=1",
    )


def stage(work, bucket, k):
    src, dst, outputs = make_plan(work, bucket, k)
    for p in [dst, *outputs]:
        if p.exists() or p.is_symlink():
            raise FileExistsError(p)
    shutil.copytree(src, dst, symlinks=True)
    for p, content in outputs.items():
        if p.resolve() != p.absolute():
            raise ValueError(p)
        if dst in p.parents:
            p.write_text(content)
        else:
            with p.open("x") as fh:
                fh.write(content)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("variant", choices=["native", "tp"])
    p.add_argument("--bucket", choices=list(RATES), default="256k")
    p.add_argument("--drafts", type=int, choices=(5, 7, 9, 11), default=5)
    args = p.parse_args()
    if args.variant == "native":
        if args.bucket != "256k" or args.drafts != 5:
            p.error("native is only for 256k DFly5")
        text = native(args.work.resolve())
        with (args.work / "god8native30.sh").open("x") as fh:
            fh.write(text)
    else:
        stage(args.work.resolve(), args.bucket, args.drafts)
