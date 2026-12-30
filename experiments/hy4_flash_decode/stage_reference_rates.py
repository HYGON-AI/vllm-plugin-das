# SPDX-License-Identifier: Apache-2.0
"""Stage separate DFly5 deployments for the two reference acceptance rates."""

import argparse
import shutil
from pathlib import Path

from stage_d8_peer import ROOT, change, checked
from stage_ep8_control import PINS as EP_PINS

RATES = {"256k": ("q256", 6915), "1m": ("q1m", 6084)}
SOURCES = {
    "tp": {
        "candidate": "ce3123dbc1a7ab8d8d7bafa23e80a8da0324b4c7589c35d1487ed509379a9ea4",
        "replay_big": "074350e4182431cd69554cd00e0b9dae449b47e55f3f101c3615ee8c90e11948",
    },
    "ep": {k: EP_PINS[f"ep60_{k}.py"] for k in ("candidate", "replay_big")},
}


def update(code, bucket, kind):
    _, bps = RATES[bucket]
    length = str(1 + 5 * bps / 10000)
    if kind == "candidate":
        return change(
            code,
            '"synthetic_acceptance_length": 4.0',
            '"synthetic_acceptance_length": ' + length,
        )
    if kind == "config":
        return change(
            change(
                code,
                "self.synthetic_acceptance_length == 4.0",
                "self.synthetic_acceptance_length == " + length,
            ),
            'DFly5 length 4"',
            "DFly5 length " + length + '"',
        )
    if kind != "replay_big":
        raise ValueError(kind)
    for old, new in [
        (
            'spec["synthetic_acceptance_length"] == 4.0',
            'spec["synthetic_acceptance_length"] == ' + length,
        ),
        (
            "Expected synthetic DFly5 length 4",
            "Expected synthetic DFly5 length " + length,
        ),
        ("DFly5 60%", f"DFly5 {bps / 100:.2f}%"),
        ("target_acceptance=0.60", f"target_acceptance={bps / 10000:.4f}"),
    ]:
        code = change(code, old, new)
    return code


def build(work, layout):
    prefix = {"tp": "s60", "ep": "ep60"}[layout]
    sources = {
        k: checked(work / (prefix + "_" + k + ".py"), v).decode()
        for k, v in SOURCES[layout].items()
    }
    out = {}
    new_trees = []
    for bucket, (suffix, _) in RATES.items():
        for k, code in sources.items():
            out[work / (layout + suffix + "_" + k + ".py")] = update(code, bucket, k)
        if layout == "ep":
            continue
        before = work / "tp_synth60"
        dst = work / ("tp_" + suffix)
        new_trees.append((before, dst))
        out[dst / ROOT / "dfly_config.py"] = update(
            checked(
                before / ROOT / "dfly_config.py",
                "17793a462c3abc3e2f12bf5855e910a4e336981513d119e9c056ab98055f883a",
            ).decode(),
            bucket,
            "config",
        )
        checked(
            before / ROOT / "model.py",
            "d4ddf0c8304a06a7032980669c41324407c93461c0d1d956cbbc793d77d47423",
        )
        model = checked(
            work / "tp_ar430" / ROOT / "model.py",
            "067537a6b779584f7a4483640919821f5e2b4b4f56b5091460da582a7c1825b6",
        ).decode()
        out[dst / ROOT / "model.py"] = change(
            model,
            "spec.num_speculative_tokens in (2, 3)",
            'spec.num_speculative_tokens == 5 and spec.rejection_sample_method == "synthetic"',
        )
        script = checked(
            work / "gos60.sh",
            "7513d1a8268f5d18dff63a5ebbeb4c2388eb0d216ef13b3a8c8404f3d91496b0",
        ).decode()
        out[work / ("go" + suffix + ".sh")] = change(
            change(script, "tp_synth60", "tp_" + suffix),
            "s60_candidate.py",
            "tp" + suffix + "_candidate.py",
        )
    for path, code in out.items():
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        if path.suffix == ".py":
            compile(code, str(path), "exec")
    for source, dest in new_trees:
        if dest.exists() or dest.is_symlink() or source.resolve() != source:
            raise FileExistsError(dest)
    for source, dest in new_trees:
        shutil.copytree(source, dest, symlinks=True)
    for path, code in out.items():
        path.write_text(code)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("layout", choices=("tp", "ep"))
    args = ap.parse_args()
    build(args.work.resolve(), args.layout)
