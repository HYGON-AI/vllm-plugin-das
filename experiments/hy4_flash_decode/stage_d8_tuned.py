# SPDX-License-Identifier: Apache-2.0
"""Stage a private DP8 decode tree after per-machine rocBLAS qualification."""

import json
import sys
from pathlib import Path

from stage_d8_peer import ROOT, change, checked
from stage_decode_h16 import stage

SHAPES = {"router": (512, 3072), "latent_up": (3072, 1536), "latent_down": (1536, 3072)}
PIN_BIND = "d6aa02706d1bfdedf8925cbe42696be2ae23c228eccc6218cab73eb3d9ec861b"
PIN_ROC = "0a7d2ca9fcc60a63b94b304c810ac7c79bdc484b2fd32c8ba0b9952743cb31ab"
PIN_MODEL = "08696661d86c04f0f8f193aab7b924aa44499ad28bd68bfb36b7552f9d161bdb"
PIN_CAND = "7fea32f85b5ae273968c59f6dc58a210494a34fbd5c8119423425dfb93e5e9b6"


def select(rows, allowed=(6, 12, 18, 24, 30, 36, 42, 48), *, max_rows=128):
    if max_rows not in (128, 384):
        raise ValueError("Unqualified row limit")
    fastest = {}
    for r in rows:
        op, m = r["op"], r["m"]
        if (
            r.get("exact") is not True
            or r.get("layers") != 41
            or r.get("checks") != 164
            or op not in SHAPES
            or (r["n"], r["k"]) != SHAPES[op]
            or m not in allowed
            or type(m) is not int
            or not 1 <= m <= max_rows
            or r["layout"] not in ("NN", "TN")
            or type(r["solution"]) is not int
            or r["solution"] <= 0
            or not 0 < r["new"] < r["old"] * 0.95
        ):
            continue
        key = (op, m)
        if key not in fastest or r["new"] < fastest[key]["new"]:
            fastest[key] = r
    return {
        key: (r["n"], r["k"], r["layout"], r["solution"])
        for key, r in sorted(fastest.items())
    }


def controls(work):
    from stage_decode_h16 import SHELL

    ep256 = checked(
        work / "epq256_candidate.py",
        "41dadf1e90b0c7acf2a272d342ef01fd2b02ab5e80f865a6d0a24dc4493cf3cd",
    ).decode()
    ep1m = checked(
        work / "epq1m_candidate.py",
        "684cf92ee24bd072c6f057dfd54d77c659880cb30a008a22df2e31a44bcb4c0c",
    ).decode()
    script = checked(work / "god8native30.sh", SHELL).decode()

    def active(code):
        anchor = '        "--max-num-seqs",'
        return change(code, anchor, '        "--max-num-active-seqs", "2",\n' + anchor)

    base = change(script, "$PWD/d8verified", "$PWD/d8tuned")
    return {
        "god8tuned.sh": change(base, " epq256_candidate.py ", " d8tuned_candidate.py "),
        "d8tuned_candidate.py": active(change(ep256, '"327680"', '"262144"')),
        "god8tuned1m.sh": change(
            base, " epq256_candidate.py ", " d8tuned1m_candidate.py "
        ),
        "d8tuned1m_candidate.py": active(ep1m),
    }


def main(work):
    folder = work.parent / "tune80"
    rules = select(
        json.loads(line)
        for f in sorted(folder.glob("retest*.jsonl"))
        for line in f.read_text().splitlines()
    )
    if not all((k, 12) in rules for k in ("router", "latent_up")):
        raise ValueError("No local 12-row wins")
    lib = folder / "roc.so"
    if lib.is_symlink() or not lib.is_file():
        raise FileNotFoundError(lib)
    binding = (
        checked(folder / "bind80.py", PIN_BIND)
        .decode()
        .split("@torch.library.custom_op('hy41_d80::qkv'")[0]
    )
    binding = change(binding, "        layer.self_attn._use_d80=True\n", "")
    roc = checked(folder / "roc80.py", PIN_ROC).decode()
    roc = change(
        roc,
        """    file=Path(__file__).with_name('roc.so')
    if not file.exists():file=Path('/workspace/d80/roc.so')""",
        "    file=Path(" + repr(str(lib)) + ")",
    )
    body = checked(work / "d8verified" / ROOT / "model.py", PIN_MODEL).decode()
    anchor = "        self._prepare_fused_ihc_weights()"
    body = change(
        body,
        anchor,
        anchor
        + """
        from .bind80 import bind
        bind(self.layers)""",
    )
    launchers = controls(work)
    import hashlib

    if (
        hashlib.sha256(launchers["d8tuned_candidate.py"].encode()).hexdigest()
        != PIN_CAND
    ):
        raise ValueError("Unrecognized DP8 control")
    files = {
        "bind80.py": binding,
        "plan80.py": "RULES=" + repr(rules) + "\n",
        "roc80.py": roc,
        "model.py": body,
    }
    for name, code in files.items():
        compile(code, name, "exec")
    for name in launchers:
        f = work / name
        if f.exists() or f.is_symlink():
            raise FileExistsError(f)
    stage(work, "d8tuned")
    for name, code in files.items():
        f = work / "d8tuned" / ROOT / name
        if f.is_symlink() or (name != "model.py" and f.exists()):
            raise FileExistsError(f)
        f.write_text(code)
    for name, code in launchers.items():
        with (work / name).open("x") as output:
            output.write(code)
    print("Local verified rules", len(rules), rules)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
