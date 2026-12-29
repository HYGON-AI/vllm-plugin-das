# SPDX-License-Identifier: Apache-2.0
"""Branch from the stable TP4 tree for one-, two- and eight-device MoE checks."""

import argparse
import csv
import hashlib
import shutil
from pathlib import Path

from stage_moe import TABLE, verify

FILES = {
    "quantization.py": "951b97ca91b9868871bdc9586f9de12ad1f784a228e9fcae31a100de713de040",
    "fused_routing.py": "671b5e910045da6b8645062162ef7ae1dbd0cb5823abe221794b64f5f49bdbe3",
    "hy4_n384.py": "60f65fb5240619a8b9e3425ece0314da8c083f6a426b232bd72e867750be848f",
    "aiter_w4a8_moe.py": "87ee87410762538f9cd06aacb3a0ca8fc086c7707be4f9d77d55ba09c096f46d",
    TABLE: "7efa8809661a49bcd33170395a40faf5d4686c88363517b90114f2c256046107",
}
DIGESTS = {
    192: "fb2127d54a5bc44bb925c0ef07cf0f40e882dbaa2579f31b8f257b5e1e8ff10e",
    768: "5bd928c084e3f05786e31866d19ab4c28bc306ed447a06c92a97e64c1ac2557a",
    1536: "0160769c92d8ba97ff7ab81f650220eed8fb6539d883f0a7478b7ea6151928b1",
}
BASE = Path("hcu_vllm_das/models/hy_v4_flash")


def table(n):
    p = Path(__file__).with_name(f"n{n}.csv")
    verify(p, DIGESTS[n])
    with p.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if (
            row["arch"],
            row["cu_num"],
            row["inter_dim"],
            row["expert"],
            row["model_dim"],
            row["topk"],
            row["indtype"],
            row["quant_type"],
        ) != (
            "gfx938",
            "64",
            str(n),
            "512",
            "1536",
            "16",
            "torch.bfloat16",
            "int8_w4a8_channel",
        ):
            raise ValueError(row)
    tokens = [int(x["token"]) for x in rows]
    if sorted(set(tokens)) != tokens or tokens[0] != 1 or tokens[-1] < 512:
        raise ValueError(tokens)
    return p


def stage(src, dst, tp):
    if tp not in (1, 2, 8):
        raise ValueError("Need a pure TP1, TP2 or TP8 topology")
    src = src.resolve(strict=True)
    if dst.exists() or src in dst.resolve().parents:
        raise ValueError("Use a fresh external path")
    n = 1536 // tp
    p = table(n)
    for name, digest in FILES.items():
        f = src / BASE / name
        if f.resolve() != f:
            raise ValueError(f)
        verify(f, digest)
    edits = {}

    def edit(name, old, new):
        s = edits.get(name, (src / BASE / name).read_text())
        if s.count(old) != 1:
            raise ValueError(old)
        edits[name] = s.replace(old, new)

    edit(
        "quantization.py",
        "parallel.tensor_parallel_size in (2, 4, 8)",
        f"parallel.tensor_parallel_size == {tp}",
    )
    edit("fused_routing.py", "in ((4, 1), (2, 2))", f"== ({tp}, 1)")
    # Use a distinct module name for the AITER selector. Keep its dtype,
    # device, input width and expert count guards unchanged.
    old = "hy4_n384.py"
    edit(old, FILES[TABLE], DIGESTS[n])
    edit(old, "(512, 384,", f"(512, {n},")
    edit(
        "aiter_w4a8_moe.py",
        "from .hy4_n384 import install",
        f"from .hy4_n{n} import install",
    )
    edits[f"hy4_n{n}.py"] = (
        edits.pop(old)
        .replace("hy4_n384", f"hy4_n{n}")
        .replace("N384", f"N{n}")
        .replace("TP4 / TP2-DP2", f"TP{tp}")
    )
    for name, body in edits.items():
        compile(body, name, "exec")
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    (dst / BASE / old).unlink()
    for name, body in edits.items():
        target = dst / BASE / name
        if target.is_symlink():
            raise ValueError(target)
        target.write_text(body)
    shutil.copyfile(p, dst / BASE / TABLE)
    print(tp, n, hashlib.sha256((dst / BASE / TABLE).read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("src", type=Path)
    cli.add_argument("dst", type=Path)
    cli.add_argument("--tp", type=int, choices=[1, 2, 8], required=True)
    args = cli.parse_args()
    stage(args.src, args.dst, args.tp)
