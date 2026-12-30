# SPDX-License-Identifier: Apache-2.0
"""Lower the EP8 MLA/IndexPool kernels to gfx938 code without creating a device context."""

import argparse
import hashlib
import importlib
import json
import os
import sys
import types
from pathlib import Path


def compile_cases(root):
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from stage_d8_peer import checked
    from stage_ep8_index import PINS

    checked(root / "indexpool_triton.py", PINS["indexpool_triton.py"])
    helper = types.ModuleType("vllm.triton_utils")
    helper.triton, helper.tl = triton, tl
    pkg = types.ModuleType("hy4_offline_check")
    pkg.__path__ = [str(Path(__file__).parent), str(root)]
    sys.modules[pkg.__name__] = pkg
    sys.modules[helper.__name__] = helper
    op = importlib.import_module("hy4_offline_check.ep8_index_op")
    slots = importlib.import_module("hy4_offline_check.ep8_slot_op")
    target = GPUTarget("hcu", "gfx938", 64)

    def build(fn, runtime, constants, warps):
        typesig = runtime.split()
        n = len(typesig)
        if isinstance(constants, dict):
            runtime_args = [a for a in fn.arg_names if a not in constants]
            if len(runtime_args) != n:
                raise ValueError(fn.arg_names)
            by_name = dict(zip(runtime_args, typesig))
            sig = {a: by_name.get(a, "constexpr") for a in fn.arg_names}
            constexprs = constants
        elif len(fn.arg_names) != n + len(constants):
            raise ValueError(fn.arg_names)
        else:
            sig = dict(zip(fn.arg_names, typesig + ["constexpr"] * len(constants)))
            constexprs = dict(zip(fn.arg_names[n:], constants))
        src = ASTSource(fn, signature=sig, constexprs=constexprs)
        so = triton.compile(
            src, target=target, options={"num_warps": warps, "enable_fp_fusion": False}
        )
        name = so.metadata.name
        binary = so.asm.get("hsaco")
        if not binary or so.metadata.target.arch != "gfx938":
            raise ValueError(f"Missing gfx938 executable for {name} {list(so.asm)}")
        summary = {
            "kernel": name,
            "constexprs": constexprs,
            "warp_size": so.metadata.target.warp_size,
            "shared": so.metadata.shared,
            "num_warps": so.metadata.num_warps,
            "code_size": len(binary),
            "sha256": hashlib.sha256(binary).hexdigest(),
        }
        print(json.dumps(summary), flush=True)
        return summary

    entries = []
    for axis in (0, 12):
        entries.append(build(op._phase, "*i64 *fp32 *fp32", (axis, 1), 1))
    common = "*bf16 *fp32 *fp32 *fp8e4nv *fp32"
    # Triton specializes None arguments.
    entries.append(
        build(op._transform, common, (None, None, None, None, 16, False, 0, 0, 0), 1)
    )
    for cols in [1024, 1280]:
        entries.append(
            build(
                op._transform,
                common + " *i32 *i32 *i64 *i1",
                (1, True, cols, 2015232, cols),
                1,
            )
        )
    for width in (512, 2048):
        for block, stride in [(64, 64), (128, 128), (256, 3072)]:
            entries.append(
                build(
                    slots._ep8_mla_slots,
                    "*i32 *i32 *i32 *i32 i32 i32 i32",
                    (block, stride, width, width),
                    4,
                )
            )
    from tempfile import TemporaryDirectory

    from stage_ep8_mask import SIGMOID, gate

    with TemporaryDirectory() as tmp:
        name = Path(tmp) / "gate_out.py"
        name.write_text(gate(checked(root / "sigmoid_gate.py", SIGMOID).decode()))
        pkg.__path__.append(tmp)
        op = importlib.import_module("hy4_offline_check.gate_out")
        for dtype in ("i32", "i64"):
            inputs = f"*fp32 *fp32 *fp32 *{dtype}"
            entries.append(
                build(
                    op._flash_sigmoid_gate,
                    inputs + " *i1",
                    {"SCALE": 1.0, "PRECOMPUTED": True},
                    4,
                )
            )
            entries.append(build(op._flash_sigmoid_gate, inputs, (1.0, True, None), 4))
    from ep8_act_op import _ep8_act_quant

    for k, block in [(1536, 2048), (8192, 8192), (16384, 16384)]:
        for precise in (True, False):
            for waves in (2, 4, 8):
                params = {
                    "K": k,
                    "BLOCK": block,
                    "SHARED": k == 1536,
                    "PRECISE": precise,
                }
                sig = "*bf16 *bf16 *i8 *fp32"
                if k == 1536:
                    params["G"] = None
                    sig = "*bf16 *i8 *fp32"
                entries.append(build(_ep8_act_quant, sig, params, waves))
    from ep8_rotary import _ep8_rotary
    from ep8_rotary_plan import CHOICES

    for heads in (32, 64):
        for tile, waves in CHOICES:
            for pos in ("*i32", "*i64"):
                sig = pos + " *bf16 *bf16 *bf16 *bf16 i32 i32 i32 i32"
                entries.append(build(_ep8_rotary, sig, (heads, tile), waves))
    return entries


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("result", type=Path)
    a = p.parse_args()
    if not all(
        os.environ.get(key) == ""
        for key in (
            "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
        )
    ):
        raise SystemExit("Hide all accelerators before this offline check")
    if a.result.exists():
        raise FileExistsError(a.result)
    rows = compile_cases(a.source.resolve(strict=True))
    with a.result.open("x") as f:
        json.dump(rows, f, allow_nan=False)
