#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build and verify HY4 Flash fast4 using a local LightOp checkout.

No network, package installation, model startup, or modifications to either
source tree. An isolated staged package is produced only after verification.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MODEL = Path("hcu_vllm_das/models/hy_v4_flash")
REV = "911fcd600023a7f440af68d8173c266448548df4"
HEADER = "csrc/kernels/topk/adaptive_topk.h"
HEADER_SHA = "762ea996c15fa230391cee8be258e53d80a86947019ca17c9505fdc78314a5ff"
WRAPPER = "3a618a5275d3bcc37fc594dca32db97a71019ebd82023eeff806024c4a710a62"
CONTROL = "cc5b521876e3aa13f8bd7a9fdf9297da26fcab83cc250bda921e6df189f5122d"
INTEGRATED = "8592d300f0e6ac5b24e850528306e3a68cbed109f9dc536ae01ef24b5bb45e0c"
SINGLE = "8dc63c0c7dc16d9989e12da1c67a2e2725888e1c0c6ce3bc235ea14aa464250d"
REFERENCE_LIB = "c6135fff90740b61345f95f2965aabf73d849ca40e129721c3a4631748eaad0a"
LIBNAME = "libhy4_top512_qualified.so"
DISPATCH = ("    if _try_fast4(scores,lengths,offsets,indices,output,topk_transform_ragged_v2):\n"
            "        return output\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git_header(repo):
    """Use a git object, regardless of any changes in the checkout."""
    prefix = ["git", "--no-replace-objects", "-C", str(repo)]
    obj = subprocess.check_output(prefix + ["rev-parse", "--verify", REV + "^{commit}"])
    require(obj.decode().strip() == REV, "Wrong LightOp revision")
    data = subprocess.check_output(prefix + ["cat-file", "blob", f"{REV}:{HEADER}"])
    require(digest(data) == HEADER_SHA, "LightOp header mismatch")
    return data


def consumer(src):
    model = src / MODEL
    entry = model / "mqa_rank_top511.py"
    triton = model / "top511_single.py"
    for p, pin in ((entry, INTEGRATED), (triton, SINGLE)):
        require(p.resolve() == p and sha(p) == pin, f"Need pinned source {p.name}")
    runtime = entry.read_text()
    # Keep the comparison independent from a preinstalled fast4 library.
    before, marker, after = runtime.partition("\n\nimport ctypes\n")
    require(marker and REFERENCE_LIB in after and before.count(DISPATCH) == 1,
            "Unexpected fast4 dispatch")
    control = before.replace(DISPATCH, "")
    require(digest(control.encode()) == CONTROL, "Control recovery failed")
    return runtime, control, triton


def build(repo, out, compiler):
    wrapper = HERE / "topk_hip.hip"
    require(sha(wrapper) == WRAPPER, "Wrapper changed")
    header = git_header(repo)
    compiler = shutil.which(compiler)
    require(compiler, "Provide --compiler /path/to/aicc")
    out.mkdir()
    flags = ["-O3", "-std=c++20", "-shared", "-fPIC", "-DUSE_ROCM=1",
             "--offload-arch=gfx938", "-Rpass-analysis=kernel-resource-usage",
             "topk_hip.hip", "-o", "libtopk.so"]
    env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    # Keep the third-party header transient, never in the staged package.
    with tempfile.TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp)
        (tmp / "adaptive_topk.h").write_bytes(header)
        shutil.copyfile(wrapper, tmp / wrapper.name)
        with (out / "compile.log").open("xb") as log:
            subprocess.run([compiler, *flags], cwd=tmp, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=300)
        shutil.copyfile(tmp / "libtopk.so", out / "libtopk.so")
    lib_sha = sha(out / "libtopk.so")
    record = dict(lightop_rev=REV, header_sha=HEADER_SHA, wrapper_sha=WRAPPER,
                  compiler=compiler, flags=flags, library_sha=lib_sha, rc=0,
                  reference_binary_match=lib_sha == REFERENCE_LIB)
    (out / "build.json").write_text(json.dumps(record, indent=2))
    print(f"Compiled {lib_sha}  reference_binary_match={lib_sha == REFERENCE_LIB}", flush=True)
    return record


def probe(out, control, triton):
    env = dict(os.environ, HCU_HY4_FLASH_TOP512_FAST4="0",
               TRITON_CACHE_DIR=str(out / "triton_cache"), PYTHONDONTWRITEBYTECODE="1")
    # Both probes import the exact Triton candidate from the checked-out
    # adapter, without importing the whole plugin or mutating PYTHONPATH.
    with tempfile.TemporaryDirectory(dir=out) as temp:
        root = Path(temp)
        (root / MODEL).mkdir(parents=True)
        (root / MODEL / "mqa_rank_top511.py").write_text(control)
        shutil.copyfile(triton, root / "top511_single.py")
        for script, args in (("probe_top511.py", [root, out / "top511.json"]),
                             ("probe_lightop.py", [root, out / "build", out / "lightop_topk.json"])):
            shutil.copyfile(HERE / script, root / script)
            subprocess.run([sys.executable, "-B", "-u", str(root / script), *map(str, args)],
                           cwd=root, env=env, check=True)


def verify(build_info, a, b):
    require(build_info["rc"] == 0 and build_info["wrapper_sha"] == WRAPPER
            and build_info["header_sha"] == HEADER_SHA and build_info["lightop_rev"] == REV,
            "Invalid build metadata")
    require(a["complete"] and b["complete"] and a["build"] == build_info
            and a["control"] == b["control_sha"] == CONTROL and b["kernel_sha"] == SINGLE
            and a["arch"].split(":")[0] == "gfx938" and a["arch"] == b["arch"]
            and a["torch"] == b["torch"], "Incomplete or mismatched probes")
    require(len(a["cases"]) == 11 and "fast4" in a["exact"], "Missing fast4 cases")
    for c in a["cases"]:
        v = c["checks"]["fast4"]
        require(len(v) == 3 and all(t["diff511"] == t["diff512"] == 0 for t in v),
                "Top512 or ordered Top511 mismatch")
    require(len(b["cases"]) == 5 and set(b["edges"]) ==
            {"lightop", "permuted", "duplicates", "mixed"}, "Missing Top511 cases")
    for c in b["cases"]:
        v = c["checks"]["m1w4"]
        require(v["diff"] == v["replay0"] == v["replay1"] == 0, "Replay mismatch")
    require(all(v["m1w4"]["diff"] == 0 for v in b["edges"].values()), "Edge mismatch")


def stage(src, out, build_info):
    verify(build_info, json.loads((out / "lightop_topk.json").read_text()),
           json.loads((out / "top511.json").read_text()))
    lib = out / "build/libtopk.so"
    require(sha(lib) == build_info["library_sha"], "Library changed after probe")
    runtime, _, _ = consumer(src)
    require(runtime.count(REFERENCE_LIB) == 1, "Unexpected library pin")
    updated = runtime.replace(REFERENCE_LIB, build_info["library_sha"])
    target = out / "src"
    require(not target.exists() and not target.is_symlink(), "Output exists")
    with tempfile.TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp) / "src"
        shutil.copytree(src / "hcu_vllm_das", tmp / "hcu_vllm_das", symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", LIBNAME))
        consumer(tmp)
        (tmp / MODEL / "mqa_rank_top511.py").write_text(updated)
        shutil.copyfile(lib, tmp / MODEL / LIBNAME)
        require(sha(tmp / MODEL / LIBNAME) == build_info["library_sha"], "Library copy failed")
        tmp.rename(target)
    print("Validated overlay:", target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True, help="directory containing hcu_vllm_das")
    p.add_argument("--lightop-root", type=Path, required=True, help="local HYGON-AI/lightop git clone")
    p.add_argument("--work-dir", type=Path, required=True, help="new directory outside both repositories")
    p.add_argument("--compiler", default="aicc")
    p.add_argument("--build-only", action="store_true", help="CPU compile only, no usable overlay")
    opts = p.parse_args()
    src = opts.src.resolve(strict=True)
    repo = opts.lightop_root.resolve(strict=True)
    out = opts.work_dir.resolve()
    require(not opts.work_dir.is_symlink() and not out.exists()
            and src not in out.parents and repo not in out.parents,
            "Use a fresh work directory outside the source trees")
    _, control, triton = consumer(src)
    out.mkdir(parents=True)
    info = build(repo, out / "build", opts.compiler)
    if not opts.build_only:
        probe(out, control, triton)
        stage(src, out, info)


if __name__ == "__main__":
    main()
