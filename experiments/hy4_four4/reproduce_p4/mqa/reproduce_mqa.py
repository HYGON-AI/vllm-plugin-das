#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild and verify the paired MQA rank epilogue with a local authorized checkout."""
import argparse
from hashlib import sha256
from importlib import metadata, util
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
MODEL = Path("hcu_vllm_das/models/hy_v4_flash")
REVISION = "00880bd30d2a78ea94ca0ce9c8b799e917475eb0"
DIRS = ("csrc/include/", "csrc/arch/gfx938/paged_mqa_logits/",
        "csrc/arch/gfx936_gfx938_shared/include/")
INPUT_SHA = "756aaba62ca43d54c9fe6d40667a4612933ada8a172ebdace5ed11c27704eaa9"
HEADER = DIRS[1] + "paged_mqa_logits_prefill_fp8_impl.hpp"
SOURCE_SHA = "23ecc0e8b7a617d09c570c44806c617bfda135698dc385b1ea4799ad7678ff70"
CANDIDATE_SHA = "f207e6f0d63a61a1c462b5e16f353f106539d61077074e32bbc0774f32477a1d"
AUX = {"native.hip": "bf00ca7c02dcd1efd1e173fe41ab624a0168398e3b56703a2a9b0ba65e961abd",
       "mqa_rank_encode.h": "78b590901d7551536df2e30d096abd79f5c93664500dac8786e20e6b4305f8b5"}
LIBS = {"raw": "72029485a70d92e3bf815b85bdfc4d750a837e30cc9709c8867fa77ece782c43",
        "encoded": "1292cddbb008c0438febdf232a1e33ba858e697ec0a0f9e5e4e7c952b0aba35c"}
ADAPTER = "e57c2f70fa6fdb9240e1cac2cc69141650cf2374b2b8eb9b8fcf7b1e3e61d6c4"
CONSUMER = "8592d300f0e6ac5b24e850528306e3a68cbed109f9dc536ae01ef24b5bb45e0c"
FAST4 = "c6135fff90740b61345f95f2965aabf73d849ca40e129721c3a4631748eaad0a"
PROVIDERS = {"7d1e95754f6a97cc2a389db32f516224dc43e035e35d5b9d4472c9ab66344761",
             "b5a58a47256b67254d11e29da7259e61d90085ab2d9bfaaf559dbf509a6021a3"}
CASES = [(63, 576), (64, 512), (1294, 25920), (437, 76672)]


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def require(cond, message):
    if not cond:
        raise ValueError(message)


def check_consumer(path):
    # A separate Top512 build can have a different binary fingerprint.
    # Disable that path in the probe and normalize only that fingerprint.
    text = re.sub(r"(?m)^_FAST4_SHA = '[a-f0-9]{64}'$", f"_FAST4_SHA = '{FAST4}'", path.read_text())
    require(sha256(text.encode()).hexdigest() == CONSUMER, "Unexpected rank consumer")


def source_files(repo):
    cmd = ["git", "--no-replace-objects", "-C", str(repo), "archive", "--format=tar",
           REVISION, "--", *DIRS]
    files = {}
    with tarfile.open(fileobj=BytesIO(subprocess.check_output(cmd))) as archive:
        for item in archive:
            if item.isdir():
                continue
            require(item.isfile() and item.name.startswith(DIRS) and ".." not in Path(item.name).parts,
                    "Unexpected source archive entry")
            files[item.name] = archive.extractfile(item).read()
    manifest = b"".join(name.encode() + b"\0" + sha256(files[name]).digest() for name in sorted(files))
    require(len(files) == 78 and sha256(manifest).hexdigest() == INPUT_SHA,
            "DeepGEMM source set differs from the qualified build")
    return files


def epilogue(data):
    """Patch only the two final-store sites in the byte-pinned local header."""
    require(sha256(data).hexdigest() == SOURCE_SHA, "Wrong gfx938 MQA source")
    lines = data.decode().splitlines(keepends=True)
    # Preserve all native arithmetic, including tail handling. The second
    # store has an initializer rather than a separate assignment.
    prefix, value = lines[493].rstrip().removesuffix(";").split(" = ", 1)
    lines[493] = prefix + " = hy4_mqa_output_rank(" + value + ");\n"
    lines.insert(197, "                value = hy4_mqa_output_rank(value);\n")
    lines.insert(9, """// Apply only at the final global store, after all QK/scaling arithmetic.
__device__ __forceinline__ fp32x4 hy4_mqa_output_rank(fp32x4 value) {
#if HY4_MQA_ENCODE_RANK
    #pragma unroll
    for (int i=0;i<4;++i) value[i]=hy4_rank_encode_float(value[i]);
#endif
    return value;
}
""")
    lines.insert(8, """#include "mqa_rank_encode.h"
#ifndef HY4_MQA_ENCODE_RANK
#define HY4_MQA_ENCODE_RANK 0
#endif
""")
    result = "".join(lines).encode()
    require(sha256(result).hexdigest() == CANDIDATE_SHA, "Unexpected patch output")
    return result


def build(repo, root, compiler):
    compiler = shutil.which(compiler)
    require(compiler, "Pass --compiler /path/to/aicc")
    spec = util.find_spec("torch")
    require(spec and spec.origin, "Torch headers not installed")
    torch = Path(spec.origin).parent / "include"
    deps = [torch, torch / "torch/csrc/api/include", Path(sysconfig.get_path("include"))]
    require(all(p.is_dir() for p in deps), "Torch or Python development headers missing")
    files = source_files(repo)
    flags = ["-O3", "-std=c++20", "-shared", "-fPIC", "-ffast-math",
             "-fno-finite-math-only", "-DUSE_ROCM=1", "--offload-arch=gfx938",
             "-Rpass-analysis=kernel-resource-usage"]
    env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        cwd = Path(tmp)
        for name, data in files.items():
            p = cwd / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        (cwd / "candidate.hpp").write_bytes(epilogue(files[HEADER]))
        for name, digest in AUX.items():
            require(sha(HERE / name) == digest, f"Changed wrapper {name}")
            shutil.copyfile(HERE / name, cwd / name)
        includes = [cwd, *(cwd / d for d in DIRS), *deps]
        for role, expected in LIBS.items():
            folder = root / role
            folder.mkdir()
            command = [compiler, *flags, f"-Ddeepgemm=hy4_mqa_rank_{role}",
                       "-DHY4_MQA_ENCODE_RANK=" + str(int(role == "encoded")),
                       *["-I" + str(p) for p in includes], str(cwd / "native.hip"),
                       "-o", str(folder / "kernel.so")]
            with (folder / "compile.log").open("xb") as log:
                subprocess.run(command, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                               timeout=330, check=True)
            actual = sha(folder / "kernel.so")
            info = dict(revision=REVISION, source_set_sha=INPUT_SHA, header_sha=CANDIDATE_SHA,
                        wrappers=AUX, compiler=compiler, flags=flags, encoded=role == "encoded",
                        library_sha=actual, reference_binary_match=(actual == expected))
            (folder / "build.json").write_text(json.dumps(info, indent=2))
            print(role, actual, "reference_binary_match", actual == expected, flush=True)


def validate_libraries(root):
    result = {}
    for role in LIBS:
        info = json.loads((root / role / "build.json").read_text())
        require(info["revision"] == REVISION and info["source_set_sha"] == INPUT_SHA
                and info["header_sha"] == CANDIDATE_SHA and info["wrappers"] == AUX
                and info["encoded"] == (role == "encoded")
                and info["library_sha"] == sha(root / role / "kernel.so"),
                f"Changed {role} build")
        result[role] = info["library_sha"]
    return result


def validate_results(results, edge):
    checks = ("source_version_exact_provider_match", "encoded_bits_exact",
              "Top511_exact", "sampled_FP32_MQA_passed")
    require([(v["rows"], v["width"]) for v in results] == CASES, "Missing MQA cases")
    require(all(all(v[name] is True for name in checks) and v["changed_graph_replays"] == 2
                for v in results), "MQA comparison failed")
    require(edge["rows"] == 9 and all(edge[k] is True for k in
            ("zero_short_full_clipped_prefixes", "NaN_inf_signed_zero_subnormal", "Top511_exact")),
            "Invalid edge comparison")


def verify_and_stage(src, root, provider, consumer):
    dg = metadata.version("deepgemm")
    require(dg.endswith("g00880b"), "Use the qualified DeepGEMM g00880b wheel")
    before = validate_libraries(root)
    cmd = [sys.executable, "-B", "-u", str(HERE / "probe_mqa.py"), str(root), str(consumer)]
    if provider:
        cmd += ["--topk-provider", str(provider.resolve(strict=True))]
    env = dict(os.environ, TRITON_CACHE_DIR=str(root / "triton_cache"),
               HCU_HY4_FLASH_TOP512_FAST4="0", VLLM_HCU_USE_CUSTOM_OPS="1")
    subprocess.run(cmd, env=env, check=True)
    validate_results(json.loads((root / "gpu_result.json").read_text()),
                     json.loads((root / "gpu_consumer_edge_cases.json").read_text()))
    require(validate_libraries(root) == before, "Library changed during verification")
    require(sha(src / MODEL / "mqa_rank_adapter.py") == ADAPTER, "Adapter changed during probe")
    dst = root / "src"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "src"
        shutil.copytree(src / "hcu_vllm_das", stage / "hcu_vllm_das", symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        entry = stage / MODEL / "mqa_rank_adapter.py"
        require(entry.resolve() == entry and sha(entry) == ADAPTER, "Unexpected adapter copy")
        runtime = entry.read_text()
        require(runtime.count(LIBS["encoded"]) == 1, "Missing adapter fingerprint")
        entry.write_text(runtime.replace(LIBS["encoded"], before["encoded"]))
        check_consumer(stage / MODEL / "mqa_rank_top511.py")
        stage.rename(dst)
    result = dict(status="passed_operator_only", model_qualified=False, deepgemm=dg, binaries=before)
    (root / "gpu_exit.json").write_text(json.dumps(result, indent=2))
    print("Validated overlay:", dst)
    print("HCU_HY4_FLASH_MQA_RANK_ROOT=" + str(root))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deepgemm-root", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True, help="folder containing hcu_vllm_das")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--compiler", default="aicc")
    p.add_argument("--topk-provider", type=Path, help="path to the native indexer_topk_lightop.py")
    p.add_argument("--build-only", action="store_true")
    args = p.parse_args()
    src, repo = args.src.resolve(strict=True), args.deepgemm_root.resolve(strict=True)
    out = args.work_dir.resolve()
    require(not out.exists() and not args.work_dir.is_symlink()
            and src not in out.parents and repo not in out.parents, "Use a fresh external work directory")
    entry, consumer = src / MODEL / "mqa_rank_adapter.py", src / MODEL / "mqa_rank_top511.py"
    require(entry.resolve() == entry and sha(entry) == ADAPTER, "Unexpected adapter source")
    check_consumer(consumer)
    out.mkdir(parents=True)
    build(repo, out, args.compiler)
    if not args.build_only:
        verify_and_stage(src, out, args.topk_provider, consumer)


if __name__ == "__main__":
    main()
