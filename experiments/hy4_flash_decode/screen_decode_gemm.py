# SPDX-License-Identifier: Apache-2.0
"""Screen native solutions only for reproduced HY4 decode kernels on one GPU."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from probe_decode_gemm import shapes


def eligible(record):
    label = record["label"]
    kind, n, k = shapes()[label]
    m = record["m"]
    if (record["kind"], record["n"], record["k"]) != (
        kind,
        n,
        k,
    ) or m not in valid_rows(kind):
        raise ValueError("Unexpected shape")
    target = {
        "bf16_f32": "Cijk_Alik_Bljk_BSS_BH_MT256x128x16_",
        "fp32": "Cijk_Alik_Bljk_SB_MT32x16x16_",
        "int8": "Cijk_Alik_Bljk_I8BS_MT64x32x128_TT4_2_WG16_16_1_MFWGS256_WGM1_bias_channelwise",
        "bf16": "Cijk_Alik_Bljk_BBH_MT64x32x128_SE_AMAS3_BW_DTL0_BL1_DRB16_ALT_KME0_DRMT_NMZ0",
    }
    return any(name.startswith(target[kind]) for name in record["kernels"])


def valid_rows(kind):
    return (4, 8, 16, 32, 64) if kind == "bf16_f32" else (4, 16, 32, 64)


def native_types(kind):
    return {
        "fp32": ("f32_r", "f32_r"),
        "bf16": ("bf16_r", "bf16_r"),
        "bf16_f32": ("bf16_r", "f32_r"),
    }[kind]


def int8_args(m, n, k):
    return [
        "--api_method",
        "c",
        "-m",
        str(n),
        "-n",
        str(m),
        "-k",
        str(k),
        "--lda",
        str(k),
        "--ldb",
        str(k),
        "--ldc",
        str(n),
        "--ldd",
        str(n),
        "--any_stride",
        "--stride_a",
        str(n * k),
        "--stride_b",
        str(m * k),
        "--stride_c",
        str(n * m),
        "--stride_d",
        str(n * m),
        "--alpha",
        "1",
        "--beta",
        "0",
        "--transA",
        "T",
        "--transB",
        "N",
        "--batch_count",
        "1",
        "--scaleA",
        "2",
        "--scaleB",
        "2",
        "--a_type",
        "i8_r",
        "--b_type",
        "i8_r",
        "--c_type",
        "i32_r",
        "--d_type",
        "bf16_r",
        "--scale_type",
        "f32_r",
        "--bias_type",
        "f32_r",
        "--compute_type",
        "i32_r",
        "--activation_type",
        "none",
        "--cold_iters",
        "8",
        "--iters",
        "24",
        "--use_gpu_timer",
        "--print_kernel_info",
    ]


def parse(log):
    pending = None
    rows = []
    for s in log.splitlines():
        if re.match(r"^T,\s*N,", s.strip()):
            pending = float(s.split(",")[-1])
        elif pending is not None and "--Solution index:" in s:
            rows.append((pending, int(s.split(":")[-1])))
            pending = None
    return sorted(rows)


def screen(capture, tools, out):
    visible = os.environ["HIP_VISIBLE_DEVICES"]
    if not visible.isdigit():
        raise ValueError("Need a single GPU")
    out.mkdir()
    env = os.environ.copy()
    for k in ("HIPBLASLT_LOG_MASK", "ROCBLAS_LAYER", "HIP_GRAPH_ACCUMULATE_DISPATCH"):
        env.pop(k, None)
    env["LD_LIBRARY_PATH"] = (
        "/opt/dtk/lib:/opt/dtk/aillvm/lib:/opt/dtk/dcc/lib:/opt/dtk/hip/lib:"
        + env.get("LD_LIBRARY_PATH", "")
    )

    def bench(name, cmd):
        path = out / (name + ".log")
        with path.open("xb") as f:
            subprocess.run(
                cmd,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=180,
            )
        return path.read_text(errors="replace")

    records = [
        json.loads(line)
        for line in capture.read_text(errors="replace").splitlines()
        if line.startswith('{"label":')
    ]
    if {r["label"] for r in records} != set(shapes()):
        raise ValueError("Missing projection records")
    summary = {}
    for rec in records:
        m, n, k = (rec[key] for key in ("m", "n", "k"))
        key = f"{rec['label']}_{m}"
        if not eligible(rec):
            summary[key] = {"status": "symbol mismatch"}
            continue
        if rec["kind"] == "int8":
            data = {}
            for method in ("heuristic", "all"):
                argv = [
                    str(tools / "hipblaslt-bench"),
                    *int8_args(m, n, k),
                    "--algo_method",
                    method,
                ]
                results = parse(bench(key + "_" + method, argv))
                if not results:
                    raise ValueError(key + " has no valid timings")
                data[method] = results[:5]
            summary[key] = data
        else:
            scalar, output = native_types(rec["kind"])
            cfg = {
                "rocblas_function": "rocblas_gemm_ex",
                "transA": "T",
                "transB": "N",
                "M": n,
                "N": m,
                "K": k,
                "alpha": 1,
                "beta": 0,
                "a_type": scalar,
                "b_type": scalar,
                "c_type": output,
                "d_type": output,
                "compute_type": "f32_r",
                "lda": k,
                "ldb": k,
                "ldc": n,
                "ldd": n,
                "batch_count": 1,
                "device": 0,
                "cold_iters": 8,
                "iters": 24,
            }
            spec = out / (key + ".yaml")
            spec.write_text("- " + json.dumps(cfg) + "\n")
            log = bench(key, [str(tools / "rocblas-gemm-tune"), "--yaml", str(spec)])
            summary[key] = {"tuner_tail": log[-600:]}
        (out / "screen.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("capture", "tools", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    screen(args.capture, args.tools, args.out)
