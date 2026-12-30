# SPDX-License-Identifier: Apache-2.0
"""Find, then prove, exact LightOp INT8 dispatches in the EP8 main graph."""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

ARCH = "gfx938:sramecc+:xnack-"
VERSION = "4a0cab8a-dirty"
BENCH_HASH = "cfa758d7fa22adc927d3ad7573ec76eabddfc731c92fc5b0df58aef73c9d7e50"
LIB_HASH = "befed8d041404c2c631bdf881c5b4e36ecb771d4d1ea7bbafa341f5592cd8226"
LABELS = (
    "transA,transB,grouped_gemm,batch_count,m,n,k,alpha,lda,stride_a,beta,ldb,stride_b,"
    "ldc,stride_c,ldd,stride_d,a_type,b_type,c_type,d_type,compute_type,scaleA,scaleB,"
    "scaleC,scaleD,amaxD,activation_type,bias_vector,bias_type,rotating_buffer,"
    "hipblaslt-Gflops,us,solution_index,gcnArchName,CUs"
)
# Shape keys are output width, input width. The bench sees A=weight and B=activation.
WEIGHTS = {
    (3072, 1536): ("mlp.shared_experts.down_proj", 41),
    (3072, 3072): ("mlp.shared_experts.gate_proj", 41),
    (16384, 3072): ("self_attn.linear_gate", 30),
    (16384, 1024): ("self_attn.q_b_proj", 30),
    (3072, 16384): ("self_attn.o_proj", 30),
    (8192, 3072): ("self_attn.linear_gate", 11),
    (8192, 1024): ("self_attn.q_b_proj", 11),
    (3072, 8192): ("self_attn.o_proj", 11),
    (27648, 3072): ("mlp.gate_proj", 1),
    (3072, 13824): ("mlp.down_proj", 1),
}


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def jobs(graph, rows):
    actual = Counter()
    for site in graph["sites"]:
        actual[site["n"], site["k"]] += site["calls"]
    if (
        graph["ranks"] != 8
        or graph["int8_sites"] != 207
        or actual != Counter({s: c for s, (_, c) in WEIGHTS.items()})
    ):
        raise ValueError("Require the eight original DP8 graphs with 207 INT8 sites")
    if (
        not rows
        or len(set(rows)) != len(rows)
        or any(n not in range(6, 49, 6) for n in rows)
    ):
        raise ValueError(
            "Use unique DFly5 row counts, multiples of six from 6 through 48"
        )
    return [(out, r, k) for r in rows for out, k in WEIGHTS]


def spec(m, n, k):
    return (
        f"T,N,0,1,{m},{n},{k},1,{k},{m * k},0,{k},{n * k},{m},{m * n},{m},{m * n},"
        "i8_r,i8_r,i32_r,bf16_r,i32_r,2,2,0,0,0,none,0,f32_r"
    )


def parse(text, shape):
    if f"hipBLASLt git version: {VERSION}" not in text or ARCH not in text:
        raise ValueError("Mismatched library or architecture")
    records = {}
    row = idx = None
    for line in text.splitlines():
        if line.strip().startswith(("T,N,", "T, N,")):
            fields = [s.strip() for s in line.strip().split(",")]
            if ",".join(fields[:-2]) != spec(*shape) or row is not None:
                raise ValueError(
                    "Unexpected size, precision, scale or duplicate benchmark row"
                )
            row = float(fields[-1])
            if not math.isfinite(row) or row <= 0:
                raise ValueError("Invalid timing")
        elif "--Solution index:" in line:
            if row is None or idx is not None:
                raise ValueError("Missing timing")
            idx = int(line.rsplit(":", 1)[1])
            if idx < 0:
                raise ValueError("Invalid solution")
        elif "--kernel name:" in line:
            if idx is None or row is None:
                raise ValueError("Missing solution")
            kernel = line.rsplit(":", 1)[1].strip()
            if not kernel:
                raise ValueError("Absent kernel")
            if idx in records:
                if records[idx]["kernel"] != kernel:
                    raise ValueError("Inconsistent benchmark solution")
            else:
                records[idx] = {"id": idx, "us": row, "kernel": kernel}
            row = idx = None
    if row is not None or idx is not None or not records:
        raise ValueError("Missing or incomplete bench results")
    return sorted(records.values(), key=lambda r: r["us"])


def benchargs(binary, shape, method):
    m, n, k = shape
    args = {
        "--api_method": "c",
        "-m": m,
        "-n": n,
        "-k": k,
        "--transA": "T",
        "--transB": "N",
        "--alpha": 1,
        "--beta": 0,
        "--batch_count": 1,
        "--lda": k,
        "--ldb": k,
        "--ldc": m,
        "--ldd": m,
        "--stride_a": m * k,
        "--stride_b": n * k,
        "--stride_c": m * n,
        "--stride_d": m * n,
        "--scaleA": 2,
        "--scaleB": 2,
        "--a_type": "i8_r",
        "--b_type": "i8_r",
        "--c_type": "i32_r",
        "--d_type": "bf16_r",
        "--scale_type": "f32_r",
        "--bias_type": "f32_r",
        "--compute_type": "i32_r",
        "--activation_type": "none",
        "--cold_iters": 10,
        "--iters": 60,
        "--algo_method": method,
    }
    return [str(binary), "--any_stride", "--use_gpu_timer", "--print_kernel_info"] + [
        str(v) for item in args.items() for v in item
    ]


def table(items):
    header = "Git Version: " + VERSION + "\n" + LABELS + "\n"
    seen = set()
    lines = []
    for item in items:
        m, n, k = key = item["shape"]
        if (m, k) not in WEIGHTS or n not in range(6, 49, 6) or tuple(key) in seen:
            raise ValueError("Unapproved shape")
        seen.add(tuple(key))
        idx = item["candidate"]["id"]
        if type(idx) is not int or idx < 0:
            raise ValueError("Invalid candidate")
        lines.append(f"{spec(m, n, k)},0,0,0,{idx},{ARCH},64\n")
    if not lines:
        raise ValueError("No improved solutions")
    return header + "".join(lines)


def bench(binary, out, shape, stage, override=None):
    method = "all" if stage == "all" else "heuristic"
    env = dict(os.environ)
    if override:
        env["HIPBLASLT_TUNING_OVERRIDE_FILE"] = str(override)
    with out.open("x") as log:
        subprocess.run(
            benchargs(binary, shape, method),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=180,
            check=True,
        )
    return parse(out.read_text(errors="replace"), shape)


def scan(args):
    from ep8_projection_audit import check_graphs

    graph = check_graphs(args.baseline / "cc/graphs")
    plan = jobs(graph, args.rows)
    out = args.out.resolve()
    out.mkdir()
    results = []
    for shape in plan:
        key = "_".join(map(str, shape))

        def do(stage, override=None, key=key, shape=shape):
            return bench(
                args.bench, out / (key + "_" + stage + ".log"), shape, stage, override
            )

        auto = do("native")[0]
        opts = do("all")
        cand = opts[0]
        item = {"shape": shape, "native": auto, "candidate": cand, "count": len(opts)}
        results.append(item)
        eligible = cand["id"] != auto["id"] and cand["us"] < auto["us"] * 0.985
        if eligible:
            path = out / (key + ".csv")
            path.write_text(table([item]))
            replay = do("verify", path)[0]
            item["readback"] = replay
            eligible = (
                replay["id"] == cand["id"]
                and replay["kernel"] == cand["kernel"]
                and replay["us"] < auto["us"] * 0.99
            )
        item["replay"] = eligible
        print(
            key,
            auto["id"],
            auto["us"],
            cand["id"],
            cand["us"],
            "readback",
            item.get("readback", {}).get("id"),
            eligible,
            flush=True,
        )
        (out / "scan.json").write_text(json.dumps(results, indent=1))
    selected = [r for r in results if r["replay"]]
    if selected:
        (out / "shortlist.csv").write_text(table(selected))
        verify(args, selected)
    else:
        print("No eligible vendor alternatives", flush=True)


def projection_names(shape, types):
    if (
        len(types) != 42
        or types[0] != "deepseek_sparse_attention"
        or Counter(types) != {"deepseek_sparse_attention": 12, "sliding_attention": 30}
    ):
        raise ValueError("Unexpected HY4-Flash layer types")
    m, _n, k = shape
    role, count = WEIGHTS[(m, k)]
    names = []
    for i, kind in enumerate(types):
        if count == 1 and i != 0:
            continue
        if count != 1 and i == 0:
            continue
        if count == 11 and kind != "deepseek_sparse_attention":
            continue
        if count == 30 and kind != "sliding_attention":
            continue
        base = f"model.layers.{i}." + role
        pair = (
            [base, base.removesuffix("gate_proj") + "up_proj"]
            if role.endswith(".gate_proj")
            else [base]
        )
        names.append(pair)
    if len(names) != count:
        raise ValueError("Incorrect layer population")
    return names


def fingerprint(timer_values):
    return float(statistics.median(timer_values))


def rank_candidate(item, rows):
    """ABBA; no decision from a single graph replay or multiple shapes pooled."""
    if len(rows) != 4:
        raise ValueError("Two measurements per arm required")
    base = [rows[i]["us"] for i in (0, 3)]
    trial = [rows[i]["us"] for i in (1, 2)]
    if not all(math.isfinite(v) and v > 0 for v in base + trial):
        raise ValueError("Invalid time")
    exact = len({r["digest"] for r in rows}) == 1
    expected = [item["native"], item["candidate"], item["candidate"], item["native"]]
    dispatched = all(r["kernel"] == t["kernel"] for r, t in zip(rows, expected))
    delta = min(base) - max(trial)
    gain = statistics.mean(base) - statistics.mean(trial)
    return {
        **item,
        "native_us": base,
        "trial_us": trial,
        "exact": exact,
        "matched": dispatched,
        "saved_us": gain * WEIGHTS[tuple(item["shape"][::2])][1],
        "eligible": bool(
            exact and dispatched and delta > 0 and gain > statistics.mean(base) * 0.035
        ),
    }


def kernel_name(t, call):
    prof = t.profiler
    with prof.profile(
        activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.CUDA]
    ) as p:
        call()
        t.cuda.synchronize()
    kernels = [
        e.name
        for e in p.events()
        if e.device_type == t.autograd.DeviceType.CUDA
        and ("_I8" in e.name or "i8mm" in e.name)
    ]
    if len(kernels) != 1:
        return f"unresolved {kernels[:3]}"
    return kernels[0].strip()


def run_actual(t, weights, shape):
    from hcu_adapter.kernels.scaled_mm_lightop import scaled_mm, supported
    from lightop.gemm_ops import hipblaslt_w8a8_channelwise_gemm as lt

    m, n, k = shape
    gpu = t.cuda
    x = t.randint(-127, 128, (n, k), dtype=t.int8, device="cuda")
    xs = t.rand((n, 1), device=x.device, dtype=t.float32) * 0.01 + 0.003

    def mm(pair):
        b, s = pair
        return scaled_mm(x, b.t(), xs, s, t.bfloat16, None, gemm=lt)

    def sequence():
        return [mm(pair) for pair in weights]

    for b, s in weights:
        if (
            b.shape != (m, k)
            or b.dtype != t.int8
            or s.numel() != m
            or not supported(x, b.t(), xs, s, t.bfloat16, None, "gfx938")
        ):
            raise RuntimeError("Unsupported packed weight contract")
    for _ in range(4):
        sequence()
    g = gpu.CUDAGraph()
    with gpu.graph(g, stream=gpu.current_stream()):
        found = sequence()
    h = hashlib.sha256()
    for case in range(4):
        x.random_(-127, 128)
        if case == 1:
            x[::3].zero_()
        if case == 2:
            x.copy_(t.where(x >= 0, 127, -127))
        xs.uniform_(0.001, 0.02)
        g.replay()
        out = t.stack(found)
        if not t.isfinite(out).all() or not t.equal(sequence()[0], found[0]):
            raise RuntimeError("Invalid replay")
        if not t.count_nonzero(out).item():
            raise RuntimeError("Empty output")
        h.update(out.view(t.int16).cpu().numpy().tobytes())
    times = []
    for _ in range(8):
        g.replay()
    start = gpu.Event(enable_timing=True)
    end = gpu.Event(enable_timing=True)
    for _ in range(11):
        times_to_run = max(5, 160 // len(weights))
        start.record()
        for _ in range(times_to_run):
            g.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / (times_to_run * len(weights)))
    name = kernel_name(t, lambda: mm(weights[0]))
    return {
        "shape": shape,
        "us": fingerprint(times),
        "digest": h.hexdigest(),
        "kernel": name,
        "layers": len(weights),
    }


def actual(out, model, tag):
    import torch as t
    from safetensors import safe_open

    gpu = t.cuda
    if (
        gpu.device_count() != 1
        or gpu.get_device_properties(0).gcnArchName != ARCH
        or gpu.get_device_properties(0).multi_processor_count != 64
    ):
        raise ValueError("Need an exclusive gfx938 64-CU card")
    target = out / (tag + ".json")
    if target.exists():
        raise FileExistsError(target)
    items = [s for s in json.loads((out / "scan.json").read_text()) if s["replay"]]
    if (out / "shortlist.csv").read_text() != table(items):
        raise ValueError("Altered shortlist")
    trial = tag in ("b1", "b2")
    if os.getenv("HIPBLASLT_TUNING_OVERRIDE_FILE") != (
        str(out / "shortlist.csv") if trial else None
    ):
        raise ValueError("Wrong replay environment")
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    layers = json.loads((model / "config.json").read_text())["text_config"][
        "layer_types"
    ]

    def tensor(key):
        fname = (model / index[key]).resolve(strict=True)
        if not fname.is_relative_to(model):
            raise ValueError("Unexpected model shard")
        with safe_open(fname, framework="pt", device="cpu") as file:
            return file.get_tensor(key).to(device="cuda", non_blocking=False)

    rows = []
    with t.inference_mode(), gpu.stream(gpu.Stream()):
        for item in items:
            t.manual_seed(51028)
            shape = item["shape"]
            weights = []
            for pair in projection_names(shape, layers):
                w = t.cat([tensor(p + ".weight") for p in pair], dim=0)
                s = t.cat(
                    [tensor(p + ".weight_scale").reshape(-1, 1).float() for p in pair],
                    dim=0,
                )
                weights.append((w, s))
            result = run_actual(t, weights, shape)
            rows.append(result)
            print("LT_ACTUAL", tag, shape, result["us"], result["kernel"], flush=True)
            del weights, w, s
    gpu.synchronize()
    target.write_text(json.dumps(rows, indent=2))


def verify(args, selected):
    out = args.out.resolve()
    arms = []
    for tag in ("a1", "b1", "b2", "a2"):
        env = dict(os.environ)
        env["HIP_GRAPH_ACCUMULATE_DISPATCH"] = "0"
        if tag.startswith("b"):
            env["HIPBLASLT_TUNING_OVERRIDE_FILE"] = str(out / "shortlist.csv")
        cmd = [
            sys.executable,
            "-Bu",
            __file__,
            "--worker",
            tag,
            "--model",
            args.model,
            "--out",
            out,
        ]
        with (out / (tag + ".log")).open("x") as log:
            subprocess.run(
                cmd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=600,
            )
        arms.append(json.loads((out / (tag + ".json")).read_text()))
        if [x["shape"] for x in arms[-1]] != [list(x["shape"]) for x in selected]:
            raise ValueError("Unexpected replay order")
    chosen = []
    for i, item in enumerate(selected):
        chosen.append(rank_candidate(item, [arm[i] for arm in arms]))
    (out / "guard.json").write_text(json.dumps(chosen, indent=2))
    good = [s for s in chosen if s["eligible"]]
    if good:
        (out / "qualified.csv").write_text(table(good))
    print("LT_ACCEPT", len(good), "of", len(selected), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--bench", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--rows", type=int, nargs="+", default=[12])
    p.add_argument("--worker", choices=("a1", "b1", "b2", "a2"))
    args = p.parse_args()
    if (
        not re.fullmatch(r"[0-9]+", os.getenv("HIP_VISIBLE_DEVICES", ""))
        or os.getenv("HIPBLASLT_TUNING_FILE")
        or os.getenv("HIPBLASLT_TENSILE_LIBPATH")
        or digest(Path("/opt/dtk/lib/libhipblaslt.so")) != LIB_HASH
    ):
        raise ValueError("Use the calibrated runtime and one card")
    if args.worker:
        actual(args.out.resolve(), args.model.resolve(), args.worker)
        return
    if (
        not args.bench
        or not args.baseline
        or digest(args.bench) != BENCH_HASH
        or os.getenv("HIPBLASLT_TUNING_OVERRIDE_FILE")
    ):
        raise ValueError(
            "Need the matching standalone bench and an unmodified baseline"
        )
    scan(args)


if __name__ == "__main__":
    main()
