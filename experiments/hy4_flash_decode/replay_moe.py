# SPDX-License-Identifier: Apache-2.0
"""Single-device DFly MoE probe. Use only on an assigned, otherwise idle card."""

import argparse
import csv
import importlib.util
import json
import os
import random
import statistics
from pathlib import Path

from stage_moe import AITER_SHA, TABLE, TABLE_SHA, verify

PAIRS = (
    "11201101+21201101",
    "11201102+21201102",
    "11202102+21202102",
    "11203102+21203102",
)
# Additional same-BM pairs present in the gfx938 channelwise vendor table.
CROSS = (
    "11001104+21201101",
    "11001104+21201102",
    "11201102+21201101",
    "11201101+21201102",
    "11001104+21001101",
    "11201101+21001101",
    "11001104+21101201",
    "11201101+21101201",
    "11001104+21201104",
    "11201101+21201104",
)
HERE = Path(__file__).resolve().parent


def clear_lookup(fn):
    # Dynamo may hide the lru_cache API on its outer callable.
    import inspect

    target = inspect.unwrap(
        fn, stop=lambda f: callable(getattr(f, "cache_clear", None))
    )
    target.cache_clear()
    if target.cache_info().currsize:
        raise RuntimeError("Lookup cache not empty")


def matched(observed, pair, key):
    expected = [(int(mode), key) for mode in pair.split("+")]
    return bool(observed) and observed == expected * (len(observed) // 2)


TP8_PAIRS = (
    "11201101+21201101",
    "11001104+21201101",
    "11001104+21201102",
    "11201101+21201102",
    "11001104+21001101",
)


def make_tables(out, modes=PAIRS, inter=384):
    if inter not in (192, 384) or (inter == 192 and tuple(modes) != TP8_PAIRS):
        raise ValueError("Unknown intermediate width or solution")
    path = HERE / TABLE
    verify(path, TABLE_SHA)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if {r["sol_id"] for r in rows} != set(PAIRS):
        raise ValueError("Unqualified modes")
    for pair in modes:
        d = out / pair
        d.mkdir()
        with (d / TABLE).open("x") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            for row in rows:
                w.writerow({**row, "inter_dim": inter, "sol_id": pair, "time_us": ""})
    return {int(r["token"]): (r["sol_id"] if inter == 384 else modes[0]) for r in rows}


def capture(torch, fn, buf, other, ref, expected):
    for _ in range(6):
        fn()
    baseline = fn().clone()
    ref.checked(baseline, expected)
    orig = [x.clone() for x in buf]
    for x, y in zip(buf, other, strict=True):
        x.copy_(y)
    alternate = fn().clone()
    for x, y in zip(buf, orig, strict=True):
        x.copy_(y)
    if torch.equal(baseline, alternate):
        raise ValueError("Invalid alternating inputs")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        sample = fn()
    # Check that replay reads changed inputs and restores the original results.
    runs = []
    for _ in range(3):
        for data, control in ((other, alternate), (orig, baseline)):
            for x, y in zip(buf, data, strict=True):
                x.copy_(y)
            graph.replay()
            runs.append((sample.clone(), control))
    torch.cuda.synchronize()
    errors = [ref.checked(y, control) for y, control in runs]
    return (
        graph,
        sample,
        {
            "max_repeat_abs": max(e["max_abs"] for e in errors),
            "max_repeat_nrmse": max(e["nrmse"] for e in errors),
            "exact": all(torch.equal(y, control) for y, control in runs),
            "ref": ref.checked(runs[-1][0], expected),
        },
    )


def window(torch, fn, count):
    for _ in range(4):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(count):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / count


def bench(torch, out, sizes, modes=PAIRS, inter=384):
    import aiter.fused_moe_c as native
    from aiter.moe import (
        MoeQuantType,
        MoeSolutionType,
        aiter_moe,
        aiter_moe_shfl_weight,
        get_aiter_moe_config,
    )

    verify(Path(native.__file__), AITER_SHA)
    control = make_tables(out, modes, inter)
    path = HERE.parents[1] / "tests/models/hy_v4/qualify_flash_w4a8_native.py"
    verify(path, "d2fac5dc530abe2461b54468fb2214b9f3943a01bbbc2e9537a6d171297cba32")
    spec = importlib.util.spec_from_file_location("reference", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    choose = native._find_closest_channelwise_config
    select = native.try_get_optimal_moe_config_marlin
    observed = []
    root = out / modes[0] if inter == 192 else HERE

    def lookup(
        E, N, dtype, is_bottom, K, top_k, num_cu, arch, config_root=None, indtype=None
    ):
        if config_root is not None or (
            E,
            N,
            dtype,
            K,
            top_k,
            num_cu,
            arch,
            str(indtype),
        ) != (512, inter, "int8_w4a8", 1536, 16, 64, "gfx938", "torch.bfloat16"):
            raise ValueError("Unexpected lookup")
        return choose(
            E, N, dtype, is_bottom, K, top_k, num_cu, arch, str(root), indtype
        )

    def record(*args, **kwargs):
        cfg = select(*args, **kwargs)
        observed.append((cfg["MODE"], cfg["selected_m_key"]))
        return cfg

    def config(m):
        clear_lookup(native.get_moe_configs_marlin)
        ok, cfg = get_aiter_moe_config(
            m,
            512,
            2 * inter,
            1536,
            1536,
            16,
            0,
            torch.bfloat16,
            MoeQuantType.W4A8,
            activation="silu",
            gated=True,
            spec_sol_type=MoeSolutionType.MOE_C,
        )
        if not (
            ok
            and cfg.need_shuffle
            and not cfg.need_shuffle_scale
            and cfg.solution_type == MoeSolutionType.MOE_C
            and cfg.dtype == torch.bfloat16
        ):
            raise ValueError(cfg)
        return cfg

    def pack(v):
        return (((v << 4) | (v >> 4)) ^ 0x88).contiguous().view(torch.int8)

    native._find_closest_channelwise_config = lookup
    native.try_get_optimal_moe_config_marlin = record
    try:
        torch.manual_seed(20261230)
        rng = random.Random(20261230)
        ct1 = torch.randint(
            0, 256, (512, 2 * inter, 768), device="cuda", dtype=torch.uint8
        )
        ct2 = torch.randint(
            0, 256, (512, 1536, inter // 2), device="cuda", dtype=torch.uint8
        )
        w1, w2 = aiter_moe_shfl_weight(pack(ct1), pack(ct2), config(1))
        s1, s2 = [
            (torch.rand(512, n, 1, device="cuda") * 0.05 + 0.03).bfloat16()
            for n in (2 * inter, 1536)
        ]
        q1, q2 = s1.float() / 16, s2.float() / 16
        for m in sizes:

            def inputs(m=m):
                return (
                    (torch.randn(m, 1536, device="cuda") * 2).bfloat16(),
                    torch.softmax(torch.randn(m, 16, device="cuda"), -1),
                    torch.randn(m, 512, device="cuda").topk(16).indices.int(),
                )

            buf, other = inputs(), inputs()
            expected, _ = ref.torch_reference(*buf, ct1, ct2, s1, s2)
            key = min(control, key=lambda n: abs(m - n))
            bank = {}
            logs = {}
            for pair in modes:
                root = out / pair
                cfg = config(m)
                observed.clear()

                def fn(buf=buf, cfg=cfg):
                    return aiter_moe(
                        buf[0],
                        w1,
                        w2,
                        buf[1],
                        buf[2],
                        moe_config=cfg,
                        activation="silu",
                        w1_scale=q1,
                        w2_scale=q2,
                        use_weight_shuffle=True,
                        output_dtype=torch.bfloat16,
                        gemm1_limit=10.0,
                    )

                g, y, checks = capture(torch, fn, buf, other, ref, expected)
                if not matched(observed, pair, key):
                    raise RuntimeError((m, pair, key, observed[:6]))
                bank[pair] = (g, y)
                logs[pair] = {
                    **checks,
                    "eager_us": window(torch, fn, 20),
                    "rounds_us": [],
                }
            for _ in range(9):
                order = list(modes)
                rng.shuffle(order)
                for pair in order:
                    logs[pair]["rounds_us"].append(
                        window(torch, bank[pair][0].replay, 32)
                    )
            for pair, item in logs.items():
                item["median_graph_us"] = statistics.median(item["rounds_us"])
                ref.checked(bank[pair][1], expected)
            result = {
                "inter": inter,
                "rows": m,
                "lookup": key,
                "baseline": control[key],
                "measurements": logs,
            }
            (out / f"m{m}.json").write_text(json.dumps(result, indent=2))
            print(json.dumps(result), flush=True)
            del bank
    finally:
        native._find_closest_channelwise_config = choose
        native.try_get_optimal_moe_config_marlin = select
        clear_lookup(native.get_moe_configs_marlin)


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--rows", type=int, nargs="+", default=[48, 32, 6, 4, 96, 64, 24, 12]
    )
    p.add_argument("--cross", choices=CROSS, nargs="+", default=[])
    p.add_argument(
        "--tp8", action="store_true", help="Probe synthetic TP8 N192 geometry only"
    )
    a = p.parse_args()
    if a.tp8 and a.cross:
        p.error("Use the fixed TP8 solution list")
    if len(set(a.cross)) != len(a.cross):
        raise ValueError("Duplicate mode")
    if not all(1 <= m <= 128 for m in a.rows) or len(set(a.rows)) != len(a.rows):
        raise ValueError(a.rows)
    if torch.cuda.device_count() != 1 or os.getenv("WHICH_TO_TEST"):
        raise RuntimeError("Expected one assigned GPU with no tuning mode forced")
    props = torch.cuda.get_device_properties(0)
    if (props.gcnArchName.split(":")[0], props.multi_processor_count) != (
        "gfx938",
        64,
    ) or torch.cuda.mem_get_info()[0] < 12 * 2**30:
        raise RuntimeError("Unexpected GPU or insufficient free memory")
    a.out.mkdir(parents=True, exist_ok=False)
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        if a.tp8:
            bench(torch, a.out, a.rows, TP8_PAIRS, 192)
        else:
            bench(torch, a.out, a.rows, PAIRS + tuple(a.cross))


if __name__ == "__main__":
    main()
