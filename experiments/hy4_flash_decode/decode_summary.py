# SPDX-License-Identifier: Apache-2.0
"""Make a reproducible, diagnostic-only summary of full, synthetic D sweeps."""

from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path

SPECS = {"256k": (103680, 848, 6915, 110000), "1m": (306688, 524, 6084, 45000)}


def topology(tp, dp, ep):
    if min(tp, dp) < 1:
        raise ValueError("Invalid rank count")
    if ep:
        group = f"DP{dp}" if tp == 1 else f"TP{tp}×DP{dp}"
        return f"{group}+EP{tp * dp}"
    return f"TP{tp}" if dp == 1 else f"TP{tp}+DP{dp}"


def read(path):
    return json.loads(path.read_text())


def expect(ok, detail):
    if not ok:
        raise ValueError(detail)


def row_for(root, bucket, record, flags):
    trial = read(root / "trial.json")
    tp, dp, cards = trial["tp"], trial["dp"], trial["cards"]
    expect(tp * dp == cards and cards > 0, "card count")
    argv = trial["argv"]
    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    n = spec["num_speculative_tokens"]
    inp, out, bps, target = SPECS[bucket]
    expect(
        spec["method"] == "dfly"
        and spec["rejection_sample_method"] == "synthetic"
        and n > 0
        and math.isclose(
            spec["synthetic_acceptance_length"], 1 + n * bps / 10000, abs_tol=1e-7
        ),
        "configuration",
    )
    c = record["concurrency"]
    base = root / "timed/d_only"
    results = read(base / "result.json")
    expect(
        results["repeat"] == 2
        and results["role"] == "d"
        and results["dataset"]["input_mean"] == inp
        and results["dataset"]["profile"] == "hy4-flash-" + bucket
        and results["d_output_len"] == out
        and results["dataset"]["fingerprint"]
        == {"256k": "dc4c8eb8e8b9", "1m": "10ba9a8871c6"}[bucket],
        "dataset",
    )
    tier = next(x for x in results["tiers"] if x["concurrency"] == c)
    expect(
        {x["id"] for x in results["checks"] if x["status"] == "FAIL"} == set(flags)
        and set(flags) <= {"C8", "C9"},
        "client checks",
    )
    repeats = [read(base / f"c{c}_r{i}.json") for i in (1, 2)]
    expect(
        all(
            k["completed"]
            == k["num_prompts"]
            == record["completed"]
            == record["num_prompts"]
            and k["total_output_tokens"] == out * k["completed"]
            and k["total_input_tokens"] > 0
            for k in repeats
        ),
        "incomplete or mismatched inputs",
    )
    expect(
        record["dp_checked"]
        and record["preemptions"] == 0
        and abs(record["mtp_accept"] - bps / 10000) < 0.01
        and math.isclose(record["target_acceptance"], bps / 10000),
        "server checks",
    )
    for metric in (
        "mean_tpot_ms",
        "mean_ttft_ms",
        "p99_tpot_ms",
        "mtp_accept",
        "prefix_hit",
        "single_card_output_tpm",
    ):
        expect(math.isclose(record[metric], tier[metric]), metric)
    per_card = tier["output_tpm"] / cards
    expect(math.isclose(per_card, record["single_card_output_tpm"]), "single-card TPM")
    layout = topology(tp, dp, "--enable-expert-parallel" in argv)
    row = [
        bucket.upper(),
        layout,
        str(n),
        str(c),
        f"2 × {record['completed']}",
        f"{record['mtp_accept'] * 100:.2f}%",
        f"{record['mean_tpot_ms']:.3f}",
        f"{record['p99_tpot_ms']:.2f}",
        f"{record['mean_ttft_ms']:.0f}",
        f"{record['prefix_hit'] * 100:.2f}%",
        f"{tier['output_tpm'] / 60:,.2f}",
        f"{tier['qpm'] / 60:.4f}",
        f"{per_card:,.0f}",
        f"{100 * per_card / target:.2f}%",
    ]
    return (
        (list(SPECS).index(bucket), n, c, record["mean_tpot_ms"]),
        row,
        [x["mean_tpot_ms"] for x in repeats],
    )


def build(roots):
    items = []
    for root in roots:
        bucket = next(x for x in SPECS if f"_{x}_" in root.name)
        audit = read(root / "audit.json")
        for record in audit["rows"]:
            key, row, raw = row_for(root, bucket, record, audit["failures"])
            items.append((key, row, root.name, raw, audit["failures"]))
    expect(items, "no trials")
    return sorted(items)


def write_report(items, path):
    stamp = datetime.datetime.now(
        datetime.timezone(datetime.timedelta(hours=8))
    ).strftime("%Y-%m-%d %H:%M 北京时间")
    md = [
        "# HY4-Flash W4A8 单 D 性能阶段数据",
        "",
        stamp,
        "",
        "gfx938 超节点，96 GB/卡。256K 标称平均输入与固定输出为 103,680 / 848，1M 为 306,688 / 524。按 12 月 16 日指南的参考值配置合成接受率，分别为 69.15% 和 60.84%。表中接受率来自计时窗口。输入长度依数据集样本略有浮动。轮次均为同一服务预填缓存后逐档回放，两轮全部请求成功，抢占为零。",
        "",
        "平均 TPOT 目标为 ≤ 6.67 ms，单卡输出目标分别为 110,000 和 45,000 TPM。最后一列仅反映单卡输出吞吐。并发按整个实例统计。",
        "",
        "## DFly5 对照",
    ]

    def header():
        return [
            "",
            "| 负载 | 并行 | 草稿数 | 并发 | 成功请求 | 接受率 | 平均 TPOT (ms) | P99 TPOT (ms) | 平均 TTFT (ms) | PC 命中率 | 输出 tok/s | RPS | 单卡输出 TPM | 吞吐达成率 |",
            "|" + "---|" * 14,
        ]

    for standard in (True, False):
        group = [
            r
            for key, r, tag, raw, flags in items
            if (key[1] == 5) == standard and "C9" not in flags
        ]
        if not group:
            continue
        if not standard:
            md += [
                "",
                "## 其他草稿长度的探索实验",
                "",
                "保持合成接受率，每轮期望输出随草稿数改变。这些数据单列，实际草稿接受率和端到端输出质量仍需验证。",
            ]
        md += header() + ["| " + " | ".join(r) + " |" for r in group]
    md += [
        "",
        "## 复核信息",
        "",
        "分组并行测试用于筛选，尚未完成独占运行、连续档位与精度验收。检查项 C8 表示未声明独占及冷编译条件，与并发 8 无关。C9 表示两轮结果波动超出套件阈值，该档只保留在复核表中。",
        "",
        "| 实验编号 | 第一轮平均 TPOT (ms) | 第二轮平均 TPOT (ms) | 未通过的检查项 |",
        "|---|---|---|---|",
    ]
    for _, _, tag, raw, flags in items:
        md.append(
            f"| {tag} | {raw[0]:.3f} | {raw[1]:.3f} | {', '.join(flags) or '无'} |"
        )
    path.write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    items = build(args.runs)
    write_report(items, args.output)
    for _, row, name, *_ in items:
        print(name, *row)
