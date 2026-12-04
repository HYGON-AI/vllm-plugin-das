# SPDX-License-Identifier: Apache-2.0
"""Run W8A8 runtime audit, smoke, full HumanEval, BS1 benchmark, then trace."""

from pathlib import Path
import json, re, subprocess, sys, time, traceback
from urllib.error import HTTPError

import qwen4_w8a8_bs1 as run


def main():
    d = run.active()
    run.save(d / "pipeline-status.json", {"state": "running", "phase": "readiness"})
    service = json.loads((d / "service.json").read_text())
    deadline = time.monotonic() + 1800
    while not run.healthy():
        if not run.alive(service["pid"]):
            raise RuntimeError(
                "service exited before readiness; inspect " + str(d / "server.log")
            )
        if time.monotonic() > deadline:
            raise TimeoutError("service readiness")
        time.sleep(10)
    try:
        audit = json.loads(
            run.http(
                "/collective_rpc", {"method": "qwen4_quantization_audit"}, timeout=120
            )
        )
    except HTTPError as error:
        if error.code != 404:
            raise
        # Core's backend table is generated from loaded modules after post-load.
        log = (d / "server.log").read_text(errors="replace")
        assert "quantization=slimquant_w8a8" in log
        models = {}
        scope = None
        for line in log.splitlines():
            if "Backends selected for Qwen4ExpForConditionalGeneration" in line:
                scope = "target"
            elif "Backends selected for Qwen4ExpMTP" in line:
                scope = "draft"
            match = re.search(
                r"moe\s+\|\s+(\d+)\s+\|\s+HcuAiterInt8Experts \[w=int8, a=int8\]", line
            )
            if scope and match:
                models[scope] = {"int8_expert_layers": int(match[1]), "evidence": line}
        assert models["target"]["int8_expert_layers"] == 40
        assert models["draft"]["int8_expert_layers"] == 1
        audit = {
            "source": "Core post-load backend inspection; dev RPC route unavailable",
            "quantization": "slimquant_w8a8",
            "model": str(run.MODEL),
            "models": models,
        }
    run.save(d / "runtime-quantization-audit.json", audit)
    reports = (
        audit["results"] if isinstance(audit, dict) and "results" in audit else audit
    )
    if isinstance(reports, dict):
        reports = [reports]
    assert len(reports) == 1, reports
    report = reports[0]
    assert report["quantization"] == "slimquant_w8a8" and report["model"] == str(
        run.MODEL
    )
    for scope, expected in [("target", 40), ("draft", 1)]:
        if "int8_expert_layers" in report["models"][scope]:
            assert report["models"][scope]["int8_expert_layers"] == expected
            continue
        experts = [
            m
            for m in report["models"][scope]["modules"]
            if "w13_weight" in m["tensors"]
        ]
        assert len(experts) == expected, (scope, len(experts))
        assert all(
            m["tensors"]["w13_weight"]["dtype"] == "torch.int8"
            and m["tensors"]["w2_weight"]["dtype"] == "torch.int8"
            and m["tensors"]["w13_weight_scale"]["dtype"] == "torch.float32"
            for m in experts
        )
    print("RUNTIME_W8A8_VERIFIED", flush=True)
    run.save(d / "pipeline-status.json", {"state": "running", "phase": "smoke"})
    smoke = []
    for prompt, expected in [
        ("中国的首都是哪里？只回答城市名。", "北京"),
        (
            "Write a Python function add(a, b) that returns their sum. Return code only.",
            "def add",
        ),
    ]:
        body = {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 128,
            "temperature": 0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        response = json.loads(run.http("/v1/chat/completions", body, timeout=600))
        smoke.append({"request": body, "response": response})
        run.save(d / "smoke.json", smoke)
        content = response["choices"][0]["message"]["content"]
        assert expected in content, (expected, content)
    print("SMOKE_PASSED", flush=True)
    run.save(d / "pipeline-status.json", {"state": "running", "phase": "humaneval-164"})
    cmd = [
        str(run.PYTHON),
        str(run.REPO / "tools/qwen4_humaneval_full.py"),
        "--eval-deps",
        str(run.ROOT / "eval-deps"),
        "--output-dir",
        str(d / "humaneval-164"),
    ]
    run.save(d / "humaneval-command.json", cmd)
    with (d / "humaneval.log").open("wb") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    summary = json.loads((d / "humaneval-164/summary.json").read_text())
    assert summary["complete"] and summary["tasks"] == 164
    print("HUMANEVAL", summary["passed"], 164, summary["pass@1"], flush=True)
    for action, label in [("bench", "baseline-8k1k-n20"), ("trace", "baseline-decode")]:
        run.save(d / "pipeline-status.json", {"state": "running", "phase": action})
        cmd = [
            str(run.PYTHON),
            str(run.REPO / "tools/qwen4_w8a8_bs1.py"),
            action,
            "--label",
            label,
        ]
        with (d / f"{action}-runner.log").open("wb") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    run.save(
        d / "pipeline-status.json",
        {
            "state": "complete",
            "humaneval_passed": summary["passed"],
            "humaneval_total": 164,
        },
    )
    print("PIPELINE_COMPLETE", d, flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        run.save(
            run.active() / "pipeline-status.json",
            {"state": "failed", "error": traceback.format_exc()},
        )
        raise
