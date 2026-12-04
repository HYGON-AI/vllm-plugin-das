# SPDX-License-Identifier: Apache-2.0
"""Full 164-task HumanEval pass@1 for the Qwen4 OpenAI-compatible API."""

from pathlib import Path
import argparse, concurrent.futures, hashlib, json, re, sys, time, urllib.request


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-deps", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="Qwen4-35B-A3B")
    p.add_argument("--concurrency", type=int, default=8)
    a = p.parse_args()
    sys.path.insert(0, str(a.eval_deps))
    from human_eval.data import HUMAN_EVAL, read_problems, write_jsonl, stream_jsonl
    from human_eval.evaluation import evaluate_functional_correctness

    problems = read_problems()
    expected = {f"HumanEval/{i}" for i in range(164)}
    assert set(problems) == expected
    a.output_dir.mkdir(parents=True, exist_ok=False)
    rawdir = a.output_dir / "responses"
    rawdir.mkdir()
    write_jsonl(str(a.output_dir / "problems.jsonl"), problems.values())
    settings = {
        "tasks": 164,
        "model": a.model,
        "temperature": 0,
        "seed": 42,
        "max_tokens": 4096,
        "enable_thinking": False,
        "concurrency": a.concurrency,
        "metric": "pass@1",
        "timeout_s": 3.0,
        "dataset_sha256": hashlib.sha256(Path(HUMAN_EVAL).read_bytes()).hexdigest(),
        "prompt": "Read the following function signature and docstring, and fully implement the function described. Your response should only contain the code for this function.\n{prompt}",
        "postprocess": "content after </think>, then first fenced code block (OpenCompass humaneval_postprocess_v2)",
    }
    (a.output_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    def generate(problem):
        body = {
            "model": a.model,
            "messages": [
                {
                    "role": "user",
                    "content": settings["prompt"].format(prompt=problem["prompt"]),
                }
            ],
            "temperature": 0,
            "seed": 42,
            "max_tokens": 4096,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(
            a.base_url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        started = time.monotonic()
        with urllib.request.urlopen(request, timeout=1800) as f:
            response = json.load(f)
        assert len(response["choices"]) == 1
        choice = response["choices"][0]
        content = choice["message"]["content"] or ""
        text = content.split("</think>")[-1]
        blocks = re.findall(r"```\w*\n(.*?)```", text, re.S)
        code = blocks[0] if blocks else text
        record = {
            "task_id": problem["task_id"],
            "request": body,
            "response": response,
            "elapsed_s": time.monotonic() - started,
        }
        (rawdir / (problem["task_id"].replace("/", "_") + ".json")).write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        )
        sample = {
            "task_id": problem["task_id"],
            "completion": "\n\n" + code.strip() + "\n",
        }
        return sample, choice["finish_reason"], record["elapsed_s"]

    samples = {}
    finishes = {}
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(a.concurrency) as pool:
        pending = {
            pool.submit(generate, problem): task for task, problem in problems.items()
        }
        for future in concurrent.futures.as_completed(pending):
            sample, finish, elapsed = future.result()
            samples[sample["task_id"]] = sample
            finishes[sample["task_id"]] = finish
            (a.output_dir / "progress.json").write_text(
                json.dumps(
                    {
                        "completed": len(samples),
                        "total": 164,
                        "elapsed_s": time.monotonic() - started,
                        "last_task": sample["task_id"],
                    }
                )
                + "\n"
            )
            print(
                len(samples), sample["task_id"], finish, f"{elapsed:.2f}s", flush=True
            )
    assert set(samples) == expected
    ordered = [samples[f"HumanEval/{i}"] for i in range(164)]
    samplefile = a.output_dir / "samples.jsonl"
    write_jsonl(str(samplefile), ordered)
    score = evaluate_functional_correctness(
        str(samplefile),
        k=[1],
        n_workers=1,
        timeout=3.0,
        problem_file=str(a.output_dir / "problems.jsonl"),
    )
    resultfiles = list(a.output_dir.glob("samples.jsonl_results.jsonl*"))
    assert len(resultfiles) == 1
    results = list(stream_jsonl(str(resultfiles[0])))
    assert len(results) == 164 and {x["task_id"] for x in results} == expected
    passed = sum(bool(x["passed"]) for x in results)
    summary = {
        "complete": True,
        "tasks": 164,
        "passed": passed,
        "failed": 164 - passed,
        "pass@1": score["pass@1"],
        "elapsed_s": time.monotonic() - started,
        "finish_reasons": finishes,
        "failures": [x for x in results if not x["passed"]],
        "settings": settings,
    }
    assert abs(summary["pass@1"] - passed / 164) < 1e-10
    (a.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        "HUMANEVAL_COMPLETE",
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in ["finish_reasons", "failures", "settings"]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
