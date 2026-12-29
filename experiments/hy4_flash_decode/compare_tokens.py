# SPDX-License-Identifier: Apache-2.0
"""Separate deterministic smoke test on local servers after all timed repeats."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path
from urllib.request import Request, urlopen


def sample(port, model, prompt, count):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        "temperature": 0.0,
        "seed": 29,
        "stream": False,
        "ignore_eos": True,
        "max_completion_tokens": count,
        "return_token_ids": True,
    }
    req = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=180) as response:
        item = json.load(response)
    ids = item["choices"][0]["token_ids"]
    prompt_ids = item["prompt_token_ids"]
    usage = item["usage"]
    if (
        len(ids) != count
        or usage["completion_tokens"] != count
        or len(prompt_ids) != usage["prompt_tokens"]
        or len(prompt_ids) < 100000
    ):
        raise ValueError("Unexpected context or output length")
    return {
        "prompt_tokens": len(prompt_ids),
        "prompt_sha256": hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest(),
        "tokens": ids,
    }


def compare(rows):
    a = rows[0]
    if (
        len(rows) < 2
        or len({(x["prompt_tokens"], x["prompt_sha256"]) for x in rows}) != 1
    ):
        raise ValueError("Prompt mismatch or missing control")
    return [
        next(
            (
                i
                for i, (l, r) in enumerate(zip(a["tokens"], row["tokens"], strict=True))
                if l != r
            ),
            None,
        )
        for row in rows
    ]


def run(args):
    args.out.mkdir(parents=True)
    if len(set(args.ports)) < 2:
        raise ValueError("Need two servers")
    with args.data.open() as f:
        cases = [json.loads(line)["prompt"] for line in islice(f, 3)]
    if len(cases) != 3:
        raise ValueError("Need three prompts")
    summary = []
    for i, prompt in enumerate(cases):
        rows = []
        for rep in range(2):
            for port in args.ports:
                row = sample(port, args.model, prompt, args.count)
                row.update(port=port, rep=rep)
                (args.out / f"prompt{i}_{port}_{rep}.json").write_text(json.dumps(row))
                rows.append(row)
        diff = compare(rows)
        summary.append(
            {
                "case": i,
                "ports": args.ports,
                "first_divergence": diff,
                "match": all(x is None for x in diff),
            }
        )
        print(summary[-1], flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    return int(not all(x["match"] for x in summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ports", type=int, nargs="+", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", default="hy4-flash-int4-w4a8")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=32)
    raise SystemExit(run(p.parse_args()))
