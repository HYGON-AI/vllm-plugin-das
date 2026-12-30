# SPDX-License-Identifier: Apache-2.0
"""Run only against the dedicated, loopback-only dev server in the recipe."""

import argparse
import concurrent.futures
import hashlib
import json
import random
import statistics
import time
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("port", type=int)
parser.add_argument("--rotate", action="store_true", help="Follow up with 24 prefixes")
parser.add_argument("--model", default="qwen4")
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--input-len", type=int, default=16384)
parser.add_argument("--output-len", type=int, default=128)
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--seed", type=int, default=9140)
args = parser.parse_args()
if min(args.batch, args.input_len, args.repeats) < 1 or args.output_len < 2:
    parser.error(
        "require positive batch, input length, repeats and at least two output tokens"
    )
url = f"http://127.0.0.1:{args.port}"
model = args.model
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    return opener.open(
        urllib.request.Request(url + path, data, {"Content-Type": "application/json"}),
        timeout=1800,
    )


def counters():
    with request("/metrics") as response:
        return {
            line.split('source="')[1].split('"')[0]: int(float(line.split()[-1]))
            for line in response.read().decode().splitlines()
            if line.startswith("vllm:prompt_tokens_by_source_total{")
        }


def generate(prompt):
    body = {
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": True,
        "max_tokens": args.output_len,
        "stream_options": {"include_usage": True},
    }
    ids = []
    start = time.monotonic()
    with request("/v1/completions", body) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            item = json.loads(line[6:])
            if item.get("usage"):
                assert item["usage"]["prompt_tokens"] == len(prompt)
            for choice in item["choices"]:
                if choice.get("token_ids"):
                    last = time.monotonic()
                    if not ids:
                        first = last
                    ids.extend(choice["token_ids"])
    assert len(ids) == args.output_len
    return start, first, last, hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:12]


if args.rotate:
    # Seed 9140 was inserted by the primary benchmark. Insert the other
    # two batches before measuring two complete cycles.
    cases = [(8, seed) for seed in [9240, 9340] + [9140, 9240, 9340] * 2]
else:
    cases = [(1, args.seed - 20), (args.batch, args.seed)]

for batch, seed in cases:
    prompts = []
    for i in range(batch):
        rng = random.Random(seed + i)
        prompts.append([rng.randrange(128, 18000) for _ in range(args.input_len)])
    repeats = 1 if seed == args.seed - 20 else args.repeats
    stages = ["rotate"] if args.rotate else ["cold", "gpu"] + ["store"] * repeats
    for stage in stages:
        time.sleep(2)
        if stage != "gpu":
            with request("/reset_prefix_cache?reset_external=false", {}) as res:
                assert json.load(res)["success"]
        before = counters()
        with concurrent.futures.ThreadPoolExecutor(batch) as pool:
            rows = list(pool.map(generate, prompts))
        time.sleep(1)
        print(
            json.dumps(
                {
                    "seed": seed,
                    "stage": stage,
                    "bs": batch,
                    "input_len": args.input_len,
                    "output_len": args.output_len,
                    "ttft_mean_ms": statistics.mean(
                        (f - s) * 1000 for s, f, l, h in rows
                    ),
                    "tpot_mean_ms": statistics.mean(
                        (l - f) * 1000 / (args.output_len - 1) for s, f, l, h in rows
                    ),
                    "ttft_ms": statistics.median((f - s) * 1000 for s, f, l, h in rows),
                    "tpot_ms": statistics.median(
                        (l - f) * 1000 / (args.output_len - 1) for s, f, l, h in rows
                    ),
                    "output_tps": args.output_len
                    * batch
                    / (max(r[2] for r in rows) - min(r[0] for r in rows)),
                    "tokens": {k: v - before.get(k, 0) for k, v in counters().items()},
                    "digests": [r[3] for r in rows],
                }
            ),
            flush=True,
        )
