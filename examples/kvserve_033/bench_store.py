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
args = parser.parse_args()
url = f"http://127.0.0.1:{args.port}"
model = "/model/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    return opener.open(
        urllib.request.Request(url + path, data, {"Content-Type": "application/json"}),
        timeout=300,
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
        "max_tokens": 128,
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
    assert len(ids) == 128
    return start, first, last, hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:12]


if args.rotate:
    # Seed 9140 was inserted by the primary benchmark. Insert the other
    # two batches before measuring two complete cycles.
    cases = [(8, seed) for seed in [9240, 9340] + [9140, 9240, 9340] * 2]
else:
    cases = [(1, 9120), (1, 9130), (8, 9140)]

for batch, seed in cases:
    prompts = []
    for i in range(batch):
        rng = random.Random(seed + i)
        prompts.append([rng.randrange(128, 18000) for _ in range(16384)])
    repeats = 1 if seed == 9120 else 8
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
                    "ttft_ms": statistics.median((f - s) * 1000 for s, f, l, h in rows),
                    "tpot_ms": statistics.median(
                        (l - f) * 1000 / 127 for s, f, l, h in rows
                    ),
                    "output_tps": 128
                    * batch
                    / (max(r[2] for r in rows) - min(r[0] for r in rows)),
                    "tokens": {k: v - before.get(k, 0) for k, v in counters().items()},
                    "digests": [r[3] for r in rows],
                }
            ),
            flush=True,
        )
