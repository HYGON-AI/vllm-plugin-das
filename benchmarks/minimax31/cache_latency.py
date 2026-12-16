# SPDX-License-Identifier: Apache-2.0
"""Measure time to first completion event on a dedicated loopback server."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

import requests


def measure(session, url, model, tokens, salt, expected_hits, warmup=False):
    payload = dict(
        model=model, prompt=tokens, max_tokens=1, temperature=0, ignore_eos=True,
        stream=True, stream_options={"include_usage": True}, cache_salt=salt,
        request_id=("pfwarm-" if warmup else "latency-") + uuid4().hex,
    )
    first = usage = None
    start = perf_counter_ns()
    with session.post(url + "/v1/completions", json=payload, stream=True, timeout=300) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if line == b"data: [DONE]":
                break
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError("Completion failed")
            if first is None and event.get("choices"):
                first = (perf_counter_ns() - start) / 1e6
            if event.get("usage"):
                usage = event["usage"]
    if first is None or not usage or usage["completion_tokens"] != 1:
        raise RuntimeError("Incomplete stream")
    hits = usage["prompt_tokens_details"]["cached_tokens"]
    if usage["prompt_tokens"] != len(tokens) or hits != expected_hits:
        raise ValueError(f"Expected {expected_hits} cache hits, got {hits}")
    return dict(first_event_ms=first, cached_tokens=hits, prompt_tokens=len(tokens))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Gzipped JSON with tokenized rows")
    parser.add_argument("run", type=Path, help="Shared scheduler audit directory")
    parser.add_argument("--port", type=int, default=18196)
    parser.add_argument("--prefix", type=int, required=True)
    parser.add_argument("--prefix-budget", type=int, required=True)
    parser.add_argument("--suffix-budget", type=int, required=True)
    parser.add_argument("--pairs", type=int, default=4)
    args = parser.parse_args()
    with gzip.open(args.inputs, "rt") as src:
        rows = json.load(src)["rows"]
    if not (0 < args.pairs <= len(rows) and 0 < args.prefix < min(map(len, rows))):
        parser.error("Need a proper prefix and enough input rows")
    url = f"http://127.0.0.1:{args.port}"
    budget = args.run / "prefill_admission_budget.txt"
    if budget.exists():
        parser.error("Run only on an idle benchmark server without an active budget")
    temp = args.run / f"budget-{uuid4().hex}"

    def set_limit(limit):
        temp.write_text(str(limit))
        temp.replace(budget)

    with requests.Session() as session:
        session.trust_env = False
        model = session.get(url + "/v1/models", timeout=20).json()["data"][0]["id"]
        try:
            for index, tokens in enumerate(rows[:args.pairs]):
                pair = {"index": index}
                for warm in (index % 2 == 1, index % 2 == 0):
                    session.post(url + "/reset_prefix_cache", json={}, timeout=30).raise_for_status()
                    set_limit(args.prefix_budget)
                    salt = uuid4().hex
                    if warm:
                        pair["preload"] = measure(session, url, model, tokens[:args.prefix], salt, 0, True)
                        set_limit(args.suffix_budget)
                    pair["hit" if warm else "cold"] = measure(
                        session, url, model, tokens, salt, args.prefix if warm else 0)
                print(json.dumps(pair), flush=True)
        finally:
            budget.unlink(missing_ok=True)
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
