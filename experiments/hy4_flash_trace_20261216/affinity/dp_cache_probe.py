"""Repeat a short prompt to diagnose cache locality on an idle DP16 endpoint.

This internal comparison performs no KV handoff and produces no benchmark score.
"""

import argparse
import json
import re
import secrets
import time
import urllib.request
from urllib.parse import urlsplit

_METRICS = (
    "prefix_cache_hits_total",
    "prefix_cache_queries_total",
    "num_preemptions_total",
    "num_requests_running",
    "num_requests_waiting",
)
_PATTERN = re.compile(
    r"vllm:(" + "|".join(_METRICS) + r')\{[^}]*\bengine="(\d+)"[^}]*\}\s+(\S+)'
)
_EXPECTED = {(key, rank) for key in _METRICS for rank in range(16)}


def check(base, model, count=6, *, sticky=False):
    base = base.rstrip("/")
    url = urlsplit(base)
    if url.scheme not in ("http", "https") or not url.hostname:
        raise ValueError("Provide an HTTP or HTTPS endpoint")
    if not model or not 1 <= count <= 18:
        raise ValueError("Provide a model and a count from 1 to 18")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def metrics():
        with opener.open(base + "/metrics", timeout=8) as response:
            lines = response.read().decode().splitlines()
        profile = {}
        for line in lines:
            match = _PATTERN.match(line)
            if match:
                profile[match[1], int(match[2])] = int(float(match[3]))
        if profile.keys() != _EXPECTED:
            raise RuntimeError(f"Unexpected DP16 metrics: {profile.keys() ^ _EXPECTED}")
        if any(v for (key, _), v in profile.items() if key.startswith("num_requests")):
            raise RuntimeError("Endpoint has running or waiting requests")
        return profile

    text = "replay " + secrets.token_hex(12) + " " + "measure " * 512
    data = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}],
        "max_completion_tokens": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
        "temperature": 0.9,
    }).encode()
    headers = {"Content-Type": "application/json"}
    last = metrics()
    for i in range(count):
        usage = None
        request = urllib.request.Request(
            base + "/v1/chat/completions", data=data, headers=headers
        )
        with opener.open(request, timeout=120) as response:
            for raw in response:
                if raw.startswith(b"data:") and not raw.strip().endswith(b"[DONE]"):
                    usage = json.loads(raw[5:]).get("usage") or usage
        if not usage or usage.get("completion_tokens") != 1:
            raise RuntimeError(f"Expected one completion token, got {usage!r}")

        for _ in range(25):
            after = metrics()
            delta = {
                rank: value - last[key, rank]
                for (key, rank), value in after.items()
                if key == "prefix_cache_queries_total" and value != last[key, rank]
            }
            if delta:
                break
            time.sleep(0.2)
        if len(delta) != 1:
            raise RuntimeError(f"Expected one engine to process the prompt, got {delta}")
        rank, query = next(iter(delta.items()))
        if query != usage.get("prompt_tokens"):
            raise RuntimeError(f"Prompt accounting mismatch: {query}, {usage!r}")
        if any(
            value != last[key, r]
            for (key, r), value in after.items()
            if key == "num_preemptions_total"
        ):
            raise RuntimeError("Preemption count changed during probe")
        hits = after["prefix_cache_hits_total", rank] - last["prefix_cache_hits_total", rank]
        print(json.dumps({
            "attempt": i + 1, "engine": rank, "queries": query, "hits": hits,
        }), flush=True)
        if sticky:
            if i == 0:
                headers["X-data-parallel-rank"] = str(rank)
            elif int(headers["X-data-parallel-rank"]) != rank:
                raise RuntimeError("Service ignored the rank header")
        last = after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Server base URL without /v1")
    parser.add_argument("model", help="Served model name")
    parser.add_argument("count", type=int, choices=range(1, 19))
    parser.add_argument("--stick-to-first", action="store_true",
                        help="Pin subsequent requests to the first engine")
    args = parser.parse_args()
    check(args.base, args.model, args.count, sticky=args.stick_to_first)


if __name__ == "__main__":
    main()
