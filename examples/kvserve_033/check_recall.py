"""Verify a value stored at the beginning of a restored prefix (dedicated server)."""

import argparse
import concurrent.futures
import json
import random
import re
import time
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("port", type=int)
parser.add_argument("--lines", type=int, required=True)
args = parser.parse_args()
url = f"http://127.0.0.1:{args.port}"


def call(path, body=None):
    req = urllib.request.Request(
        url + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as res:
        return res.read().decode() if path == "/metrics" else json.load(res)


model = call("/v1/models")["data"][0]["id"]


def ask(index, warm):
    code = str(random.Random(729187 + index).randrange(10000000, 100000000))
    notes = "".join(
        f"Entry {j}: no changes to the archive.\n" for j in range(args.lines)
    )
    prompt = f"Archive ID: {code}. Remember this ID.\n" + notes
    prompt += (
        "Return 1."
        if warm
        else "What was the archive ID at the beginning? Return just the eight digits."
    )
    answer = call(
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1 if warm else 32,
            "temperature": 0,
            "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    text = answer["choices"][0]["message"]["content"].strip()
    # Keep instruction adherence separate from retention of the eight digits.
    matched = text in (code, f"**{code}**")
    if not warm and not matched:
        print(json.dumps({"index": index, "expected": code, "response": text}))
    return text == code, matched


def counters():
    return {
        k: int(float(v))
        for k, v in re.findall(
            r'^vllm:prompt_tokens_by_source_total\{[^}]*source="([^" ]+)"[^}]*\} ([0-9.eE+-]+)',
            call("/metrics"),
            re.MULTILINE,
        )
    }


with concurrent.futures.ThreadPoolExecutor(16) as pool:
    list(pool.map(lambda i: ask(i, True), range(64)))
    time.sleep(5)
    if not call("/reset_prefix_cache?reset_external=false", {})["success"]:
        raise RuntimeError("GPU cache reset failed")
    before = counters()
    results = list(pool.map(lambda i: ask(i, False), range(64)))
    delta = {k: v - before[k] for k, v in counters().items()}
    print(
        json.dumps(
            {
                "model": model,
                "exact": sum(exact for exact, _ in results),
                "exact_or_bold": sum(ok for _, ok in results),
                "total": len(results),
                "tokens": delta,
            }
        )
    )
    if (
        delta["local_cache_hit"]
        or delta["external_kv_transfer"] <= 0
        or delta["local_compute"] < 0
    ):
        raise RuntimeError("No isolated Store replay")
