import concurrent.futures as cf
import functools
import json
import math
import statistics as st
import sys
import time
import urllib.request as req
from pathlib import Path

url = "http://127.0.0.1:" + str(int(sys.argv[1]))
run = sys.argv[2]


def call(path, data=None):
    return req.urlopen(
        req.Request(
            url + path,
            None if data is None else json.dumps(data).encode(),
            {"Content-Type": "application/json"},
        ),
        timeout=350,
    )


for _ in range(400):
    try:
        if json.load(call("/v1/models"))["data"][0]["id"] == "qw4":
            break
    except (OSError, ValueError) as exc:
        if _ == 399:
            raise RuntimeError() from exc
    time.sleep(3)
else:
    raise RuntimeError("service not ready")


def metrics():
    d = {}
    for line in call("/metrics").read().decode().splitlines():
        if line.startswith(
            (
                "vllm:spec_decode_num_drafts_total",
                "vllm:spec_decode_num_draft_tokens_total",
                "vllm:spec_decode_num_accepted_tokens_total",
                "vllm:num_preemptions_total",
            )
        ):
            k = line.split("{")[0].split(":")[-1].removesuffix("_total")
            d[k] = d.get(k, 0) + int(float(line.split()[-1]))
    return d


long = "long" in sys.argv[3:]


@functools.lru_cache(None)
def encode(prompt):
    return json.load(call("/tokenize", {"model": "qw4", "prompt": prompt}))["tokens"]


def one(i, n=1024 if long else 256):
    topic = [
        "merge two sorted lists",
        "implement a safe LRU cache",
        "find strongly connected components",
        "validate a binary search tree",
        "compute a moving median",
        "verify balanced parentheses",
        "implement topological sort",
        "generate permutations lazily",
    ][i % 8]
    prompt = (
        "Write a Python function to "
        + topic
        + ". Explain the algorithm and give tests including edge cases. Example number "
        + str(i)
        + ".\n\nHere is the implementation:\n\n```python\n"
    )
    if long:
        tokens = encode(prompt)
        body = encode("def sum_of_squares(x):\n    return sum(i*i for i in range(x))\n")
        prompt = (body * 1024)[: 8192 - len(tokens)] + tokens
        assert len(prompt) == 8192
    if not n:
        return
    data = {
        "model": "qw4",
        "prompt": prompt,
        "max_tokens": n,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    first = None
    text = ""
    usage = {}
    with call("/v1/completions", data) as resp:
        for line in resp:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            r = json.loads(line[6:])
            if r.get("usage"):
                usage = r["usage"]
            for c in r.get("choices", []):
                if c.get("text"):
                    if first is None:
                        first = time.perf_counter()
                    text += c["text"]
    end = time.perf_counter()
    assert first and usage["completion_tokens"] == n, (text[:100], usage)
    return dict(
        i=i,
        ttft=(first - start) * 1000,
        tpot=(end - first) * 1000 / (n - 1),
        output=text,
        **usage,
    )


def p90(a):
    return sorted(a)[math.ceil(0.9 * len(a)) - 1]


for b in [1, 4] if long else [1, 4, 8]:
    with cf.ThreadPoolExecutor(b) as pool:
        if long:
            for i in range(4 * b):
                one(i, 0)
        list(pool.map(lambda i: one(i, 48), range(b)))
        print("warmed", b, flush=True)
        before = metrics()
        t = time.perf_counter()
        rows = list(pool.map(one, range(b * 4)))
        dur = time.perf_counter() - t
        delta = {k: v - before.get(k, 0) for k, v in metrics().items()}
        v = dict(
            bs=b,
            count=len(rows),
            elapsed=dur,
            tps=sum(r["completion_tokens"] for r in rows) / dur,
            **delta,
        )
        for k in ["ttft", "tpot", "prompt_tokens"]:
            a = [r[k] for r in rows]
            v[k] = st.mean(a)
            v[k + "_p90"] = p90(a)
        print(json.dumps(v), flush=True)
        Path(f"{run}-{b}.json").write_text(
            json.dumps({"summary": v, "rows": rows}, ensure_ascii=False, indent=2)
        )
