import json
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

base = "http://127.0.0.1:" + str(int(sys.argv[1]))
r = random.Random(611)
samples = [r.sample(range(1, 99), 6) for _ in range(16)]
prefix = (
    ">>> sorted([3, 1, 2])\n[1, 2, 3]\n>>> sorted([15, 3, 19, 12])\n[3, 12, 15, 19]\n"
)


def one(a):
    p = prefix + f">>> sorted({a})\n"
    body = {
        "model": "qw4",
        "prompt": p,
        "temperature": 0,
        "stop": ["\n"],
        "max_tokens": 36,
    }
    request = urllib.request.Request(
        base + "/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as f:
        result = json.load(f)
    text = result["choices"][0]["text"].strip()
    return {
        "input": a,
        "output": text,
        "expected": str(sorted(a)),
        "passed": text == str(sorted(a)),
        "tokens": result["usage"]["completion_tokens"],
    }


all_rows = {}
for bs in [1, 8]:
    with ThreadPoolExecutor(bs) as pool:
        rows = list(pool.map(one, samples))
    all_rows[bs] = rows
    print(bs, sum(x["passed"] for x in rows), "/", len(rows), rows[0], flush=True)
Path(sys.argv[2] + ".answers.json").write_text(json.dumps(all_rows, indent=2))
