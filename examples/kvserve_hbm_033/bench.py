"""Dedicated loopback vLLM cold KV benchmark. No request data outside local server."""

import asyncio
import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
from datetime import datetime

import aiohttp

arm = sys.argv[1]
if arm not in ("fp8", "g128", "mix") or not __debug__:
    raise ValueError("expected fp8, g128 or mix and assertions enabled")
url = "http://127.0.0.1:" + str(int(sys.argv[2]))
model = "/model/qwen3/Qwen3-32B.w8a8"
size = 16384
new = 1024
clock = time.perf_counter
sources = ["local_compute", "local_cache_hit", "external_kv_transfer"]


async def metrics(c):
    async with c.get(url + "/metrics") as r:
        r.raise_for_status()
        result = {
            k: 0
            for k in sources
            + ["num_requests_running", "num_requests_waiting", "num_preemptions_total"]
        }
        for line in (await r.text()).splitlines():
            if not line.startswith("vllm:"):
                continue
            k = line[5:].split("{")[0]
            if k == "prompt_tokens_by_source_total":
                k = re.search(r'source="([^"]+)"', line)[1]
            if k in result:
                result[k] += int(float(line.split()[-1]))
        return result


def make(rng, n):
    return [rng.randrange(128, 18000) for _ in range(n)]


base = [make(random.Random(174200 + i), 16320) for i in range(64)]


def payload(i, tag):
    prompt = base[i] + make(random.Random(773100 + tag), 64)
    return json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "temperature": 0,
            "ignore_eos": True,
            "max_tokens": new,
            "stream": True,
            "return_token_ids": True,
            "stream_options": {"include_usage": True},
        },
        separators=(",", ":"),
    ).encode()


async def req(c, body, i):
    start = clock()
    ids = []
    usage = None
    async with c.post(
        url + "/v1/completions", data=body, headers={"Content-Type": "application/json"}
    ) as r:
        if r.status != 200:
            raise RuntimeError((r.status, (await r.text())[:300]))
        async for line in r.content:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            x = json.loads(line[6:])
            usage = x.get("usage") or usage
            for o in x["choices"]:
                if o.get("token_ids"):
                    last = clock()
                    if not ids:
                        first = last
                    ids.extend(o["token_ids"])
    assert (
        len(ids) == new
        and usage["prompt_tokens"] == size
        and usage["completion_tokens"] == new
    ), (len(ids), usage)
    return {
        "i": i,
        "start": start,
        "first": first,
        "last": last,
        "digest": hashlib.sha256(str(ids).encode()).hexdigest()[:12],
    }


async def measure(c, mon, bs, stage, idx, keys):
    bodies = [payload(k, idx * 1000 + i) for i, k in enumerate(keys)]
    assert len(set(bodies)) == bs
    async with mon.post(url + "/reset_prefix_cache?reset_external=false", json={}) as r:
        assert (await r.json())["success"]
    before = await metrics(mon)
    peak = [0, 0]
    stamp = datetime.now().isoformat(timespec="seconds")
    print(stamp, "starting", stage, bs, idx, flush=True)
    jobs = asyncio.gather(*(req(c, b, i) for i, b in enumerate(bodies)))
    while not jobs.done():
        x = await metrics(mon)
        peak = [
            max(p, x["num_requests_" + k]) for p, k in zip(peak, ("running", "waiting"))
        ]
        await asyncio.wait([jobs], timeout=0.5)
    rows = await jobs
    for _ in range(40):
        after = await metrics(mon)
        delta = {k: after[k] - before[k] for k in sources}
        if sum(delta.values()) >= bs * size:
            break
        await asyncio.sleep(0.25)
    duration = max(r["last"] for r in rows) - min(r["start"] for r in rows)
    t = sorted((r["first"] - r["start"]) * 1000 for r in rows)
    p = [(r["last"] - r["first"]) * 1000 / (new - 1) for r in rows]
    if delta != {
        "local_compute": bs * size,
        "local_cache_hit": 0,
        "external_kv_transfer": 0,
    }:
        raise RuntimeError(delta)
    result = {
        "arm": arm,
        "stage": stage,
        "bs": bs,
        "idx": idx,
        "completed": len(rows),
        "input_tokens": size,
        "output_tokens": new,
        "overlap_s": max(
            0, min(r["last"] for r in rows) - max(r["first"] for r in rows)
        ),
        "stamp": stamp,
        "tps": round(bs * new / duration, 3),
        "ttft": round(statistics.median(t), 2),
        "p95": round(t[math.ceil(0.95 * bs) - 1], 2),
        "tpot": round(statistics.median(p), 3),
        "peak": peak,
        "delta": delta,
        "preempt": after["num_preemptions_total"] - before["num_preemptions_total"],
        "seconds": duration,
    }
    print(json.dumps(result), flush=True)
    await asyncio.to_thread(record, {**result, "keys": keys, "rows": rows})
    await asyncio.sleep(2 if stage == "warm" else 1)


def record(data):
    with open(arm + ".jsonl", "a") as f:
        print(json.dumps(data), file=f)


async def main():
    global new
    timeout = aiohttp.ClientTimeout(total=5400, sock_connect=60)
    async with (
        aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=300), timeout=timeout
        ) as c,
        aiohttp.ClientSession(timeout=timeout) as mon,
    ):
        for i in range(600):
            try:
                async with mon.get(url + "/v1/models") as r:
                    if r.status == 200 and (await r.json())["data"][0]["id"] == model:
                        break
            except aiohttp.ClientConnectionError:
                pass
            await asyncio.sleep(2)
        else:
            raise RuntimeError("not ready")
        new = 16
        await measure(c, mon, 1, "warm", 1, [60])
        await measure(c, mon, 4, "warm", 2, list(range(4)))
        new = 1024
        await measure(c, mon, 12, "cold16k", 20, list(range(12)))
        print("DONE", flush=True)


asyncio.run(main())
