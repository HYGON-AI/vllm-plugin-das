# SPDX-License-Identifier: Apache-2.0
"""Reproducible single-GPU Qwen4 SlimQuant serving, evaluation and decode benchmark."""

from pathlib import Path
import argparse, datetime, json, os, signal, statistics, subprocess, time, urllib.request, random, resource

R = Path("/pod/workspace/qwen4")
MODEL = R / "models/Qwen4-35B-A3B-w8a8-slimquant"
REPO = Path(__file__).resolve().parents[1]
PYTHON = R / "codes/vllm/.venv/bin/python"
BASE = "http://127.0.0.1:8000"
ROOT = Path((R / "logs/w8a8-bs1/latest-path.txt").read_text().strip())


def save(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def http(route, body=None, timeout=30):
    req = urllib.request.Request(
        BASE + route,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return f.read()


def healthy():
    try:
        http("/health", timeout=2)
        return True
    except Exception:
        return False


def alive(pid):
    p = Path("/proc") / str(pid) / "stat"
    return p.exists() and p.read_text().split(")")[1].split()[0] != "Z"


def active():
    return Path((ROOT / "active-experiment.txt").read_text().strip())


def launch(a):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    pidfile = R / "logs/qwen4-35b-a3b/server-8000.pid"
    if pidfile.exists():
        pid = int(pidfile.read_text())
        if alive(pid):
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
            if (
                b"vllm" not in cmd
                or str(R / "models/Qwen4-35B-A3B").encode() not in cmd
                or os.getpgid(pid) != pid
            ):
                raise RuntimeError(f"refusing to stop unrecognized service {pid}")
            save(
                ROOT / f"previous-service-{pid}.json",
                {"pid": pid, "argv": cmd.replace(b"\0", b" ").decode()},
            )
            os.killpg(pid, signal.SIGTERM)
            for _ in range(60):
                if not alive(pid):
                    break
                time.sleep(0.5)
            if alive(pid):
                os.killpg(pid, signal.SIGKILL)
            time.sleep(3)
    d = ROOT / a.label
    d.mkdir(exist_ok=False)
    (d / "trace").mkdir()
    prof = {
        "profiler": "torch",
        "torch_profiler_dir": str(d / "trace"),
        "torch_profiler_with_stack": False,
        "torch_profiler_use_gzip": True,
        "torch_profiler_dump_cuda_time_total": False,
        "ignore_frontend": True,
        "delay_iterations": 8,
        "max_iterations": 24,
    }
    env = {
        **os.environ,
        "MODEL": str(MODEL),
        "GPU_ID": a.gpu,
        "MAX_MODEL_LEN": "16384",
        "GPU_MEMORY_UTILIZATION": "0.55",
        "MAX_NUM_SEQS": "1",
        "HIP_GRAPH_ACCUMULATE_DISPATCH": "0",
        "VLLM_CACHE_ROOT": str(d / "vllm-cache"),
        "HCU_QWEN4_STARTUP_RESERVE_GIB": "68",
        "HCU_QWEN4_TINY_MOE": "0",
        "HCU_QWEN4_SKINNY_GDN": "0",
        "HCU_QWEN4_DECODE_W8A8": str(int(getattr(a, "decode_w8a8", False))),
        "HCU_QWEN4_PACKED_INT8_MOE": str(int(getattr(a, "packed_int8_moe", False))),
        "HCU_QWEN4_PACKED_DENSE_M1": str(int(getattr(a, "packed_dense_m1", False))),
        "HCU_QWEN4_FUSED_INT8_ACTIVATION": str(int(getattr(a, "fused_int8_activation", False))),
        "VLLM_DISABLE_SHARED_EXPERTS_STREAM": str(1 - int(getattr(a, "shared_stream", "1"))),
        "VLLM_SERVER_DEV_MODE": "1",
        "HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS": "das_hcu,das_hcu_flash,das_hcu_slimquant,das_hcu_aiter_int8,das_hcu_qwen4",
        "PYTHONUNBUFFERED": "1",
    }
    cmd = [
        str(R / "scripts/start_qwen4_35b_a3b.sh"),
        "--tokenizer",
        str(R / "models/Qwen4-35B-A3B"),
        "--safetensors-load-strategy",
        "eager",
        "--worker-extension-cls",
        "hcu_vllm_das.qwen4.worker_quant_audit.QuantizationAuditWorker",
        "--profiler-config",
        json.dumps(prof),
    ]
    with (d / "server.log").open("wb") as f:
        p = subprocess.Popen(
            cmd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    pidfile.write_text(str(p.pid) + "\n")
    (ROOT / "active-experiment.txt").write_text(str(d) + "\n")
    save(
        d / "service.json",
        {
            "pid": p.pid,
            "argv": cmd,
            "env_overrides": {
                k: env[k]
                for k in [
                    "MODEL",
                    "GPU_ID",
                    "MAX_MODEL_LEN",
                    "GPU_MEMORY_UTILIZATION",
                    "MAX_NUM_SEQS",
                    "HIP_GRAPH_ACCUMULATE_DISPATCH",
                    "VLLM_CACHE_ROOT",
                    "HCU_QWEN4_STARTUP_RESERVE_GIB",
                    "HCU_QWEN4_TINY_MOE",
                    "HCU_QWEN4_SKINNY_GDN",
                    "HCU_QWEN4_DECODE_W8A8",
                    "HCU_QWEN4_PACKED_INT8_MOE",
                    "HCU_QWEN4_PACKED_DENSE_M1",
                    "HCU_QWEN4_FUSED_INT8_ACTIVATION",
                    "VLLM_DISABLE_SHARED_EXPERTS_STREAM",
                    "VLLM_SERVER_DEV_MODE",
                    "HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS",
                ]
            },
        },
    )
    print("LAUNCHED", p.pid, d, flush=True)


def status(a):
    d = active()
    s = json.loads((d / "service.json").read_text())
    print("DIR", d, "ALIVE", alive(s["pid"]), "HEALTH", healthy())
    print((d / "server.log").read_text(errors="replace")[-10000:])


def audit(a):
    d = active()
    raw = http("/collective_rpc", {"method": "qwen4_quantization_audit"}, timeout=120)
    data = json.loads(raw)
    save(d / "runtime-quantization-audit.json", data)
    print(json.dumps(data, ensure_ascii=False)[:5000], flush=True)


def request_stream(tokens, seed):
    rng = random.Random(seed)
    prompt = [rng.randrange(1000, 30000) for _ in range(8192)]
    body = {
        "model": "Qwen4-35B-A3B",
        "prompt": prompt,
        "max_tokens": tokens,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": seed,
    }
    req = urllib.request.Request(
        BASE + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    timestamps = []
    streamed_ids = []
    text = ""
    usage = None
    with urllib.request.urlopen(req, timeout=600) as f:
        for raw in f:
            if not raw.startswith(b"data: ") or raw.strip() == b"data: [DONE]":
                continue
            data = json.loads(raw[6:])
            now = time.perf_counter()
            if data.get("usage"):
                usage = data["usage"]
            for c in data.get("choices", []):
                if c.get("token_ids"):
                    timestamps.append(now - started)
                    streamed_ids.extend(c["token_ids"])
                text += c.get("text", "")
    assert (
        usage
        and usage["prompt_tokens"] == 8192
        and usage["completion_tokens"] == tokens
    ), usage
    assert len(streamed_ids) == tokens, (len(streamed_ids), tokens)
    tpot = (timestamps[-1] - timestamps[0]) / (tokens - 1) * 1000
    return {
        "prompt_tokens": 8192,
        "output_tokens": tokens,
        "tpot_ms": tpot,
        "decode_tps": 1000 / tpot,
        "ttft_s": timestamps[0],
        "duration_s": time.perf_counter() - started,
        "stream_timestamps_s": timestamps,
        "output_token_ids": streamed_ids,
        "text": text,
        "usage": usage,
    }


def bench(a):
    d = active()
    o = d / a.label
    o.mkdir(exist_ok=False)
    save(
        o / "settings.json",
        {
            "input_tokens": 8192,
            "output_tokens": 1024,
            "num_prompts": a.repeat,
            "max_concurrency": 1,
            "warmups": 1,
            "temperature": 0,
            "ignore_eos": True,
            "return_token_ids": True,
            "seed_start": 8193,
            "model": str(MODEL),
            "metric": "1000 / mean_request_tpot_ms; prefill excluded",
        },
    )
    print("WARMUP", flush=True)
    request_stream(128, 3100)
    (o / "metrics-before.prom").write_bytes(http("/metrics"))
    rows = []
    for i in range(a.repeat):
        row = request_stream(1024, 8193 + i)
        save(o / f"request-{i}.json", row)
        rows.append(
            {
                k: v
                for k, v in row.items()
                if k not in ("stream_timestamps_s", "output_token_ids", "text")
            }
        )
        mean = sum(x["tpot_ms"] for x in rows) / len(rows)
        ordered = sorted(x["tpot_ms"] for x in rows)
        position = (len(ordered) - 1) * 0.95
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        p95 = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
        save(
            o / "summary.json",
            {
                "requests": rows,
                "count": len(rows),
                "mean_tpot_ms": mean,
                "decode_tps": 1000 / mean,
                "p95_tpot_ms": p95,
                "max_tpot_ms": max(ordered),
                "min_request_decode_tps": 1000 / max(ordered),
                "stdev_tpot_ms": statistics.stdev(ordered) if len(ordered) > 1 else 0,
                "includes_prefill": False,
            },
        )
        print(i, json.dumps(rows[-1]), flush=True)
    (o / "metrics-after.prom").write_bytes(http("/metrics"))


def trace(a):
    d = active()
    request_stream(128, 3100)
    http(
        "/start_profile",
        {"profile_prefix": a.label, "delay_iterations": 8, "max_iterations": 24},
        timeout=60,
    )
    save(d / "trace" / f"{a.label}-request.json", request_stream(256, 4097))
    http("/stop_profile", {}, timeout=180)
    files = list((d / "trace").glob(a.label + "*.pt.trace.json.gz"))
    assert files
    save(
        d / "trace" / f"{a.label}-status.json",
        {"state": "complete", "files": [str(p) for p in files]},
    )
    print("TRACE", files, flush=True)


def watch(a):
    with (ROOT / "gpu-watch.jsonl").open("a", buffering=1) as f:
        while True:
            try:
                smi = json.loads(
                    subprocess.check_output(
                        ["rocm-smi", "--showmeminfo", "vram", "--json"], text=True
                    )
                )
                row = {
                    "time": datetime.datetime.now().isoformat(),
                    "memory": smi,
                    "healthy": healthy(),
                }
                if (ROOT / "active-experiment.txt").exists():
                    d = active()
                    s = json.loads((d / "service.json").read_text())
                    row.update(active=str(d), alive=alive(s["pid"]))
                f.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
                if row.get("alive") is False and not row["healthy"]:
                    log = (d / "server.log").read_text(errors="replace")
                    if any(
                        message in log
                        for message in ("out of memory", "Insufficient free GPU memory")
                    ):
                        free = {
                            card.removeprefix("card"): (
                                int(info["vram Total Memory (MiB)"])
                                - int(info["vram Total Used Memory (MiB)"])
                            )
                            / 1024
                            for card, info in smi.items()
                        }
                        available = [gpu for gpu, gib in free.items() if gib >= 84]
                        if available:
                            gpu = max(available, key=lambda gpu: free[gpu])
                            launch(
                                argparse.Namespace(
                                    label="w8a8-memory-recovery-"
                                    + time.strftime("%H%M%S"),
                                    gpu=gpu,
                                    decode_w8a8=s["env_overrides"].get("HCU_QWEN4_DECODE_W8A8") == "1",
                                    shared_stream=str(1 - int(s["env_overrides"].get("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "0"))),
                                    packed_int8_moe=s["env_overrides"].get("HCU_QWEN4_PACKED_INT8_MOE", "0") == "1",
                                    packed_dense_m1=s["env_overrides"].get("HCU_QWEN4_PACKED_DENSE_M1", "0") == "1",
                                    fused_int8_activation=s["env_overrides"].get("HCU_QWEN4_FUSED_INT8_ACTIVATION", "0") == "1",
                                )
                            )
                            recovered = active()
                            with (recovered / "pipeline.log").open(
                                "wb"
                            ) as pipeline_log:
                                process = subprocess.Popen(
                                    [
                                        str(PYTHON),
                                        "-u",
                                        str(REPO / "tools/qwen4_w8a8_pipeline.py"),
                                    ],
                                    stdout=pipeline_log,
                                    stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL,
                                    start_new_session=True,
                                )
                            (recovered / "pipeline.pid").write_text(str(process.pid))
            except Exception as e:
                print(type(e).__name__, str(e), flush=True)
            time.sleep(120)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=["launch", "status", "audit", "bench", "trace", "watch"]
    )
    p.add_argument("--label", default="w8a8-mtp3-" + time.strftime("%H%M%S"))
    p.add_argument("--gpu", default="0")
    p.add_argument("--repeat", type=int, default=20)
    p.add_argument("--decode-w8a8", action="store_true")
    p.add_argument("--packed-int8-moe", action="store_true")
    p.add_argument("--packed-dense-m1", action="store_true")
    p.add_argument("--fused-int8-activation", action="store_true")
    p.add_argument("--shared-stream", choices=["0", "1"], default="1")
    a = p.parse_args()
    globals()[a.action](a)
