"""Select vLLM's own CPU platform in an isolated, HTTP-only benchmark venv."""
import os

def detect():
    if os.environ.get("HY4_BENCH_CPU_ONLY") == "1":
        return "vllm.platforms.cpu.CpuPlatform"
    return None
