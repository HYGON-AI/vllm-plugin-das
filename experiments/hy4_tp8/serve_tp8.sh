#!/usr/bin/env bash
set -euo pipefail

export HCU_ADAPTER_HOST=vllm
export VLLM_PLUGINS=hcu_adapter
required_capabilities=hy4-ct-w4a8,hy4-vl,hy4-tp8
config_python=""
if command -v python3 >/dev/null 2>&1; then
  config_python=python3
elif command -v python >/dev/null 2>&1; then
  config_python=python
fi
if [[ -n "$config_python" ]] && "$config_python" - "$@" <<'PY'
import json
import re
import sys
from pathlib import Path


def method_from_value(value):
    if isinstance(value, dict):
        if "method" in value:
            return value["method"]
        for key in ("speculative-config", "speculative_config"):
            if key not in value:
                continue
            method = method_from_value(value[key])
            if method is not None:
                return method
        return None
    if not isinstance(value, str):
        return None
    try:
        value = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        try:
            import yaml
            value = yaml.safe_load(value)
        except (ImportError, OSError, TypeError, ValueError):
            match = re.search(r'(?m)^[\x20\t]*method[\x20\t]*:[\x20\t]*["\']?([^\s"\']+)', str(value))
            return match.group(1) if match else None
    return method_from_value(value) if isinstance(value, dict) else None


def config_method(path):
    try:
        return method_from_value(Path(path).read_text())
    except (OSError, UnicodeError):
        return None


config_value = None
cli_value = None
cli_seen = False
args = sys.argv[1:]
index = 0
while index < len(args):
    option = args[index]
    if option in ("--config",):
        index += 1
        if index < len(args):
            config_value = config_method(args[index])
    elif option.startswith("--config="):
        config_value = config_method(option.split("=", 1)[1])
    elif option in ("--speculative-config", "--speculative_config", "-sc"):
        cli_seen = True
        index += 1
        if index < len(args):
            cli_value = method_from_value(args[index])
    elif option.startswith(("--speculative-config=", "--speculative_config=", "-sc=")):
        cli_seen = True
        cli_value = method_from_value(option.split("=", 1)[1])
    elif option in ("--speculative-config.method", "--speculative_config.method", "-sc.method"):
        cli_seen = True
        index += 1
        if index < len(args):
            cli_value = args[index]
    elif option.startswith(("--speculative-config.method=", "--speculative_config.method=", "-sc.method=")):
        cli_seen = True
        cli_value = option.split("=", 1)[1]
    index += 1

if (cli_value if cli_seen else config_value) == "dfly":
    raise SystemExit(0)
raise SystemExit(1)
PY
then
  required_capabilities+=,hy4-dfly
fi
export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES="$required_capabilities"
export HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS=das_hcu_hy4_tp8
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_HCU_USE_CUSTOM_OPS="${VLLM_HCU_USE_CUSTOM_OPS-1}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
export GPU_MAX_HW_QUEUES=4
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
export TOKENIZERS_PARALLELISM=false

exec vllm serve /model_copy/Hy4-Channel-INT4-w4a8 \
  --served-model-name Hy4-Channel-INT4-w4a8 \
  --trust-remote-code \
  --dtype bfloat16 \
  --quantization hcu_hy4_tp8_w4a8 \
  --tensor-parallel-size 8 \
  --moe-backend aiter \
  --attention-backend FLASHMLA_SPARSE \
  --max-model-len 8192 --max-num-batched-tokens 2048 --max-num-seqs 8 \
  --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --default-chat-template-kwargs '{"reasoning_effort":"no_think"}' \
  --no-async-scheduling \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  "$@"
