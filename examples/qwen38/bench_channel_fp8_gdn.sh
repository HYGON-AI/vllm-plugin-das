#!/usr/bin/env bash
set -euo pipefail

# One concurrency per invocation; warmup is saved separately from measurement.
concurrency="${1:-64}"
if [[ "$#" -gt 1 ]]; then
  echo "Usage: bash $0 [1|2|4|8|16|32|64]" >&2
  exit 2
fi
case "$concurrency" in
  1|2|4|8|16|32|64) ;;
  *) echo "Unsupported concurrency: $concurrency" >&2; exit 2 ;;
esac

mkdir -p "${RESULT_DIR:-benchmark_results}"
cd "${RESULT_DIR:-benchmark_results}"
export HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""
export VLLM_PLUGINS=__disabled__

run_bench() {
  local phase="$1" count="$2" output_len="$3" seed="$4"
  vllm bench serve \
    --base-url "${BASE_URL:-http://127.0.0.1:30016}" \
    --model "${MODEL:-/data1/models/Qwen3.8-27B-Channel-FP8}" \
    --backend openai-chat \
    --endpoint /v1/chat/completions \
    --dataset-name random \
    --random-input-len 4096 \
    --random-output-len "$output_len" \
    --num-prompts "$count" \
    --max-concurrency "$concurrency" \
    --num-warmups 0 \
    --ignore-eos \
    --seed "$seed" \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,95,99 \
    --save-result --save-detailed \
    --result-dir . \
    --result-filename "${phase}_c${concurrency}.json" \
    2>&1 | tee "${phase}_c${concurrency}.log"
}

run_bench warmup "$concurrency" 64 "$((20261211+concurrency))"
run_bench bench "$((concurrency*2))" 1024 "$((20261210+concurrency))"
