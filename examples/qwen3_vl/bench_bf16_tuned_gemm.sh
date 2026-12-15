#!/usr/bin/env bash
set -euo pipefail
export HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" VLLM_PLUGINS=""
cd "${RESULT_DIR:?Create RESULT_DIR and pass its absolute path}"
run_bench() {
 local c="$1" phase="$2" output="$3" prompts="$4" seed="$5"
 vllm bench serve \
  --base-url "${BASE_URL:-http://127.0.0.1:8010}" --model "${MODEL:-/data1/models/Qwen3-VL-8B-Instruct}" \
  --backend openai-chat --endpoint /v1/chat/completions \
  --dataset-name random-mm --random-input-len 30 --random-output-len "$output" \
  --random-mm-limit-mm-per-prompt '{"image":1,"video":0}' \
  --random-mm-bucket-config '{(448,448,1):1.0}' \
  --num-prompts "$prompts" --max-concurrency "$c" --num-warmups 0 \
  --ignore-eos --temperature 0 --seed "$seed" \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99 \
  --save-result --save-detailed --result-dir . --result-filename "${phase}_c${c}.json" \
  > "${phase}_c${c}.log" 2>&1
}
if (( $# )); then stages=("$@"); else stages=(1 2 4 8 16 32 64); fi
for c in "${stages[@]}"; do
 echo "WARMUP concurrency=$c $(date -Iseconds)"
 run_bench "$c" warmup 32 "$c" "$((20261209+c+2000000))"
 echo "MEASURE concurrency=$c $(date -Iseconds)"
 run_bench "$c" bench 300 "$((c*2))" "$((20261209+c+3000000))"
 echo "COMPLETED concurrency=$c $(date -Iseconds)"
done
