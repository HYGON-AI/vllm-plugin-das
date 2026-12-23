#!/usr/bin/env bash
set -euo pipefail

workdir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p -- "$workdir/../logs"
log="$(mktemp "$workdir/../logs/tp8_graph_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")"
opts=()
if [[ -v VLLM_HCU_USE_CUSTOM_OPS ]]; then
  opts+=(-e "VLLM_HCU_USE_CUSTOM_OPS=$VLLM_HCU_USE_CUSTOM_OPS")
fi
docker exec -d "${opts[@]}" xiabo_vllm_1221 bash -c '
  exec > "$2" 2>&1
  exec flock --verbose -n -E 75 "$1/../run_tp8.lock" bash "$1/serve_tp8_cudagraph.sh"
' bash "$workdir" "$log"
printf 'Log: %s\n' "$log"
