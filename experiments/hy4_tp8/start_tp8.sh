#!/usr/bin/env bash
set -euo pipefail

mode=${1-eager}
case "$mode" in
  eager|cudagraph|dfly5) ;;
  *) echo "Usage: $0 [eager|cudagraph|dfly5] [vllm options...]" >&2; exit 2 ;;
esac

workdir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p -- "$workdir/logs"
log="$(mktemp "$workdir/logs/tp8_${mode}_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")"
opts=()
if [[ -v VLLM_HCU_USE_CUSTOM_OPS ]]; then
  opts+=(-e "VLLM_HCU_USE_CUSTOM_OPS=$VLLM_HCU_USE_CUSTOM_OPS")
fi
docker exec -d "${opts[@]}" "${CONTAINER_NAME:-xiabo_vllm_tp8}" bash -c '
  exec > "$2" 2>&1
  exec flock --verbose -n -E 75 "$1/run_tp8.lock" bash "$1/serve_tp8.sh" "${@:3}"
' bash "$workdir" "$log" "$@"
printf 'Log: %s\n' "$log"
