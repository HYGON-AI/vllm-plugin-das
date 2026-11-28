#!/usr/bin/env bash
# API1 variant: rank0 runs one API process for global DP request routing.
# Full serve: 4-GPU/node supernode vLLM for Kimi-K3 (DP + EP + DeepEP LL)
# Based on ll_smoke_dp_ep_kimi_k3_4gpu_supernode.sh with smoke knobs removed:
#   - no VLLM_SKIP_WEIGHT
#   - no --hf-overrides num_hidden_layers
#   - full model + real weights
# DSpark speculative decoding is OPT-IN (same script on every node):
#   ./ll_serve_dp_ep_kimi_k3_4gpu_supernode.sh --tp 8 --dp 2 \
#       --dspark-model /path/to/DSpark
#   (env form: KIMI3_DSPARK_MODEL=/path/to/DSpark). Without it, behavior is
#   identical to the non-DSpark script. Layered/skipped weight loading
#   (VLLM_SKIP_WEIGHT, --hf-overrides num_hidden_layers) is intentionally NOT
#   part of this script.
# KV cache default remains 16 GiB (env: KIMI3_KV_CACHE_BYTES).
#
# Usage examples (run on every node in nodes.txt):
#   ./ll_serve_dp_ep_kimi_k3_4gpu_supernode.sh --tp 8 --dp 2
#   ./ll_serve_dp_ep_kimi_k3_4gpu_supernode.sh --tp 4 --dp 4
#   ./ll_serve_dp_ep_kimi_k3_4gpu_supernode.sh --tp 8 --dp 2 --dspark-model /path/to/DSpark
#
# Launch modes (vLLM mp backend):
#   colocated (TP <= GPUs/node, DP>1): ONLY data-parallel-size-local / address /
#     rpc-port / start-rank  (nnodes stays 1; each DP rank's TP fits on one node)
#   pure TP/PP across nodes (DP=1): ONLY --nnodes/--node-rank/--master-addr
#   span (TP > GPUs/node AND DP>1): BOTH --nnodes/... AND -dp (size-local inferred
#     to 1 per node; node_rank_within_dp>0 nodes are TP workers of that DP rank)
# Non-rank0 adds --headless (API only on global node 0).
#
# === 2026-10-13 one-liner wrapper (lwc) ===
# Quick start (auto-backgrounds itself; no export / nohup / redirect needed):
#   bash kimik3_dpep_start.sh               # 8-node x 4-GPU topology => TP4/DP8, DSpark on
#   bash kimik3_dpep_start.sh --dry-run     # print planned command only, nothing starts
#   KIMI3_DSPARK_MODEL=off bash kimik3_dpep_start.sh      # disable DSpark
#   KIMI3_FOREGROUND=1 bash kimik3_dpep_start.sh          # legacy foreground + tee logging
#   KIMI3_FORCE=1                           # override the double-start guard
# Log: <script_dir>/log_dir/<YYYYMMDD>/kimi3_dpep_dp<DP>_tp<TP>_<hostname>_<YYYYMMDD_HHMMSS>.log
set -euo pipefail
ORIG_ARGS=("$@")

usage() {
  cat <<'EOF'
Usage: ll_serve_dp_ep_kimi_k3_4gpu_supernode.sh [options]

Quick start (auto-background, per-node timestamped log):
  bash kimik3_dpep_start.sh               # TP4/DP8 on 8x4 GPU topology, DSpark on
  bash kimik3_dpep_start.sh --dry-run     # print planned command only (no vllm started)

Options (CLI > env > default):
  --dry-run              Print the exact planned vllm serve command and exit
  --tp N                 Tensor parallel size          (env: KIMI3_TP)
  --dp N                 Global data parallel size     (env: KIMI3_DP_SIZE)
  --dp-local N           DP ranks on this node         (env: KIMI3_DP_SIZE_LOCAL)
                         (colocated mode only; ignored in span mode)
  --gpus-per-node N      GPUs visible on this node     (env: KIMI3_GPUS_PER_NODE, default 4)
  --model PATH           Model directory               (env: KIMI3_MODEL_DIR)
  --quant NAME           --quantization NAME           (env: KIMI3_QUANTIZATION, default slimquant_w4a8)
  --rpc-port N           data-parallel-rpc-port        (env: KIMI3_DP_RPC_PORT, default 1127)
  --dspark-model PATH    DSpark draft model dir; sets this to ENABLE DSpark
                         (env: KIMI3_DSPARK_MODEL, default: /llm-models/vllm-Kimi-K3-DSpark;
                          set KIMI3_DSPARK_MODEL=off|none|0 to disable)
  --dspark-tokens N      num_speculative_tokens        (env: KIMI3_DSPARK_NUM_TOKENS, default 7)
  --dspark-synth-accept-len N
                         synthetic_acceptance_length   (env: KIMI3_DSPARK_SYNTHETIC_ACCEPTANCE_LENGTH, default 6)
  --dspark-reject-method NAME
                         rejection_sample_method       (env: KIMI3_DSPARK_REJECTION_METHOD, default synthetic)
  -h, --help             Show this help

Defaults for N nodes x 4 GPUs: DP=N TP=4 (colocated).
Span example (4 nodes): --tp 8 --dp 2  (each DP rank uses 2 nodes x 4 GPUs).
DSpark is ON by default (env default /llm-models/vllm-Kimi-K3-DSpark); the draft
model path must exist on every node (checked per node, fail-fast).
EOF
}

# ---------- CLI (overrides env) ----------
CLI_TP=""
CLI_DP=""
CLI_DP_LOCAL=""
CLI_GPUS=""
CLI_MODEL=""
CLI_QUANT=""
CLI_RPC=""
CLI_DSPARK_MODEL=""
CLI_DSPARK_TOKENS=""
CLI_DSPARK_SYNTH_ACC_LEN=""
CLI_DSPARK_REJECT=""
DRY_RUN="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tp)              CLI_TP="$2"; shift 2 ;;
    --dp)              CLI_DP="$2"; shift 2 ;;
    --dp-local)        CLI_DP_LOCAL="$2"; shift 2 ;;
    --gpus-per-node)   CLI_GPUS="$2"; shift 2 ;;
    --model)           CLI_MODEL="$2"; shift 2 ;;
    --quant|--quantization) CLI_QUANT="$2"; shift 2 ;;
    --rpc-port)        CLI_RPC="$2"; shift 2 ;;
    --dspark-model)    CLI_DSPARK_MODEL="$2"; shift 2 ;;
    --dspark-tokens)   CLI_DSPARK_TOKENS="$2"; shift 2 ;;
    --dspark-synth-accept-len) CLI_DSPARK_SYNTH_ACC_LEN="$2"; shift 2 ;;
    --dspark-reject-method)    CLI_DSPARK_REJECT="$2"; shift 2 ;;
    --dry-run)         DRY_RUN="1"; shift ;;
    -h|--help)         usage; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

# ---------- nodes.txt ----------
# 2026-10-14: launcher lives at container-local /opt/kimi3_launch.sh; nodes.txt
# stays in the shared workspace (absolute anchor; env still overrides).
NODES_FILE="${KIMI3_NODES_FILE:-/pod/workspace/nodes.txt}"
HOST="$(hostname -s)"; HOST="${HOST%%.*}"

NODE_RANK=""; NNODES=0; MASTER_ADDR=""
while read -r line || [[ -n "${line}" ]]; do
  line="${line%%#*}"; line="$(echo "${line}" | xargs)"
  [[ -z "${line}" ]] && continue
  node_host="${line%% *}"
  node_ip="${line#* }"
  [[ ${NNODES} -eq 0 ]] && MASTER_ADDR="${node_ip}"
  [[ "${node_host}" == "${HOST}" ]] && NODE_RANK="${NNODES}"
  NNODES=$((NNODES + 1))
done < "${NODES_FILE}"

[[ -n "${NODE_RANK}" ]] || { echo "${HOST} not in ${NODES_FILE}" >&2; exit 1; }
[[ "${NNODES}" -gt 0 ]] || { echo "No nodes found in ${NODES_FILE}" >&2; exit 1; }

# ---------- DSpark default ON (matches historical launch env); opt out: off/none/0 ----------
export KIMI3_DSPARK_MODEL="${KIMI3_DSPARK_MODEL:-/pod/dspark_models/Kimi-K3.1-Pro-DSpark-preview}"
case "${KIMI3_DSPARK_MODEL}" in
  off|none|0|OFF|NONE) unset KIMI3_DSPARK_MODEL ;;
esac

# ---------- sizing (CLI > env > auto) ----------
GPUS_PER_NODE="${CLI_GPUS:-${KIMI3_GPUS_PER_NODE:-4}}"
DP_RPC_PORT="${CLI_RPC:-${KIMI3_DP_RPC_PORT:-1127}}"
MASTER_PORT="${KIMI3_MASTER_PORT:-29501}"
MODEL_DIR="/llm_models/Kimi-K3.1-Pro-CHANNEL-INT4-w4a8"
QUANTIZATION="${CLI_QUANT:-${KIMI3_QUANTIZATION:-slimquant_w4a8}}"
TOTAL_GPUS=$((NNODES * GPUS_PER_NODE))

TP="${CLI_TP:-${KIMI3_TP:-}}"
DP_SIZE="${CLI_DP:-${KIMI3_DP_SIZE:-}}"
DP_SIZE_LOCAL="${CLI_DP_LOCAL:-${KIMI3_DP_SIZE_LOCAL:-}}"

# Case A: neither TP nor DP -> default colocated DP=NNODES TP=GPUS
if [[ -z "${TP}" && -z "${DP_SIZE}" ]]; then
  DP_SIZE="${NNODES}"
  DP_SIZE_LOCAL="${DP_SIZE_LOCAL:-1}"
  TP=$((GPUS_PER_NODE / DP_SIZE_LOCAL))
fi

# Case B: only TP
if [[ -n "${TP}" && -z "${DP_SIZE}" ]]; then
  if [[ $((TOTAL_GPUS % TP)) -ne 0 ]]; then
    echo "TOTAL_GPUS=${TOTAL_GPUS} not divisible by TP=${TP}" >&2
    exit 1
  fi
  DP_SIZE=$((TOTAL_GPUS / TP))
  if [[ "${TP}" -le "${GPUS_PER_NODE}" ]]; then
    if [[ $((GPUS_PER_NODE % TP)) -ne 0 ]]; then
      echo "GPUS_PER_NODE=${GPUS_PER_NODE} not divisible by TP=${TP}" >&2
      exit 1
    fi
    DP_SIZE_LOCAL="${DP_SIZE_LOCAL:-$((GPUS_PER_NODE / TP))}"
  else
    DP_SIZE_LOCAL="${DP_SIZE_LOCAL:-1}"
  fi
fi

# Case C: only DP
if [[ -z "${TP}" && -n "${DP_SIZE}" ]]; then
  if [[ $((TOTAL_GPUS % DP_SIZE)) -ne 0 ]]; then
    echo "TOTAL_GPUS=${TOTAL_GPUS} not divisible by DP=${DP_SIZE}" >&2
    exit 1
  fi
  TP=$((TOTAL_GPUS / DP_SIZE))
  if [[ "${TP}" -le "${GPUS_PER_NODE}" ]]; then
    if [[ $((DP_SIZE % NNODES)) -ne 0 ]]; then
      echo "DP=${DP_SIZE} not divisible by NNODES=${NNODES}" >&2
      exit 1
    fi
    DP_SIZE_LOCAL="${DP_SIZE_LOCAL:-$((DP_SIZE / NNODES))}"
  else
    DP_SIZE_LOCAL="${DP_SIZE_LOCAL:-1}"
  fi
fi

# Case D: both TP and DP set
if [[ -n "${TP}" && -n "${DP_SIZE}" ]]; then
  if [[ -z "${DP_SIZE_LOCAL}" ]]; then
    if [[ "${TP}" -le "${GPUS_PER_NODE}" ]]; then
      if [[ $((GPUS_PER_NODE % TP)) -ne 0 ]]; then
        echo "GPUS_PER_NODE=${GPUS_PER_NODE} not divisible by TP=${TP}" >&2
        exit 1
      fi
      DP_SIZE_LOCAL=$((GPUS_PER_NODE / TP))
    else
      DP_SIZE_LOCAL=1
    fi
  fi
fi

# Launch mode: colocated (TP fits on one node) vs span (TP across nodes)
LAUNCH_MODE="colocated"
if [[ "${TP}" -gt "${GPUS_PER_NODE}" ]]; then
  LAUNCH_MODE="span"
fi

DP_START_RANK=$((NODE_RANK * DP_SIZE_LOCAL))

# ---------- DSpark (opt-in; no layered/skipped weight loading here) ----------
DSPARK_MODEL="${CLI_DSPARK_MODEL:-${KIMI3_DSPARK_MODEL:-}}"
DSPARK_NUM_TOKENS="${CLI_DSPARK_TOKENS:-${KIMI3_DSPARK_NUM_TOKENS:-7}}"
DSPARK_SYNTH_ACC_LEN="${CLI_DSPARK_SYNTH_ACC_LEN:-${KIMI3_DSPARK_SYNTHETIC_ACCEPTANCE_LENGTH:-5}}"
DSPARK_REJECT_METHOD="${CLI_DSPARK_REJECT:-${KIMI3_DSPARK_REJECTION_METHOD:-synthetic}}"

SPECG_ARGS=()
if [[ -n "${DSPARK_MODEL}" ]]; then
  for val in "${DSPARK_NUM_TOKENS}" "${DSPARK_SYNTH_ACC_LEN}"; do
    [[ "${val}" =~ ^[1-9][0-9]*$ ]] || {
      echo "DSpark: invalid positive integer: ${val}" >&2
      exit 1
    }
  done
  SPECG_ARGS=(
    --speculative-config "{\"model\":\"${DSPARK_MODEL}\",\"num_speculative_tokens\":${DSPARK_NUM_TOKENS},\"method\":\"dspark\",\"synthetic_acceptance_length\":${DSPARK_SYNTH_ACC_LEN},\"rejection_sample_method\":\"${DSPARK_REJECT_METHOD}\"}"
  )
fi

# ---------- validate ----------
if [[ "${TP}" -lt 1 || "${DP_SIZE}" -lt 1 || "${DP_SIZE_LOCAL}" -lt 1 ]]; then
  echo "Invalid sizing: TP=${TP} DP=${DP_SIZE} DP_LOCAL=${DP_SIZE_LOCAL}" >&2
  exit 1
fi
if [[ $((DP_SIZE * TP)) -ne "${TOTAL_GPUS}" ]]; then
  echo "Error: DP*TP=$((DP_SIZE * TP)) must equal TOTAL_GPUS=${TOTAL_GPUS} (NNODES=${NNODES} x GPUS=${GPUS_PER_NODE})" >&2
  exit 1
fi
if [[ "${LAUNCH_MODE}" == "colocated" ]]; then
  if [[ $((DP_SIZE_LOCAL * TP)) -ne "${GPUS_PER_NODE}" ]]; then
    echo "Error (colocated): DP_LOCAL*TP=$((DP_SIZE_LOCAL * TP)) must equal GPUS_PER_NODE=${GPUS_PER_NODE}" >&2
    exit 1
  fi
  if [[ $((NNODES * DP_SIZE_LOCAL)) -ne "${DP_SIZE}" ]]; then
    echo "Error (colocated): NNODES*DP_LOCAL=$((NNODES * DP_SIZE_LOCAL)) must equal DP=${DP_SIZE}" >&2
    exit 1
  fi
  if [[ $((DP_START_RANK + DP_SIZE_LOCAL)) -gt "${DP_SIZE}" ]]; then
    echo "Error: start_rank=${DP_START_RANK} + local=${DP_SIZE_LOCAL} > DP=${DP_SIZE}" >&2
    exit 1
  fi
else
  # span: each DP rank uses TP/GPUS_PER_NODE nodes
  if [[ $((TP % GPUS_PER_NODE)) -ne 0 ]]; then
    echo "Error (span): TP=${TP} must be divisible by GPUS_PER_NODE=${GPUS_PER_NODE}" >&2
    exit 1
  fi
  NODES_PER_DP=$((TP / GPUS_PER_NODE))
  if [[ $((NNODES % NODES_PER_DP)) -ne 0 ]]; then
    echo "Error (span): NNODES=${NNODES} not divisible by NODES_PER_DP=${NODES_PER_DP}" >&2
    exit 1
  fi
  if [[ $((NNODES / NODES_PER_DP)) -ne "${DP_SIZE}" ]]; then
    echo "Error (span): expected DP=$((NNODES / NODES_PER_DP)) from topology, got DP=${DP_SIZE}" >&2
    exit 1
  fi
fi

echo "HOST=${HOST} NODE_RANK=${NODE_RANK} NNODES=${NNODES} TOTAL_GPUS=${TOTAL_GPUS}"
echo "DP=${DP_SIZE} TP=${TP} LAUNCH_MODE=${LAUNCH_MODE}"
if [[ "${LAUNCH_MODE}" == "colocated" ]]; then
  echo "DP_LOCAL=${DP_SIZE_LOCAL} DP_START=${DP_START_RANK} DP_ADDR=${MASTER_ADDR} DP_RPC_PORT=${DP_RPC_PORT}"
else
  echo "SPAN: nodes_per_dp=$((TP / GPUS_PER_NODE)) master=${MASTER_ADDR}:${MASTER_PORT}"
fi
echo "MODEL=${MODEL_DIR} QUANT=${QUANTIZATION}"
if [[ -n "${DSPARK_MODEL}" ]]; then
  echo "DSPARK=on draft=${DSPARK_MODEL} tokens=${DSPARK_NUM_TOKENS} synth_acc_len=${DSPARK_SYNTH_ACC_LEN} reject=${DSPARK_REJECT_METHOD}"
else
  echo "DSPARK=off (set --dspark-model / KIMI3_DSPARK_MODEL to enable)"
fi
echo "FULL SERVE: real weights, all layers, load-format=safetensors all2all=deepep_low_latency"
#echo "KV_CACHE_BYTES=${KIMI3_KV_CACHE_BYTES:-17179869184}"

# ---------- auto-background: bare `bash <script>` starts service and returns ----------
# 2026-10-14: static anchor (same as NODES_FILE) — BASH_SOURCE.dirname breaks
# under `bash <(cat script)` process substitution (resolves to /dev/fd).
PROJECT_ROOT="${KIMI3_PROJECT_ROOT:-/pod/workspace}"
if [[ "${DRY_RUN}" != "1" && -z "${KIMI3_BG_REENTRY:-}" && -z "${KIMI3_FOREGROUND:-}" ]]; then
  if [[ "${KIMI3_FORCE:-0}" != "1" ]] && pgrep -f "vllm serve ${MODEL_DIR}" >/dev/null 2>&1; then
    echo "[launcher] vllm serve already running on ${HOST}; refusing to double-start (KIMI3_FORCE=1 to override)" >&2
    exit 1
  fi
  LAUNCH_LOG="${PROJECT_ROOT}/log_dir/$(date +%Y%m%d)/kimi3_dpep_dp${DP_SIZE}_tp${TP}_${HOST}_$(date +%Y%m%d_%H%M%S).log"
  mkdir -p "$(dirname "${LAUNCH_LOG}")"
  # Self re-exec must re-read the FULL script — `bash "${BASH_SOURCE[0]}"` breaks
  # under `bash <(cat script)` (BASH_SOURCE=/dev/fd/63 whose pipe cursor only
  # holds the unread tail → child sees a truncated script, empty MODEL_DIR).
  KIMI3_SELF="${KIMI3_SELF:-/pod/workspace/start_dpep_iLB_pod2_kimi31_so_api1_memcheck.sh}"
  KIMI3_BG_REENTRY=1 KIMI3_LAUNCH_LOG="${LAUNCH_LOG}" nohup bash <(cat "${KIMI3_SELF}") "${ORIG_ARGS[@]}" >"${LAUNCH_LOG}" 2>&1 &
  disown
  echo "[launcher] LAUNCHED PID=$! on ${HOST} (node_rank=${NODE_RANK})"
  echo "[launcher] LOG=${LAUNCH_LOG}"
  exit 0
fi

# ---------- paths ----------
LOG_DIR="${PROJECT_ROOT}/log_dir/$(date +%Y%m%d)"
mkdir -p "${LOG_DIR}"

[[ -d "${MODEL_DIR}" ]] || { echo "Model directory does not exist: ${MODEL_DIR}" >&2; exit 1; }
if [[ -n "${DSPARK_MODEL}" ]]; then
  # Per-node fail-fast: every node loads its own copy of the draft model.
  [[ -d "${DSPARK_MODEL}" ]] || { echo "DSpark draft model directory does not exist on ${HOST}: ${DSPARK_MODEL}" >&2; exit 1; }
fi

# ---------- python / kernels ----------
unset PYTHONPATH
# stderr may contain RuntimeWarning / rocm import noise; do not capture it into the path.
VLLM_PACKAGE_DIR="/usr/local/lib/python3.10/dist-packages/vllm"
if [[ ! -d "${VLLM_PACKAGE_DIR}" ]]; then
  for _attempt in 1 2 3 4 5 6 7 8 9 10; do
    _probe_out="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent)' 2>&1 || true)"
    if [[ "${_probe_out}" == /* ]] && [[ -d "${_probe_out}" ]]; then
      VLLM_PACKAGE_DIR="${_probe_out}"
      break
    fi
    echo "[launcher] vllm import probe failed (attempt ${_attempt}/10); error was: ${_probe_out:-<empty>}" >&2
    sleep 10
  done
fi
[[ -n "${VLLM_PACKAGE_DIR}" && -d "${VLLM_PACKAGE_DIR}" ]] || {
  echo "Failed to resolve vllm package dir (is vllm importable?)" >&2
  python3 -c 'import vllm' >&2 || true
  exit 1
}
echo "VLLM_PACKAGE_DIR=${VLLM_PACKAGE_DIR}"
# 2026-10-14: kimik3_triton_kernel_dir / PYTHONPATH injection removed for the
# new image (kernels ship as boltops + lightop wheels in site-packages).

python3 - <<'PY'
import fastsafetensors
import vllm
import lightop
from vllm.model_executor.layers.fused_moe.router import grouped_topk_router

print("vLLM wheel:", vllm.__file__)
print("fastsafetensors:", fastsafetensors.__file__)
print("LightOP:", lightop.__file__)
try:
    gate = grouped_topk_router._get_lightop_moe_fused_gate()
except AttributeError:
    cands = [n for n in dir(grouped_topk_router) if "lightop" in n.lower() or "fused_gate" in n.lower()]
    gate = None
    print("K3 MoE router: old API gone; candidates:", cands)
except Exception as e:
    gate = None
    print("K3 MoE router gate probe error (non-fatal):", repr(e)[:200])
if gate is not None:
    print("K3 MoE router:", "LightOP moe_fused_gate OK")
else:
    print("K3 MoE router: gate check SKIPPED (non-fatal); serve startup will verify the real path")
PY

# ---------- network / NCCL (supernode: fixed em1 + shca) ----------
if [[ "${DRY_RUN}" != "1" ]]; then
  : # Preserve compilation cache for this validation restart
  : # Preserve Triton cache for this validation restart
fi
export NCCL_GRAPH_MIXING_SUPPORT=1
export NCCL_PROTO=LL
# 2026-10-14: c0-c9 实测 172.20.x 在 em2（em1 UP 但无 IPv4）；env 可覆盖。
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export NCCL_IB_DISABLE=1
# 2026-11-10: 通信组初始化排查 —— NCCL/RCCL debug 日志（env 可覆盖；关闭: NCCL_DEBUG=WARN RCCL_DEBUG=WARN）
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export RCCL_DEBUG="${RCCL_DEBUG:-INFO}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET,ENV}"
export RCCL_DEBUG_SUBSYS="${RCCL_DEBUG_SUBSYS:-INIT,NET,ENV}"
# 每个 rank 独立文件（%h=hostname, %p=pid）；想回 stderr 就设 NCCL_DEBUG_FILE=
export NCCL_DEBUG_FILE="${NCCL_DEBUG_FILE:-/pod/workspace/log_dir/nccl_debug_%h_%p.log}"
export RCCL_DEBUG_FILE="${RCCL_DEBUG_FILE:-$NCCL_DEBUG_FILE}"
#export NCCL_IB_HCA="${NCCL_IB_HCA:-shca_0:1,shca_1:1,shca_2:1,shca_3:1,shca_4:1}"
# DeepEP / rocSHMEM device allow-list (override if your node names differ)
#export ROCSHMEM_ALLOWED_IBV_DEVICES="${ROCSHMEM_ALLOWED_IBV_DEVICES:-shca_0,shca_1,shca_2,shca_3,shca_4}"
export ROCSHMEM_IB_GID_INDEX="${ROCSHMEM_IB_GID_INDEX:-0}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-${ROCSHMEM_IB_GID_INDEX}}"
# Avoid tiny XDP pool for DeepEP/rocSHMEM symmetric heap (same as full LL serve).
export ROCSHMEM_GDR_DISABLE_XDP="${ROCSHMEM_GDR_DISABLE_XDP:-1}"
#unset NCCL_IB_DISABLE
# nmz-proven: multi-node cold start (32 DP ranks + weight load) needs a long window
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-7200}"
# nmz-proven stance: standard [out,in] weight layout — REQUIRED for the KDA
# BF16 gemm warmup patch to be self-consistent (its absence broke model init
# with "mat1/mat2 6288x12448 vs 7168x12448" on 2026-10-14, all 8 nodes).
export VLLM_USE_NN="${VLLM_USE_NN:-0}"
export VLLM_HCU_K3_SP_MOE="${VLLM_HCU_K3_SP_MOE:-1}"
IFNAME="${NCCL_SOCKET_IFNAME%%:*}"
# VLLM_HOST_IP: 先按指定网卡取；取不到则自动扫描 172.30.* 网段（hostname -I + ifconfig 兜底）
export VLLM_HOST_IP="${VLLM_HOST_IP:-$(
  ifconfig "${IFNAME}" 2>/dev/null \
    | awk '/inet / { ip=$2; sub(/^addr:/,"",ip); print ip; exit }'
)}"
if [[ -z "${VLLM_HOST_IP}" ]]; then
  VLLM_HOST_IP="$(hostname -I 2>/dev/null | tr ' ' '\n' | grep '^173\.30\.' | head -1)"
  [[ -n "${VLLM_HOST_IP}" ]] || VLLM_HOST_IP="$(
    ifconfig -a 2>/dev/null | awk '/inet / { ip=$2; sub(/^addr:/,"",ip); print ip }' \
      | grep '^173\.30\.' | head -1
  )"
  if [[ -n "${VLLM_HOST_IP}" ]]; then
    echo "[launcher] auto-detected VLLM_HOST_IP=${VLLM_HOST_IP} (IFNAME=${IFNAME} had no IPv4)" >&2
    export VLLM_HOST_IP
  fi
fi
[[ -n "${VLLM_HOST_IP}" ]] || {
  echo "Failed to detect 172.30.* host IP; set VLLM_HOST_IP=<ip> env explicitly" >&2
  exit 1
}

echo "VLLM_HOST_IP=${VLLM_HOST_IP} IFNAME=${IFNAME}"
#echo "NCCL_IB_HCA=${NCCL_IB_HCA}"
#echo "ROCSHMEM_ALLOWED_IBV_DEVICES=${ROCSHMEM_ALLOWED_IBV_DEVICES}"
#echo "ROCSHMEM_IB_GID_INDEX=${ROCSHMEM_IB_GID_INDEX}"
echo "ROCSHMEM_GDR_DISABLE_XDP=${ROCSHMEM_GDR_DISABLE_XDP}"

# ---------- GPU / backend ----------
export VLLM_TORCH_PROFILER_DIR="/pod/workspace/vllm_prof"
export HIP_VISIBLE_DEVICES="${KIMI3_HIP_VISIBLE_DEVICES:-0,1,2,3}"
# keep fail time longer
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600

# Full serve: never skip weights (clear any leftover from smoke runs).
unset VLLM_SKIP_WEIGHT
# Full K3 weight load (96 shards) often exceeds the default 600s engine-ready wait.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export GPU_MAX_HW_QUEUES=4
export DEEPEP_ENABLE_LL_LAYERED_OPT="${DEEPEP_ENABLE_LL_LAYERED_OPT:-0}"
export VLLM_SHM_READ_TIMEOUT_MS=600000
# supernode DeepEP / NCCL knobs (LL)
export HIP_BUFFER_EXTRA_SIZE="${HIP_BUFFER_EXTRA_SIZE:-0}"
export VLLM_DEEPEP_BUFFER_SIZE_MB="${VLLM_DEEPEP_BUFFER_SIZE_MB:-0}"
export ROCSHMEM_IPC_MNVL="${ROCSHMEM_IPC_MNVL:-1}"
# DeepEP LL num_rdma_bytes can be 122138146944 on DP8×TP4×EP32; rocshmem heap must be larger.
#export ROCSHMEM_HEAP_SIZE="${ROCSHMEM_HEAP_SIZE:-12884901888}"  # 12 GiB
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
echo "VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S}"
echo "HIP_BUFFER_EXTRA_SIZE=${HIP_BUFFER_EXTRA_SIZE}"
echo "VLLM_DEEPEP_BUFFER_SIZE_MB=${VLLM_DEEPEP_BUFFER_SIZE_MB}"
echo "ROCSHMEM_IPC_MNVL=${ROCSHMEM_IPC_MNVL}"
#echo "ROCSHMEM_HEAP_SIZE=${ROCSHMEM_HEAP_SIZE}"

#export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_CUSTOM_AR=1
#export AITER_AR_DEBUG_STAGES=1
export VLLM_HCU_K3_DSPARK_DRAFT_KV_DTYPE=fp8_e4m3
export VLLM_HCU_K3_SP_MOE_SHARED_REPLICATE=0
export VLLM_ROLE_SEP=0
#indexer
export VLLM_HCU_INDEXER_SCORER=deepgemm
export VLLM_HCU_INDEXER_KCACHE_LAYOUT=normal
# ---------- serve ----------
# 2026-10-14 v12: external-LB DP stance (nmz-proven start_dp2_tp8_028.sh):
#   every rank: --data-parallel-rank <N> ; NEVER pass
#   --headless (v0.28.1 spawns remote engines headless itself) and never
#   --data-parallel-start-rank (auto-infers hybrid-LB, which needs local>1 and
#   breaks rank0 with "Remote engine 1 must not use --headless in external or
#   hybrid dp lb mode").
# iLB variant: internal LB serves only on global rank0; other ranks headless
# A single API process owns request routing across all global DP ranks.
# Headless pods must not receive a positive --api-server-count.
if [[ "${NODE_RANK}" -eq 0 ]]; then
  # One API process still routes globally; tokenize independent requests
  # concurrently instead of queueing all 128K prompts on one renderer worker.
  RENDERER_NUM_WORKERS="${KIMI3_RENDERER_NUM_WORKERS:-4}"
  [[ "${RENDERER_NUM_WORKERS}" =~ ^[1-9][0-9]*$ ]] || {
    echo "KIMI3_RENDERER_NUM_WORKERS must be a positive integer" >&2
    exit 1
  }
  HEADLESS_ARGS=(--api-server-count 1 --renderer-num-workers "${RENDERER_NUM_WORKERS}")
else
  HEADLESS_ARGS=(--headless)
fi
unset PYTHONPATH

if [[ -z "${KIMI3_LAUNCH_LOG:-}" ]]; then
  # legacy foreground mode: tee into per-node timestamped log
  LOG_FILE="${LOG_DIR}/ll_serve_dp${DP_SIZE}_tp${TP}_ep_ll_node${NODE_RANK}_$(date +%Y%m%d_%H%M%S).log"
  exec > >(tee "${LOG_FILE}") 2>&1
  echo "LOG_FILE=${LOG_FILE}"
else
  echo "LOG_FILE=${KIMI3_LAUNCH_LOG}"
fi

DISTRIBUTED_ARGS=()
if [[ "${LAUNCH_MODE}" == "colocated" ]]; then
  echo "Launching LL full serve (colocated): -dp ${DP_SIZE} -tp ${TP} DP_LOCAL=${DP_SIZE_LOCAL} DP_START=${DP_START_RANK}"
  DISTRIBUTED_ARGS=(
    --data-parallel-size-local "${DP_SIZE_LOCAL}"
    --data-parallel-address "${MASTER_ADDR}"
    --data-parallel-rpc-port "${DP_RPC_PORT}"
  )
  if [[ "${NODE_RANK}" -ne 0 ]]; then
    DISTRIBUTED_ARGS+=(--data-parallel-start-rank "${DP_START_RANK}")
  fi
else
  # TP spans nodes: nnodes wires TP/PP workers; DP size-local is auto-inferred
  # (do NOT set data-parallel-size-local / start-rank here — that path assumes
  # each DP rank's full TP world fits on the nodes that host that engine).
  echo "Launching LL full serve (span): -dp ${DP_SIZE} -tp ${TP} --nnodes ${NNODES} --node-rank ${NODE_RANK}"
  DISTRIBUTED_ARGS=(
    --data-parallel-backend mp
    --data-parallel-address "${MASTER_ADDR}"
    --data-parallel-rpc-port "${DP_RPC_PORT}"
    --nnodes "${NNODES}"
    --node-rank "${NODE_RANK}"
    --master-addr "${MASTER_ADDR}"
    --master-port "${MASTER_PORT}"
  )
fi

export VLLM_SERVER_DEV_MODE=1
SERVE_CMD=(
  vllm serve "${MODEL_DIR}"
  --trust-remote-code
  --moe-backend auto
  --worker-extension-cls vllm_hcu.v1.kimi_capacity_audit_worker.KimiCapacityAuditWorker
  --max-model-len auto
  -cc.pass_config.fuse_allreduce_rms=False
  -dp "${DP_SIZE}"
  -tp "${TP}"
  --enable-expert-parallel
  --all2all-backend deepep_low_latency
  "${DISTRIBUTED_ARGS[@]}"
  --quantization "${QUANTIZATION}"
  --load-format safetensors
  --gpu-memory-utilization "${KIMI3_GPU_MEM_UTIL:-0.95}"
  --kv-cache-dtype "${KIMI3_KV_CACHE_DTYPE:-fp8_e4m3}"
  --mm-encoder-tp-mode data
  --limit-mm-per-prompt '{"image": 0}'
  --max-num-seqs "${KIMI3_MAX_NUM_SEQS:-16}"
  --max-num-batched-tokens "${KIMI3_MAX_NUM_BATCHED_TOKENS:-256}"
  --enable-auto-tool-choice
  --tool-call-parser kimi_k3
  --reasoning-parser kimi_k3
  "${SPECG_ARGS[@]}"
  "${HEADLESS_ARGS[@]}"
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/pod/workspace/vllm_prof/"}'
)

# 2026-10-14: DecodeBenchConnector 是老镜像一路沿用的解码跑分连接器（合成 KV 填充，
# 无真实 P/D 对端）；新 vllm wheel 仍内置实现，但 vllm_hcu 校验闸门默认只放行
# MooncakeConnector。默认下发 bench 配置并置放行 env；生产真 PD 服务用
# KIMI3_KV_TRANSFER=none 关闭（连接器不注入，放行 env 也不生效）。
export VLLM_HCU_DSPARK_ALLOW_DECODE_BENCH="${VLLM_HCU_DSPARK_ALLOW_DECODE_BENCH:-1}"
if [[ -z "${KIMI3_KV_TRANSFER+x}" ]]; then
  KIMI3_KV_TRANSFER='{"kv_connector": "DecodeBenchConnector","kv_role": "kv_both","kv_connector_extra_config": {"fill_mean": 0.015,"fill_std": 0.0}}'
fi
if [[ -n "${KIMI3_KV_TRANSFER}" && "${KIMI3_KV_TRANSFER}" != "none" ]]; then
  SERVE_CMD+=(--kv-transfer-config "${KIMI3_KV_TRANSFER}")
fi

command -v vllm >/dev/null 2>&1 || { echo "vllm CLI not found in PATH" >&2; exit 1; }

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "=== DRY RUN: nothing will be started. Planned log: ${KIMI3_LAUNCH_LOG:-<stdout, legacy tee mode>} ==="
  printf 'DRYRUN %q ' env PYTHONUNBUFFERED=1 "${SERVE_CMD[@]}"
  echo
  echo "=== DRY RUN END ==="
  exit 0
fi

PYTHONUNBUFFERED=1 "${SERVE_CMD[@]}" 2>&1
