#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run each role in its own process in the same IPC and PID namespaces.
set -euo pipefail

mode=${1:?expected prefill or decode}
role=${2:?expected target, draft or serve}
: "${RUN:?Set RUN to a persistent directory for this deployment}"
: "${MODEL:?Set MODEL to the model directory carrying the correct IPC identity}"
: "${SOCKET_DIR:?Use a fresh short path inside the container}"
[[ "$MODEL" = /* && "$RUN" = /* && "$SOCKET_DIR" = /* ]]
test -s "$MODEL/config.json"
mkdir -p "$RUN" "$SOCKET_DIR"
export PYTHONPATH="$(cd "$(dirname "$0")" && pwd)${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUN"

export HCU_ADAPTER_HOST=vllm VLLM_PLUGINS=hcu_adapter VLLM_USE_V2_MODEL_RUNNER=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GPU_MAX_HW_QUEUES=4
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export CUDA_VISIBLE_DEVICES="$HIP_VISIBLE_DEVICES"
startup='from vllm.entrypoints.common.startup import cli_env_setup; cli_env_setup(); from vllm.plugins import load_general_plugins; load_general_plugins()'
cli='from vllm.entrypoints.cli.main import main; main()'
args=(
    --trust-remote-code --language-model-only --quantization slimquant_w4a8
    --tensor-parallel-size 1 --pipeline-parallel-size 1 --decode-context-parallel-size 1
    --enable-expert-parallel --expert-placement-strategy linear
    --all2all-backend allgather_reducescatter --distributed-executor-backend mp
    --kv-cache-dtype fp8 --enforce-eager --disable-custom-all-reduce --no-enable-flashinfer-autotune
)

if [[ "$mode" = prefill ]]; then
    export HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS=minimax31_slimquant,minimax31_pcp_ep
    if [[ "${VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL:-0}" == 1 ]]; then
        export HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS+=,das_hcu_hy4_frontend
    fi
    export VLLM_WORKER_MULTIPROC_METHOD=spawn MSA_STAGE1_FP8_KERNEL=v9
    test -s "${DATASET_MANIFEST:?Set DATASET_MANIFEST to the placement-bound manifest}"
    ready=$RUN/ready.json
    mkdir -p loading consumers
    config=$(python - "$DATASET_MANIFEST" "$ready" <<'PY'
from pathlib import Path
import json, sys
print(json.dumps({"minimax31": dict(
    msa_backend="flash_mla_paged", prefill_expert_alignment=128,
    dataset_manifest=sys.argv[1], ready_manifest=sys.argv[2],
    loading_receipts=str(Path("loading").resolve()),
    consumer_receipts=str(Path("consumers").resolve()),
)}))
PY
)
    args+=(
        --data-parallel-size 1 --prefill-context-parallel-size 8
        --max-model-len 147457 --max-num-seqs 80
        --max-num-batched-tokens 65536 --max-num-scheduled-tokens 65536
        --attention-config '{"indexer_kv_dtype":"fp8_e4m3"}' --additional-config "$config"
    )
    case "$role" in
        target)
            test ! -e "$ready"
            exec python -c "$startup; from hcu_vllm_das.parallel.minimax31_preload_cli import main; raise SystemExit(main())" \
                --model "$MODEL" "${args[@]}" --load-format safetensors \
                --weight-cache-socket-dir "$SOCKET_DIR" --pcp-ep-ready-manifest "$ready"
            ;;
        serve)
            test -s "$ready"
            # Resetting the prefix cache is only for the isolated benchmark.
            export VLLM_SERVER_DEV_MODE=1
            export MINIMAX_PREFILL_SCHEDULE_AUDIT="$RUN/audit.jsonl"
            loader=$(python -c 'import json,sys;print(json.dumps(dict(socket_dir=sys.argv[1], mode="zero_copy", fallback=False)))' "$SOCKET_DIR")
            exec python -c "$startup; $cli" serve "$MODEL" "${args[@]}" \
                --load-format minimax31_pcp_ep_ipc --model-loader-extra-config "$loader" \
                --enable-prefix-caching --enable-prompt-tokens-details --gpu-memory-utilization 0.86 \
                --scheduler-cls prefill_schedule_audit.PrefillAuditAsyncScheduler \
                --host 127.0.0.1 --port "${PORT:-18196}" --reasoning-parser minimax_m3
            ;;
        *) exit 2 ;;
    esac
fi
[[ "$mode" = decode ]]
export HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS=minimax31_slimquant,minimax31_decode
export HIP_GRAPH_ACCUMULATE_DISPATCH=0 HSA_USERPTR_FOR_PAGED_MEM=0
export ROCSHMEM_GDR_DISABLE_HDP=1 M31_DECODE_SOCKET_DIR="$SOCKET_DIR"
: "${ROCSHMEM_ALLOWED_IBV_DEVICES:?Set the node-local HCA list in rank order}"
export ROCSHMEM_ALLOWED_IBV_DEVICES
target=$RUN/target_ready_v1.json
ready=$RUN/dual_ready_v2.json
args+=(
    --data-parallel-size 8 --data-parallel-size-local 8 --prefill-context-parallel-size 1
    --max-model-len 2048 --max-num-seqs 2 --max-num-batched-tokens 256
    --attention-config '{"indexer_kv_dtype":"bf16"}'
)
if [[ "$role" = target ]]; then
    test ! -e "$target"
    exec python -m hcu_vllm_das.parallel.minimax31_decode_preload \
        --model "$MODEL" "${args[@]}" --load-format safetensors \
        --weight-cache-socket-dir "$SOCKET_DIR" --decode-ready-manifest "$target"
fi
test -s "$target"
test -s "${DRAFT:?Set DRAFT to the IPC-bound draft model directory}/config.json"
spec=$(python - "$DRAFT" "$SOCKET_DIR" "$ready" <<'PY'
import json, sys
print(json.dumps(dict(
    method="dspark", model=sys.argv[1], num_speculative_tokens=7,
    draft_tensor_parallel_size=1, quantization="minimax31_dspark_int8",
    attention_backend="TRITON_ATTN", kv_cache_dtype="auto",
    draft_load_config=dict(load_format="minimax31_decode_ipc", model_loader_extra_config=dict(
        is_draft=True, mode="zero_copy", fallback=False,
        socket_dir=sys.argv[2], decode_ready_manifest=sys.argv[3])),
)))
PY
)
case "$role" in
    draft)
        test ! -e "$ready"
        # The paired offline replay reads the same draft configuration.
        (set -C; printf '%s' "$spec" >"$RUN/dspark.json")
        exec python -m hcu_vllm_das.parallel.minimax31_decode_preload \
            --model "$MODEL" "${args[@]}" --load-format safetensors --speculative-config "$spec" \
            --weight-cache-socket-dir "$SOCKET_DIR" --decode-reuse-target-manifest "$target" \
            --decode-ready-manifest "$ready"
        ;;
    serve)
        test -s "$ready"
        loader=$(python - "$SOCKET_DIR" "$ready" <<'PY'
import json, sys
print(json.dumps(dict(socket_dir=sys.argv[1], mode="zero_copy", fallback=False,
                      decode_ready_manifest=sys.argv[2])))
PY
)
        exec python -c "$startup; $cli" serve "$MODEL" "${args[@]}" \
            --served-model-name minimax31-decode --speculative-config "$spec" \
            --load-format minimax31_decode_ipc --model-loader-extra-config "$loader" \
            --kv-cache-memory-bytes 1073741824 --gpu-memory-utilization 0.90 \
            --api-server-count 1 --host 127.0.0.1 --port "${PORT:-18921}" \
            --chat-template "${CHAT_TEMPLATE:-$MODEL/chat_template.jinja}"
        ;;
    *) exit 2 ;;
esac
