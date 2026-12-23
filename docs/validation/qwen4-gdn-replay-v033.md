# Qwen4 GDN one-step replay on v0.33.0

This ports the ReplaySSM option from [#738](https://github.com/HYGON-AI/vllm-plugin-das/pull/738) onto the release branch's GDN provider. It is disabled by default. The target is gfx936 on DTK 2610, with Core 0.33.0 (tested with g3e7a4f).

## Build and run

Build from the repository root in the same DTK environment used for serving. The default build remains a pure Python wheel. Only an opt-in build packages the gfx936 HIP binary. Neither build compiles kernels at import.

```bash
HCU_BUILD_QWEN4_GFX936=1 python -m pip install --no-deps --no-build-isolation --no-cache-dir --force-reinstall ./adapter_extension
```

Use the built-in MTP weights. Select one free card and adjust the model directory as needed.

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HIP_VISIBLE_DEVICES=4 CUDA_VISIBLE_DEVICES=4
export VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_HCU_MAMBA_PREFILL_CHECKPOINT=1
export VLLM_HCU_PLE_PREFETCH_STREAM=1

vllm serve /model/Qwen4-35B-A3B-w8a8-compressed-tensors-ple-mtp \
  --language-model-only --use-replayssm --mamba-ssm-cache-dtype float32 \
  --moe-backend aiter \
  --host 127.0.0.1 \
  --port 18987 \
  --served-model-name qwen4 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --trust-remote-code \
  --engram-config.cpu_offload=true \
  --kv-cache-dtype fp8_e5m2 \
  --max-model-len 8192 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 8192 \
  --enable-prefix-caching \
  --prefix-match-unit 64 \
  --enable-mamba-shared-prefix-checkpoint \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[4,8,16,32],"max_cudagraph_capture_size":32}' \
  --gpu-memory-utilization 0.95 \
  --prefix-cache-retention-interval 2176

```

Omit `--use-replayssm` for the control. For cold-cache testing only, start both local servers with `VLLM_SERVER_DEV_MODE=1` and POST to `/reset_prefix_cache` after warmup. Keep development endpoints on loopback.

## Admission and lifecycle

- Core validates the draft method first. This change does not install a draft model or bypass Core's method checks. DFlash needs a separate compatible provider such as [#718](https://github.com/HYGON-AI/vllm-plugin-das/pull/718).
- Require V2, three drafts, TP/PP/DP of one, 8–64 sequences, aligned local prefix caching, default replay buffer length, BF16 activations and convolution cache, FP32 SSM, and the HCU AITER decode selection. Disable replay when requesting Triton, disabling custom ops, using DBO, or transferring/offloading KV. An incompatible explicit opt-in raises an error.
- Only the Qwen4 state owner binds replay. Core keeps its four paged slots. The plugin consumes the flag after model validation to avoid using Core's Mamba2 state layout. The speculative compile key includes the library digest.
- Pure speculative decode batches with at least eight rows can record four-token updates. Short rows store directly. Commit the accepted state and any crossed prefix checkpoint on the same stream before Core migrates pages. Core selects the convolution and gated RMSNorm providers for both replay and ordinary batches. The HIP verifier consumes Core's BF16 convolution result. Prefill, mixed batches and small decode batches pass the original QKV view to Core without a replay-specific copy.
- The fixed history buffer uses `layers × max_num_seqs × 4 × 32 × 260 × 4` bytes. At 30 layers this is 30.47 MiB for 8 sequences or 243.75 MiB for 64, plus row pointers and a shared Q/K workspace.

## Regression tests

```bash
python -m pytest -q tests/vllm033/test_qwen4_gdn_replay.py tests/vllm033/test_gdn_decode.py tests/vllm033/test_qwen_gdn_model_routing.py tests/vllm033/test_package_boundary.py
VLLM033_HCU_TEST=1 python -m pytest -q tests/vllm033/test_qwen4_gdn_replay_hcu.py
```

The device test compares a cancellation-sensitive normalized K vector with the installed Core convolution, then compares replay with direct stores in the same SSM kernel. This isolates the replay algorithm. It does not establish equivalence with the stock AITER path, HumanEval accuracy, or a throughput gain.
