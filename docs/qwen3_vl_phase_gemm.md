# Qwen3-VL-8B BF16 phase GEMM on gfx946

This opt-in path targets one 96-CU gfx946 with DTK 27.04 (1222 build),
vLLM 0.28.1 and PyTorch 2.13.0. It keeps both weight layouts in device memory.
Allow space for the measured 30.77 GiB model load, 64 GiB KV cache and runtime
allocations. The all-native text variant used 17.83 GiB for the model.

## Start the service

From the plugin checkout inside the configured image, point `MODEL` at the local
checkpoint. Use the standard vLLM entry point. The earlier
[`vllm-hcu-qwen3-vl` launcher](qwen3_vl_gfx946.md) sets up a different NN profile.

```bash
MAX_JOBS=8 CMAKE_BUILD_PARALLEL_LEVEL=8 python3 -m pip install --no-build-isolation --no-deps -e .
MODEL=/models/Qwen3-VL-8B-Instruct
unset HSA_DISABLE_CACHE VLLM_HCU_GEMM_PROFILE ROCBLAS_TENSILE_LIBPATH
export HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_HCU_USE_CUSTOM_OPS=1 VLLM_USE_AOT_COMPILE=1 VLLM_USE_NN=0
export TRITON_DISABLE_EBARRIER=1 TORCH_BLAS_PREFER_HIPBLASLT=0 DISABLE_ADDMM_CUDA_LT=1
export VLLM_HCU_USE_FLASH_ATTN=1 VLLM_HCU_USE_FLASH_ATTN_VARLEN=0 VLLM_HCU_USE_FLASH_ATTN_UNIFIED=0
CACHE_DIR="$(mktemp -d)"
export VLLM_CACHE_ROOT="$CACHE_DIR/vllm" TRITON_CACHE_DIR="$CACHE_DIR/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE_DIR/inductor"

vllm serve "$MODEL" --trust-remote-code \
  --additional-config '{"hcu":{"qwen3_vl_phase_gemm":true,"qwen3_vl_mlp":false,"vision_rope":true,"vision_bias":true}}' \
  --tensor-parallel-size 1 --dtype bfloat16 --kv-cache-dtype auto \
  --gpu-memory-utilization 0.80 --kv-cache-memory-bytes 68719476736 \
  --safetensors-load-strategy prefetch --gemm-backend AUTO \
  --attention-backend FLASH_ATTN --mm-encoder-attn-backend FLASH_ATTN \
  --block-size 128 --limit-mm-per-prompt '{"image":1,"video":0}' \
  --no-enable-prefix-caching --mm-processor-kwargs '{"max_pixels":200704}' \
  --max-num-batched-tokens 16384 --disable-chunked-mm-input \
  --max-num-seqs 256 --skip-mm-profiling --host 127.0.0.1 --port 8010
```

Check the worker log for `Qwen3-VL phase GEMM enabled` and check
`curl -fsS http://127.0.0.1:8010/health`. To restore the previous setup,
restart with the [original NN service recipe](qwen3_vl_gfx946.md), including
`VLLM_USE_NN=1`, and omit the phase option.

## Dispatch and compatibility

- For text QKV, O, GateUp and Down, M counts flattened input rows. M ≤ 256 uses
  full-width `F.linear` on the original BF16 weight. This includes short prefill.
  Larger M and the three selected vision projections use packed NT. GateUp
  remains a single projection. A custom op keeps the branch inside the runtime.
- The worker checks the device, model and DTK file fingerprints before enabling
  the bundled table. It creates a private directory, reuses verified entries
  and releases the directory on shutdown or failed startup. A subsequent
  engine in the same process can then initialize its own table. The plugin
  clears only its own `ROCBLAS_TENSILE_LIBPATH` value. The installed DTK files
  are read-only inputs. No tuning runs at startup.
- Worker weight reloads, completed target weight transfers and PyTorch
  `load_state_dict()` refresh the packed text and vision buffers in place.
  An incompatible projection layout raises an error during the update.
  Keep parameter addresses stable for graph replay. Replacing parameters
  (including `assign=True`) requires recapture before serving.
- Pause inference throughout updates. Raw writes such as `weight.copy_()` or
  `weight.data` bypass the load hooks. After any such write, call
  `refresh_projections(model)` from `vllm_hcu.model_executor.layers.qwen3_vl_phase`
  on the worker before serving another request. Otherwise text M ≤ 256 can
  see the new weights while larger M and vision still use the old ones.
  Leave phase dispatch disabled if the updater cannot enforce this sequence.
- Each eligible prefill step builds a CPU map of active 128-token pages once
  per attention metadata instance. Layers gather their own K/V tensors.
  Updating the block table invalidates the map. Decode skips this map.
- The feature defaults to off. Use TP1/PP1, BF16, 128-token pages and at most
  256 sequences. Quantization, LoRA, batch invariance and speculative decoding
  are unsupported. An incompatible opt-in or a conflicting table override
  fails startup. Disabling HCU custom ops disables the feature.
