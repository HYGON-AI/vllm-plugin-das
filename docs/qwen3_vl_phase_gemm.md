# Qwen3-VL-8B BF16 phase GEMM on gfx946

This opt-in path targets one 96-CU gfx946 with DTK 27.04 (1222 build),
vLLM 0.28.1 and PyTorch 2.13.0. Each projection reads the live weight.
Budget for model weights, the 64 GiB KV cache, temporary NT layouts and graph
allocations. GateUp runs at full width on the original weight.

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

Check `curl -fsS http://127.0.0.1:8010/health`. With AOT enabled and a
fresh cache, check for the live-weight operator in the compiled artifacts
using `grep -ral qwen3_vl_phase_linear_v3 "$VLLM_CACHE_ROOT/torch_compile_cache"`.
For a same-build cache reload check, keep all three cache directories and
restart the worker with the same serve command and `--skip-mm-profiling`.
Set `VLLM_FORCE_AOT_LOAD=1` only for this second launch to expose load
failures. Check the load logs and verify both text and image requests.
A fresh cache directory on each launch cannot exercise deserialization.

To restore the previous setup, restart with the
[original NN service recipe](qwen3_vl_gfx946.md), including
`VLLM_USE_NN=1`, and omit the phase option.

## Dispatch and compatibility

- Text QKV, O, GateUp and Down use full-width `F.linear` on the current
  BF16 weight for all prefill and decode sizes. The previous switch at 257
  rows rebuilt 368 MiB of transposed text weights per layer, or 12.94 GiB
  across 36 layers. These figures count transpose outputs, not peak memory.
- The three selected vision projections keep the packed NT layout.
  For biased vision QKV and MLP projections, `torch.addmm` includes the bias
  before the BF16 output cast. Bias-free NT projections still use `torch.mm`.
- The worker checks the device, model and DTK file fingerprints before enabling
  the bundled table. It creates a private directory, reuses verified entries
  and releases the directory on shutdown or failed startup, including failures
  during memory profiling and KV cache allocation. A subsequent
  engine in the same process can then initialize its own table. The plugin
  clears only its own `ROCBLAS_TENSILE_LIBPATH` value. The installed DTK files
  are read-only inputs. No tuning runs at startup.
- Vision builds its NT operand from the live weight inside each call.
  Captured graphs read the current weights for both text and vision.
  In-place updates, including `weight.data.copy_()`, need no refresh call.
  Complete updates before inference resumes. Preserve storage addresses for
  graph replay. Replacing storage or parameters requires graph recapture.
- Start with fresh compilation caches when upgrading to v3. Earlier graphs
  can contain a separate BF16 bias addition after the projection.
  The opt-in worker registers the phase op and fake implementation
  before cached graph restore, even if no projection has run yet.
- Each eligible prefill step builds a CPU map of active 128-token pages once
  per attention metadata instance. Layers gather their own K/V tensors.
  Updating the block table invalidates the map. Decode skips this map.
  Mixed batches must read the current page IDs and lengths on the host,
  so this path caps graph support at `UNIFORM_BATCH`. The default
  `FULL_AND_PIECEWISE` stays unchanged. For an explicit `FULL` request,
  vLLM selects `FULL_AND_PIECEWISE` with attention splitting points or
  `FULL_DECODE_ONLY` without them. Both retain full decode graphs.
- The feature defaults to off. Use TP1/PP1, BF16, 128-token pages and at most
  256 sequences. Quantization, LoRA, batch invariance and speculative decoding
  are unsupported. An incompatible opt-in or a conflicting table override
  fails startup. Disabling HCU custom ops disables the feature.
