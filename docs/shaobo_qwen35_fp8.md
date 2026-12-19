# Shaobo Qwen3.5 channel-FP8 serving

This plugin option targets the dense Qwen3.5 text architecture used by Qwen3.8-27B-Channel-FP8. Enable it in the HCU worker environment before startup.

```bash
export VLLM_HCU_SHAOBO_QWEN35_FP8=1
```

The default is off. The HCU custom-op master switch also applies. Unset the feature flag and restart the worker to restore standard dispatch. Remove any earlier experimental source overlays from the Python path.

## Scope

`HcuGPUWorker.load_model` binds individual modules on the loaded target and draft models before HIP graph capture. This option adds no import hooks and makes no changes to vLLM source, global functions, operator registrations or class methods. The worker keeps the original bound callables for fallback.

The tested configuration uses gfx946, HcuGPUModelRunnerV2, one rank, compressed-tensors channel-wise E4M3 weights, dynamic per-token activation scales, BF16, FP32 recurrent state and three-token MTP. The worker requires the dense 64-layer, 5120-wide text configuration, 24 attention heads and a vocabulary of 248320. Disable LoRA and use compilation mode NONE. HIP graphs are supported. V1 and other configurations keep their existing paths.

### Binding checks and backend priority

- `VLLM_BATCH_INVARIANT=1` disables all Shaobo bindings, including the vocabulary head and draft sampler. Split-K reductions can change floating-point accumulation order across batch sizes.
- Before changing either model, the worker checks every target decoder layer. The MLP gate/up and down projections and the attention input and output projections (QKV/O or GDN QKVZ/out) must use the supported channel-FP8 kernel with E4M3 weights, one FP32 scale per output channel and dynamic per-token activation quantization. A missing or incompatible projection skips all bindings, even when the draft model uses channel FP8.
- Set `VLLM_HCU_USE_CUSTOM_QUANTIZATION_GEMM=0` before startup to keep the original FP8 GEMM, per-token quantization and attention paths on both models. This disables Shaobo Split-K, tuned tiles, QKVZ padding and fused gate quantization. GDN, the BF16 head and draft sampling remain independently eligible.
- If vLLM disables the `quant_fp8` custom op (for example, with `-quant_fp8`), both models keep their original activation quantization and attention methods. This also prevents fused gate quantization. Eligible FP8 GEMMs still follow the HCU GEMM switch.
- With `VLLM_HCU_USE_LIGHTOP_PER_TOKEN_QUANT_FP8=1`, the worker keeps its existing per-token quantization and attention dispatch for every batch size. Neither the Shaobo per-token kernel nor fused gate quantization overrides LightOp. Split-K GEMMs and GDN remain independently eligible.
- Setting `VLLM_HCU_GDN_DECODE_BACKEND` explicitly leaves both GDN methods with the existing backend selector for all batches. This includes explicit `hcu-aiter`, `hcu-boltops` and `triton`. Other eligible optimizations remain active. Leave the variable unset to enable the Shaobo Q4 and prefill state paths.

### Optimizations

- Per-instance channel FP8 kernels select measured tiles, Split-K, or the existing HCU backend. The 1771-row QKVZ case duplicates one activation row and scale outside capture, then discards its output.
- The output gate uses packed QKV and preserves the BF16 rounding steps before per-token quantization.
- The recurrent path uses direct strided QKV and BA reads only for pure four-token verification. It checks metadata before any state mutation. The 64-sequence configuration uses 256 target rows, BV 32 and one warp.
- With 16 to 64 prefill sequences, the plugin gathers FP32 state and zeroes masked rows in a single kernel. It writes the final state to the distinct slots assigned by the metadata builder. Speculative requests in the same step use the existing recurrent operator. The chunk kernels and scheduler stay unchanged. Batches containing ordinary decode requests use the stock GDN core.
- The logits processor selects the BF16 head by row count. Greedy MTP uses a two-stage argmax for 16, 32 or 64 rows. The 256-row target projection, local reduction and probabilistic sampling stay on their existing paths.

## Verification

```bash
python3 -m pytest -q tests/model_executor/test_shaobo_qwen35.py
```

For the full Shaobo path, enable custom quantized GEMM and `quant_fp8`, leave the GDN selector unset and disable LightOp per-token FP8 quantization. Check worker logs for `Shaobo Qwen3.5 plugin bindings` and `shaobo-dispatch`. These records include graph capture. Verify replay in a separate profiler run. A full steady decode step should contain 4 vocabulary projections, 48 strided recurrent updates and 268 FP8 projections across stock, tuned and split kernels. Count each split reduction separately. For 16, 32 and 64 requests expect three partial argmax kernels and three combines per full step.

For BS64 set `--max-num-seqs 64 --max-cudagraph-capture-size 256` with MTP3. A full step runs three 64-row draft projections and one native 256-row target projection. Check for `q4 64`, `gate-quant 256` and `draft-argmax 64` dispatch records. Look for `_copy_state` in a separate batched prefill window.

Warm up mixed and decode sizes before timing. Compare fixed-length requests at 1, 2, 4, 8, 16, 32 and 64 concurrent sequences. Keep throughput, TTFT, TPOT, draft acceptance and output checks separate from profiler timings.

Report mean and P95 TTFT alongside throughput. The single same-boot BS64 comparison of `71f4da1` and `0f829b2` increased throughput by 11.37% and mean TTFT by 5.55%. Recheck both metrics after changing the dispatch configuration. Order-number extraction and request isolation cover specific behaviors only. For broader accuracy, compare the same held-out generation tasks with the option off and on, using fixed prompts and sampling settings across short and long inputs and multiple batch sizes.
