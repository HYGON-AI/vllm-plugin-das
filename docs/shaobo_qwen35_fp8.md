# Shaobo Qwen3.5 channel-FP8 serving

This plugin option targets the dense Qwen3.5 text architecture used by Qwen3.8-27B-Channel-FP8. Enable it in the HCU worker environment before startup.

```bash
export VLLM_HCU_SHAOBO_QWEN35_FP8=1
```

The default is off. The HCU custom-op master switch also applies. Unset the feature flag and restart the worker to restore standard dispatch. Remove any earlier experimental source overlays from the Python path.

## Scope

`HcuGPUWorker.load_model` binds individual modules on the loaded target and draft models before HIP graph capture. This option adds no import hooks and makes no changes to vLLM source, global functions, operator registrations or class methods. The worker keeps the original bound callables for fallback.

The tested configuration uses gfx946, HcuGPUModelRunnerV2, one rank, compressed-tensors channel-wise E4M3 weights, dynamic per-token activation scales, BF16, FP32 recurrent state and three-token MTP. The worker requires the dense 64-layer, 5120-wide text configuration, 24 attention heads and a vocabulary of 248320. Disable LoRA and use compilation mode NONE. HIP graphs are supported. V1 and other configurations keep their existing paths.

- Per-instance channel FP8 kernels select measured tiles, Split-K, or the existing HCU backend. The 1771-row QKVZ case duplicates one activation row and scale outside capture, then discards its output.
- The output gate uses packed QKV and preserves the BF16 rounding steps before per-token quantization.
- The recurrent path uses direct strided QKV and BA reads only for pure four-token verification. It checks metadata before any state mutation. The 64-sequence configuration uses 256 target rows, BV 32 and one warp.
- With 16 to 64 prefill sequences, the plugin gathers FP32 state and zeroes masked rows in a single kernel. It writes the final state to the distinct slots assigned by the metadata builder. Speculative requests in the same step use the existing recurrent operator. The chunk kernels and scheduler stay unchanged. Batches containing ordinary decode requests use the stock GDN core.
- The logits processor selects the BF16 head by row count. Greedy MTP uses a two-stage argmax for 16, 32 or 64 rows. The 256-row target projection, local reduction and probabilistic sampling stay on their existing paths.

## Verification

```bash
python3 -m pytest -q tests/model_executor/test_shaobo_qwen35.py
```

Check worker logs for `Shaobo Qwen3.5 plugin bindings` and `shaobo-dispatch`. These records include graph capture. Verify replay in a separate profiler run. A full steady decode step should contain 4 vocabulary projections, 48 strided recurrent updates and 268 FP8 projections across stock, tuned and split kernels. Count each split reduction separately. For 16, 32 and 64 requests expect three partial argmax kernels and three combines per full step.

For BS64 set `--max-num-seqs 64 --max-cudagraph-capture-size 256` with MTP3. A full step runs three 64-row draft projections and one native 256-row target projection. Check for `q4 64`, `gate-quant 256` and `draft-argmax 64` dispatch records. Look for `_copy_state` in a separate batched prefill window.

Warm up mixed and decode sizes before timing. Compare fixed-length requests at 1, 2, 4, 8, 16, 32 and 64 concurrent sequences. Keep throughput, TTFT, TPOT, draft acceptance and output checks separate from profiler timings.
