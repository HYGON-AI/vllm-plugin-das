# Shaobo Qwen3.5 channel-FP8 decoding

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
- The recurrent path uses direct strided QKV and BA reads only for pure four-token verification. It checks metadata before any state mutation. Mixed requests and prefill retain standard GDN dispatch.
- The logits processor selects the BF16 head by row count. Greedy MTP uses a two-stage argmax for 16 or 32 rows. Local reduction and probabilistic sampling stay on their existing paths.

## Verification

```bash
python3 -m pytest -q tests/model_executor/test_shaobo_qwen35.py
```

Check worker logs for `Shaobo Qwen3.5 plugin bindings` and `shaobo-dispatch`. These records include graph capture. Verify replay in a separate profiler run. A full steady decode step should contain 4 small heads, 48 strided recurrent updates and 268 FP8 projections across stock, tuned and split kernels. Count each split reduction separately. For 16 and 32 requests expect three partial argmax kernels and three combines per full step.

Warm up mixed and decode sizes before timing. Compare fixed-length requests at 1, 2, 4, 8, 16 and 32 concurrent sequences. Keep throughput, TTFT, TPOT, draft acceptance and output checks separate from profiler timings.
