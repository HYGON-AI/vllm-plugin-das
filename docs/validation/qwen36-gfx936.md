# Qwen3.6 on gfx936

Use a matching vLLM 0.28.1 and DTK runtime. Select an idle BW100 and set
options before importing vLLM. Start a fresh worker when changing graph
policy, model hooks or kernel packages. The custom-op master switch is
`VLLM_HCU_USE_CUSTOM_OPS`.

| Path | Selection and fallback |
| --- | --- |
| FP8 KV cache | `VLLM_HCU_QWEN_LEGACY_E5M2_PA=1` enables the [legacy E5M2 adapter](v0281-qwen36-legacy-e5m2-pa.md) for a qualified vendor build, page layout and scale. Oversized pages otherwise retain Core's stride-aware attention. |
| Packaged prefill, MoE, GDN output and vision | `VLLM_HCU_GFX936_FUSIONS=1` requests the packaged gfx936 specializations. Source and binary fingerprints constrain dispatch. Only pure prompts can use the source packer on a binary miss. |
| Vision | See [FC2 and reloads](qwen36-vision-fc2-padding.md) and the [optional LayerNorm build](qwen36-vision-fc2-padding.md#optional-layernorm-build). The strided rotary path runs before the packaged rotary path. A custom forward or hook keeps the affected module in control. |
| CK GDN | Select the HCU AITER prefill backend and set `VLLM_HCU_QWEN_CK_GDN_PREFILL=1`. CPU metadata and grouping have separate `_CPU_METADATA` and `_GROUPED` flags under `VLLM_HCU_QWEN_CK_GDN`. Capture uses the native path. Eager calls read live device bounds for any storage seen during capture, even after an intervening metadata build. |
| Causal convolution | `VLLM_HCU_GDN_CONV_TILE=1` specializes the verified native launcher. Wrappers keep their own call path. |
| Gemma RMSNorm | The compiled path preserves the residual updates. INT8 reuse requires the configured quantization path and an eligible projection. Eager inference requantizes the current BF16 input. |
| PA512 decode | `VLLM_HCU_QWEN_PA_DECODE=1` requires a separate FlashAttention extension and `VLLM_HCU_QWEN_PA_DECODE_MANIFEST`. Only the qualified `forward_precise_bf16_residual` entry can run. Missing or mismatched proof retains the original attention implementation. |

## Packaged Triton assets

The wheel includes the gfx936 code objects and CPython launchers as individual
ELF files. `vllm_hcu/gfx936_fusions/assets/manifest.json` lists their SHA-256
digests, shared compiler defaults and per-kernel metadata. Identical code
objects share a file. The loader verifies the files locally before updating
Triton's cache. A missing or damaged asset disables the packaged fusions
before any callbacks are installed.

## Device checks

Run each group in a fresh process. The Gemma checks require the compiled
binding to be enabled at import time. Keep the checks for the PA512 external
library separate and follow the prerequisites in
`tests/runtime_patch/test_qwen_pa_decode_device.py`.

```bash
export VLLM_PLUGINS=__disabled__ VLLM_HCU_RUN_REVIEW_DEVICE_TESTS=1
python -m pytest -q tests/runtime_patch/test_ck_prefill_review_device.py
VLLM_HCU_USE_CUSTOM_OPS=1 VLLM_HCU_USE_CUSTOM_QUANTIZATION_GEMM=1 \
VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM=1 VLLM_HCU_USE_FUSED_RMS_QUANT=1 \
VLLM_HCU_GEMMA_NORM_QUANT=1 VLLM_HCU_GEMMA_NORM_QUANT_COMPILE=1 \
VLLM_HCU_GEMMA_NORM_QUANT_BOUND_ONLY=1 \
python -m pytest -q tests/runtime_patch/test_gemma_review_device.py
python -m pytest -q tests/kernels/test_fp8_large_cache_decode.py \
    tests/kernels/test_gfx936_prefill.py
```

Compare generated tokens and task accuracy with production inputs before
enabling optional fusions. Passing per-layer error bounds does not establish
identical greedy decoding.
