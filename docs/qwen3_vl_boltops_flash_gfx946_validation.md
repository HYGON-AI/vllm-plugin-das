# Qwen3-VL BoltOps and gfx946 FlashAttention validation

## Runtime changes

Base: `4d35797837d7533ba0ca25a712243e6fddf094aa` on
`proj-qwen-adapter`.

- Latch the serialized worker GEMM policy when no current model configuration
  is available. A current configuration still takes precedence. Repair known
  early-imported dispatcher aliases only while they reference the original
  function, and preserve the input's leading dimensions after BoltOps GEMM.
- Route Qwen3-VL's full-patch vision Conv3d projection through the configured
  `BOLT_GEEM` implementation. Unsupported inputs and `AUTO` keep their fallback.
- Make unpacked vision FlashAttention Q/K/V contiguous. For non-AITER BF16
  gfx946 head size 72, zero-pad to 128, preserve the original attention scale,
  then crop the output to 72. Other architectures/dtypes/head sizes retain
  their existing dispatch.
- For the native 128-token prefill ABI, gather valid KV page references without
  GPU `unique` or boolean selection. Ignore stale trailing table entries and
  remap shared-page references correctly.

The original pinned CPU metadata path remains unchanged. No pageable-metadata
workaround is included.

## Tested environment

- SHAOBO / gfx946, BF16, tensor parallel size 1.
- Torch `2.13.0+dtk2704.2612041830.g00a6d0`.
- vLLM `0.28.1+dtk2704.torch2130.2612021820.gb95ba2`.
- BoltOps `0.2.0+dtk2704.2612071335.g09c139`.
- Triton `3.6.0+dtk2704.torch2130.2612071253.g8c7613`.
- FlashAttention `2.8.4+gfx946`.

The five runtime source files match those packaged in the qualified wheel,
SHA256 `df13499cafbfe346afd97c8b7b7b55310dcd0f7fcf6674b189f50825ec35c127`.
No native extension was changed.

## Numerical checks

Recorded device regressions cover:

- Vision patch embedding: BF16 GEMM `N=1152, K=1536`, with
  `M=784,1568,5488,50176`; compare sampled elements against CPU FP32 reference,
  reject raw `F.linear` on the selected BoltOps path, and check CPU fallback.
- Original pinned metadata after synchronized BoltOps GEMM: image counts
  `1,7,64,128`, including observed `pin_memory=True` allocations.
- Native128 prefill: lengths `17,85,128,129`, numerical attention comparison,
  shared pages, stale table padding, empty rows, and decode/contiguous gates.
- Vision wrapper: noncontiguous projected QKV, mixed lengths `196,784`, and
  default/explicit scales with padded head size 128.

An additional **native, unpadded** BF16 head-size-72 test passed at 1300 MHz on
2026-12-08 11:56 (Asia/Shanghai): Q/K/V `[784,16,72]`, contiguous,
one sequence, noncausal, `layout="bshd"`, `softmax_scale=72**-0.5`.
Both the FA call and device synchronization completed; CPU SDPA comparison
reported maximum absolute error `0.00104424` and process exit code 0.
There were no new dmesg entries, and the serving health endpoint remained 200.
The process emitted runtime version-mismatch and SharedSignalPool leak warnings.

This latest native test did **not** reproduce the earlier head-size-72 fault.
The padding adapter is retained as the previously service-qualified workaround;
successful padded service tests are not evidence that the native72 kernel was
fixed. One unpadded call also does not qualify all shapes or runtime conditions.

## Serving repetitions

Model: `Qwen3-VL-8B-Instruct`, FlashAttention for decoder and vision encoder,
`--gemm-backend BOLT_GEEM`, block size 128, GPU utilization 0.80,
`--max-num-batched-tokens 16384 --max-num-seqs 256`, prefix caching disabled.
The qualified launch uses `VLLM_HCU_USE_FLASH_ATTN=1`,
`VLLM_HCU_USE_FLASH_ATTN_VARLEN=0`,
`VLLM_HCU_USE_FLASH_ATTN_UNIFIED=0`,
`VLLM_HCU_NATIVE128_SEPARATE_KV=1`, and `TRITON_DISABLE_EBARRIER=1`.

Each run: maximum concurrency 256, 1024 synthetic multimodal requests,
30 text tokens plus one 448x448 image, 300 output tokens/request,
unlimited request rate, two warmup requests. All runs produced 307200 output
tokens with 1024 successes, zero failures, post-run health 200 and text reply OK.

| Start, Asia/Shanghai | Die frequency MHz | Output token/s | Mean TTFT ms | Mean TPOT ms | Chip peak Die5/6 C |
| --- | --- | --- | --- | --- | --- |
| 2026-12-08 11:11:45 | 800 | 1636.26 | 9618.67 | 124.42 | 55 / 57 |
| 2026-12-08 11:18:20 | 800 | 1658.80 | 9500.13 | 122.65 | 55 / 57.25 |
| 2026-12-08 11:22:48 | 800 | 1659.28 | 9488.70 | 122.68 | 56 / 57.75 |
| 2026-12-08 11:35:40 | 1300 | 2421.74 | 6746.03 | 83.18 | 66.75 / 70.25 |
| 2026-12-08 11:39:11 | 1300 | 2412.65 | 6801.11 | 83.37 | 68 / 71 |

Each run had no new dmesg lines or captured service VMFault. Telemetry was
sampled once per second with no sampling errors. Repeated runs reuse the same
service and random seed, so multimodal cache and JIT state differ from a cold
run; these results are not an isolated clock-scaling comparison.

## Limits

- Selected existing runtime contracts (`unquantized or prefill or contiguous or
  layout` across `test_flash_attention_and_pp.py` and `test_quant_gemm_aiter.py`):
  84 passed, 5 failed. The same 5 cache-writer tests also fail on the unmodified
  base commit when devices are hidden: their writer capability check queries
  the current device. Exposing the device instead reaches a pre-existing Triton
  FP8 compilation failure in those same tests. This is not a fully green suite.
- The prefill gather copies lengths to CPU and synchronizes. It is an eager
  prefill adaptation, not new CUDA-graph/fullgraph support. Decode is gated out.
- Shared KV pages may be copied once per reference, so temporary storage is
  proportional to summed active page references rather than unique page IDs.
- Earlier 1500 MHz runs had intermittent whole-host connectivity loss. These
  changes and lower-frequency repetitions do not establish that its root cause
  is resolved.
