# Experimental native hdim72 vision FlashAttention

This is a draft experiment, not a service-qualified replacement for the
padding workaround in [PR #620](https://github.com/HYGON-AI/vllm-plugin-das/pull/620).
The native candidate completed one 128-concurrency benchmark, but a subsequent
image request crashed the engine in the gfx946 native hdim72 kernel.

## Scope and dependency

Parent: PR #620 commit `b1da488bb250fd632e2bf7397c2dbb28f5b873f4`.
This candidate removes vision BF16 gfx946 head-size-72 padding to 128 and the
associated scale substitution/output crop. Non-AITER Q/K/V still become
contiguous. The original wrapper receives the native head size and unchanged
scale, including `None`. AITER dispatch remains unchanged.

The wheel comparison found exactly one differing Python file:
`vllm_hcu/patch/worker/op_opt/patch_mm_encoder_fa.py`, out of 459 Python files.
The rebuilt native extension was byte-identical between the two candidate
wheels, SHA256
`63a0f9f6acd7b8728a6389a7cbe8a02b1a2874679278b3769281e7cd7bf4a5d7`.
Until #620 is merged/rebased, this stacked PR also shows its inherited changes.

## Validation on 2026-12-08

Container: `qwen_vl_bs64_c58bc97`; gfx946, both dies at 800 MHz, BF16, TP1.
FA `2.8.4+gfx946`, Torch `2.13.0`, BoltOps
`0.2.0+dtk2704.2612071335.g09c139`.

Both service runs used classic HG FlashAttention for decoder, FlashAttention
for the vision encoder, `--gemm-backend BOLT_GEEM`, block size 128,
`--max-num-batched-tokens 16384 --max-num-seqs 256`, prefix caching disabled,
and **`--kv-cache-memory-bytes 68719476736` (64 GiB)** with the default allocator.
`PYTORCH_CUDA_ALLOC_CONF` and `VLLM_HCU_NATIVE128_SEPARATE_KV` were unset.
The full command is in PR #620's reboot validation section.

Each benchmark: concurrency 128, 512 random multimodal requests, 30 text tokens
plus one 448x448 image, 300 output tokens/request, unlimited request rate,
two warmups. Each completed 512/512 with zero failures, 153600 output tokens,
and post-benchmark health 200/text reply OK.

| Implementation | Benchmark start (Asia/Shanghai) | Output token/s | Mean TTFT ms | Mean TPOT ms | Chip peak Die5/6 C |
| --- | --- | --- | --- | --- | --- |
| PR #620 padding | 13:48:00 | 1436.57 | 9940.98 | 55.95 | 59.25 / 61.25 |
| Native72 candidate | 13:55:51 | 1633.85 | 7023.57 | 54.94 | 59.00 / 60.75 |

These are one run per implementation, with shared JIT/device history. They do
not establish a general performance improvement or native72 correctness.

Wheel SHA256:

- Padded PR head:
  `dd72d874ea5f4840cb945a06b60032097e0a21536da69a2b27da154d9d60ef61`.
- Native72:
  `01c093cdf69a38a74ff5b7427b635a43d3aa773c72b9e723456ea2d2ebe8ba05`.

## Blocking post-benchmark failure

After each benchmark, the client sent two sequential chat requests with
solid-red PNG images, first 224x224, then 448x448. Prompt:
`What is the dominant color in this image? Reply with one word.`
Temperature 0, maximum 16 output tokens, one image per request.

- Padding: both requests returned `Red`; subsequent health check passed.
- Native72: the 224 request returned `Red` (88 prompt tokens, 2 output tokens).
  The following 448 request returned HTTP 500 and the engine exited.
  Runtime output at 13:59:45 identified a VMFault in:

```text
_ZN15flash_attention6gfx9463f166hdim724wasp10persistent27flash_attention_wasp_kernelINS1_26FlashAttentiontilingTraitsILi96ELi96ELi256ELi128ELi32ELi64ELi32EEENS1_29FlashAttentiontilingSchedulerILb0ELb0EEENS1_24FlashAttentionCaseTraitsILb0ELb0ELb1EEENS1_23FlashAttentionOptTraitsILb1ELb0ELb0ELb1ELb0ELb1ELb1EEE14__hip_bfloat16fEEvNSt11conditionalIXsrT1_8isVarlenENS1_19Flash_varlen_paramsENS1_16Flash_fwd_paramsEE4typeE
```

There were no new host dmesg entries, despite the service's runtime VMFault
dump. The failing run is `pr620_native72_c128_20261208_135302`; its `service.log`
and `image_smoke.log` were preserved. The benchmark's success and process exit
code must not be used to claim that this complete validation passed.
The root cause of the native kernel failure is not established.

## CPU boundary contracts

Six cases cover native head dimensions 72/64/128, BF16/FP16, default/custom
scale, QKV contiguity/value preservation, AITER identity, and idempotence.
On the padded implementation, the two BF16 native72 shape contracts failed
as expected (2 failed, 4 passed). On this candidate, all 6 passed.
These tests substitute the FA call and do not qualify the hardware kernel.

```bash
PYTHONPATH=. VLLM_PLUGINS=__disabled__ \
  HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  python -m pytest -q tests/runtime_patch/test_mm_encoder_fa_native_head_dim.py
```

## Separate startup allocation issue

With the automatic KV budget, the padded PR head failed allocating 95.57 GiB
while the runtime reported 126.10 GiB free. A fresh Torch-only process could
allocate 95.57 GiB alone, but 17 GiB followed by 95.57 GiB failed. The default
allocator passed 17 GiB followed by 64 GiB. Expandable segments passed the large
allocation probe but failed full service initialization, so that option was
not retained. Both comparison runs instead used the explicit 64 GiB KV cap.
This workaround does not establish an allocator or driver root-cause fix.

The native72 change remains draft pending investigation and end-to-end
qualification. PR #620 retains padding; the original container was rolled
back to that package after collecting this failure.
The subsequent restart of the padded package also faulted, in the distinct
hdim128 paged-decoder `flash_fwd_splitkv_tile16x32_kernel`, before serving.
The original service is therefore not currently healthy; restoring a package
must not be described as restoring a working service.
