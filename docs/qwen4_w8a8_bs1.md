# Qwen4 SlimQuant W8A8 single-concurrency validation

All implementation changes are in `vllm-plugin-das`, on
`dev/qwen4-35ba3b-bs1-tpot`, continuing the verified BF16 commit
`1f4f1506b83fcd466327ee8f863ffb75195ed150`. The vLLM checkout is unchanged;
`vllm-source-preserved.json` compares its tracked diff before and after this work.

The checkpoint is
`/pod/workspace/qwen4/models/Qwen4-35B-A3B-w8a8-slimquant`.
The existing compressed-tensors dense INT8 path, plugin AITER INT8 expert
provider, and plugin INT8 PLE lookup are reused. `slimquant_w8a8` is registered
as a distinct format. Experts retain raw INT8 values and FP32 channel scales;
the W4A8 nibble unpacking and scale multiplication are bypassed. W4A8 format
validation remains separate. The provider accepts both the 0.33 and main-line
shared-expert configuration field names and rejects requested shared fusion.

The checkpoint audit found 11 shards, 1,892 tensors, 82 expert projections
(including MTP), 216 dense INT8 projections, and 128 INT8 PLE shards. All 426
scale tensors are finite and positive. Model loading reported 35.56 GiB of device
memory. This is model memory, not the full serving/KV reservation.

The checkpoint omits `tiktoken.model`. Its tokenizer configuration,
`tokenization_qwen4.py`, and `encoding_qwen4.py` are byte-identical to the original
Qwen4 model. The launch tool therefore explicitly uses
`--tokenizer /pod/workspace/qwen4/models/Qwen4-35B-A3B` while model and MTP weights
come from the W8A8 path. No checkpoint files are rewritten.

The serving topology is one gfx938 GPU, TP1/DP1, max-num-seqs 1, MTP3,
FP8 KV/indexer cache, and `HIP_GRAPH_ACCUMULATE_DISPATCH=0`. Each attempt gets a
fresh vLLM compilation cache. The verified BF16 small-row LM-head and QSA hooks
remain active. Experimental BF16 tiny-MoE and GDN projection switches are off.

Run `tools/qwen4_w8a8_bs1.py launch --label NAME --gpu 0` to launch.
The tool reads `/pod/workspace/qwen4/logs/w8a8-bs1/latest-path.txt` as its artifact
root. `tools/qwen4_w8a8_pipeline.py` waits for readiness and then runs:

1. Worker RPC audit of target and draft model weights and execution methods.
   If the Core development RPC route is disabled, the pipeline explicitly
   records its fallback to the post-load backend table in the server log.
2. Chinese and Python-code smoke requests.
3. All 164 HumanEval problems, one deterministic sample each, temperature 0,
   thinking disabled, max output 4096, official `human-eval==1.0.3` tests with
   timeout 3 seconds and OpenCompass-style first-code-block extraction.
4. A warmed BS1 benchmark of 20 sequential requests, exactly 8192 input token
   IDs and 1024 output tokens, temperature 0 and ignore-EOS.
5. A separate steady decode trace, after the benchmark.

HumanEval uses the standard instruction from the existing local OpenCompass
configuration. It records every raw request/response, sample, task result,
finish reason, dataset hash, and generation setting. It does not assert an
unrequested accuracy threshold or silently discard failed problems.

Throughput is **decode-only**: `(output_tokens - 1) / (last_token - first_token)`
per request, aggregated as `1000 / mean(TPOT_ms)`. Prefill/TTFT and benchmark
aggregate output throughput do not count toward the TPS target. The current
performance goal remains open until measured results meet it.

`tools/qwen4_w8a8_bs1.py watch` scans GPU memory every 120 seconds. It retries
only W8A8 startup memory failures on a sufficiently free GPU, then requeues the
same validation sequence. It does not restart the superseded BF16 configuration.

Artifacts for this migration are under
`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/`.
The verified baseline is `w8a8-mtp3-moe-compat`. The Core development RPC route
returned HTTP 404; runtime evidence therefore comes from the post-load backend
table: target 40 and draft 1 `HcuAiterInt8Experts`, target 120 and draft 3
`TritonInt8ScaledMMLinearKernel`, plugin INT8 PLE, and BF16 small-row LM head.

The complete HumanEval result is **156/164, pass@1 95.12%**. All requests stopped
normally without truncation. Failed tasks are 9, 69, 102, 108, 113, 120, 130,
and 145. There is no matching BF16 accuracy run establishing a quantization loss.
The artifact is `humaneval-164/summary.json` under the baseline directory.

The complete warmed 20-request 8K/1K benchmark reports **149.7497 decode TPS**,
mean TPOT **6.67781 ms**, P95 **8.81870 ms**, maximum **10.92938 ms**, and
standard deviation **1.55212 ms**. The slowest request achieves **91.4965 TPS**;
this is not an all-requests-over-100 result. Settings and per-request token IDs
are recorded in `baseline-8k1k-n20/`. Streaming retains decoded text and also
returns token IDs to count tokens whose decoded text is empty.

The separate 24-iteration steady trace is `trace/baseline-decode*.json.gz`.
Summed GPU kernel durations (not end-to-end wall-time shares) identify generic
INT8 scaled MM (12.85%), compiled SiLU/multiply (8.43%), small-row LM head
(6.97%), first INT8 expert GEMM (6.31%), second expert GEMM (3.65%), and expert
sorting (3.34%) as candidates. Shape-matched numerical and graph checks must
precede any optimized serving path. The 500 decode TPS goal remains open.

The guanyu branch was consulted for its existing SlimQuant/compressed-tensors
integration, including commit `4577baba71b5428d7e3dc3409f4eeb5eee3951aa` and the
`slimquant_facade.py`, `patch_compressed_tensors_w8a8_int8.py`, and
`patch_compressed_tensors_moe_w8a8_int8.py` paths. Its 0.28 layout patches are not
applied blindly to the current 0.35 Core contract.

## December 4 dense and shared-expert overlap experiments

The dense INT8 candidate was tested with both shared-expert stream settings,
using the same 8192/1024, 20-request, concurrency-1 decode-only protocol:

| Experiment | HumanEval | Decode TPS | Mean TPOT (ms) |
|---|---:|---:|---:|
| `w8a8-dense-multistream-195136` | 158/164 | 144.1852 | 6.935524 |
| `w8a8-dense-serial-201545` | 158/164 | 180.9742 | 5.525650 |

The serial setting is the fastest completed full validation at this point.
Only 6/20 generated token sequences match between these two runs and MTP
acceptance differs, so their throughput difference cannot be attributed wholly
to overlap. The corresponding trace and metric comparison is recorded in
`shared-stream-ab-comparison.json` under the artifact root.

A final small fixed-input graph test exchanged the submission order of
shared and routed experts. Both overlap outputs equal the serial output.
This probe uses the original AITER INT8 expert backend, not the new packed
MoE candidate. Each graph contains 16 invocations; timings are the median
of five batches, each containing ten replays, with
`HIP_GRAPH_ACCUMULATE_DISPATCH=0`.

| Rows | Serial (us) | Shared first (us) | Routed first (us) | Latency reduction |
|---|---:|---:|---:|---:|
| 1 | 80.220 | 87.273 | 77.248 | 3.70% |
| 4 | 140.760 | 145.123 | 131.320 | 6.71% |

These small isolated gains do not establish a serving improvement. Per the
requested limited trial, shared-expert overlap tuning stops here and serving
keeps `--shared-stream 0`. Raw evidence is in
`int8-shared-overlap-quick-ab.json` and `shared-overlap-decision.json`.
The packed INT8 MoE candidate remains a separate experiment whose end-to-end
results must pass the full pipeline before any performance claim.

## Qualified packed INT8 experts and activation fusion

The packed expert path uses gfx938 signed `v_dot4_i32_i8`, preserving
INT32 sums, raw INT8 weights, FP32 channel scales, BF16 projection/activation
boundaries, and Core top-k output reduction. It is restricted to the Qwen4
SlimQuant W8A8 geometry, TP1/DP1 without EP/EPLB/SP, and M=1..4.
Larger or unsupported inputs retain the existing expert backend.

The optional SiLU/quant fusion keeps the native intermediate BF16
rounding and Core INT8 rounding. All 48 changed-input/changed-weight expert
checks match Core exactly. M1 packed dense also matches Core exactly; M2..4
retain the earlier hipBLASLt implementation with qualified BF16 tolerances.

| Experiment | HumanEval | Decode TPS | Mean TPOT (ms) | P95 TPOT (ms) |
|---|---:|---:|---:|---:|
| `w8a8-packed-moe-serial-203446` | 160/164 | 182.5683 | 5.477401 | 7.957927 |
| `w8a8-fused-packed-dense-210407` | 160/164 | 195.4261 | 5.117023 | 6.671835 |

The fastest completed configuration is launched with
`--decode-w8a8 --shared-stream 0 --packed-int8-moe --packed-dense-m1
--fused-int8-activation`. The final two flags are off unless explicitly
requested. All results use the same 20-request 8192/1024 BS1 decode-only protocol.
The slowest request in the 195.4261-TPS run achieves 145.9589 TPS.

Only 4/20 output sequences match across these two runs; mean MTP
acceptance lengths are 3.30371 and 3.36046. Their measured throughput
difference is not a controlled attribution to activation fusion alone.
`fused-packed-dense-comparison.json` records the comparison. The latest
trace confirms 1032 fused `silu_quant_kernel` calls, with the separate expert
SiLU removed. Its summed kernel duration is 430.8194 ms over 24 iterations.
The remaining 1032 generic QKV `scaled_mm_kernel` calls motivate a separate
runtime-dispatch experiment; its serving performance is not yet validated here.
The 500 decode TPS objective remains open.
