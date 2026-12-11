# Qwen4 GPTQ compressed-tensors W4A8

Verified on 2026-12-09 with vLLM `0.33.0+dtk2610.torch2130.2611101131.g7364da` on nmz30, container
`lwc-qwen4w4a8-test-2610`, physical GPU3 / API port8001.

Checkpoint: `/model_fast/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors`. It contains 62 safetensors shards,
63109038400 bytes. Routed experts are symmetric static
channel INT4 with dynamic symmetric token INT8 activations. Other Linear
layers retain the serialized INT8 or BF16 policy, including ignored router,
attention output, norms, head and MTP fusion projections. PLE tables remain
BF16 on the GPU. Only the independent DAS plugin is changed.

## Serialization and runtime

The plugin registers `hcu_qwen4_ct_w4a8` through the public quantization
registry. Automatic admission requires Qwen4 main/MTP model types, ROCm
and the compressed-tensors pack-quantized channel-INT4/token-INT8 schema.
Unrelated models and explicit alternative quantization methods are not
selected. Expert construction requires uniform schemas and TP1/EP1;
inherited native provider checks reject unsupported topology/activation.

CT stores eight offset-binary INT4 values, low nibble first, in INT32.
The loader reorders nibbles and removes the offset in packed byte storage,
retaining every integer. CT channel scales are exactly converted into the
reused provider's /16 serialization domain; its existing x16 preparation
restores the original scales without rounding loss. No offline checkpoint
rewrite, dequantized expert weight expansion, or re-quantization is used.

Exact per-expert packed-weight/scale/shape mappings are attached to the
owned layer, retaining Core's native gate/up/down loading decisions.
All expert shape metadata and inherited weight/scale coverage are checked
before native AITER moe_c/Marlin preparation. Post-load updates require
a worker restart. The Core CPU-only CT W4A8 expert selector is bypassed
only by this owned Qwen4 configuration.

Core 0.33 moves standalone MTP layer 0 to runtime layer 40 and changes its
model type to `qwen4_exp_mtp`. The plugin admits this type and resolves
draft quantization/ignore regexes against checkpoint MTP names, preserving
BF16 fc/router/attention-output projections. Its PLE compatibility hook
defers to the existing plugin CT shard selector, preserving BF16 storage.

## Validation

- 12 actual matrices from target layers 0/19/39 and MTP0: canonical INT4
  integers and dequantized values are bitexact against the installed
  compressed-tensors unpacker; the full signed INT4 range round-trips.
- Native RoutedExperts CPU loading of 18 tensors from two actual experts:
  weights/scales are bitexact, shape metadata and loading coverage are
  complete, and post-load updates are rejected.
- Main/draft registration, layer schemes, BF16 PLE selection and unrelated
  model/explicit-method rejection are checked without GPU kernels.
- Full model loading, native learned MTP2 and FULL decode graph capture
  succeed. Arithmetic and Python function generation smokes pass.
- Worker audit verifies 40 target and 1 draft native packed INT4 methods,
  full 248320 draft vocabulary, GPU BF16 PLE, FP8 E4M3 main KV and FP8
  indexer KV. No forced acceptance or draft vocabulary trimming is enabled.
- Full HumanEval: **155/164 (94.51% pass@1)**,
  zero truncations, 164 response files. Temperature 0, seed 42, thinking off,
  max_tokens 4096, client concurrency 8, serving max_num_seqs 1, 16K context.
  Functional evaluator and prompts are unchanged from the SlimQuant runs.
  Failed tasks: HumanEval/67, HumanEval/77, HumanEval/108, HumanEval/115, HumanEval/127, HumanEval/130, HumanEval/132, HumanEval/140, HumanEval/145.
- AST and git diff checks pass. All 2993 installed vLLM Python
  files, the private native library and the HumanEval runner retain their
  recorded SHA256. The original plugin directory is untouched.

The initial 2026-12-09 loading acceptance did not include serving TPS.
The combined-branch benchmark is recorded below.
The previous SlimQuant accuracy was 154/164; weight format, quantized
weights and PLE storage differ, so score changes are not attributed to
the packing adapter alone.

## Reproduction and artifacts

Run: `/pod/workspace/qwen4/logs/w4a8-gptq-ct/20261209-135619`. Configuration, argv and environment are in `service.json`;
runtime/quantization/PLE audits, source manifests and all HumanEval raw
responses, samples and functional results are preserved there.
Validation scripts and format/loader reports live in `/pod/workspace/qwen4/experiments/w4a8-gptq-ct-20261209`.

Use `python3 /pod/workspace/qwen4/experiments/w4a8-gptq-ct-20261209/start_service.py` only with this task's GPU3/8001 free;
then `python3 /pod/workspace/qwen4/experiments/w4a8-gptq-ct-20261209/evaluate.py` runs readiness, generation smokes and the
full 164 evaluation serially. The launcher retains the existing tokenizer
compatibility directory: vocabulary, tokenizer Python sources, chat template,
added-token definitions and EOS token match this checkpoint. Its metadata
normalization is recorded separately from the source checkpoint.

The verified launcher uses GPU memory utilization 0.60 because the checkpoint
has about 40.96 GB of BF16 PLE tables. No new environment knobs are introduced.
The service alias is `Qwen4-35B-A3B-GPTQ-W4A8`. Stop only the PID group recorded
in this experiment's `active-service.json`; other GPU services are outside
this task. The combined FP8/W4A8 branch below is the baseline for subsequent optimization.

## Combined FP8/W4A8 branch acceptance (2026-12-11)

Branch: `proj_033_qwen4_35B_A3B_FP8_W4A8`.
Tested code commit: `a25caa3d95c97456e41ec8bf174465295aee985c`; tree `6a734a569b2b69b2e1509b396644118000928e23`.
The integration preserves the FP8 changes through `a0c52c04` and ports the
W4A8 decode, HC geometry and GPTQ loading commits from the isolated W4A8
branch. The local checkout, GitHub branch and container deployment were
verified against the same commit and tree before testing. Future W4A8
optimization uses this branch and the isolated deployment directory
`/pod/workspace/qwen4/codes/vllm-plugin-das-w4a8`.

The container's installed vLLM 0.33 is unchanged. Required F821 lint and
AST checks pass for all 16 transferred Python files. The merged deployment
passes the 12-matrix bitexact packing/dequantization checks and the native
18-tensor loader, coverage and reload-rejection checks. Two generation
smokes and a thinking smoke pass. Runtime audits confirm 40 target and one
draft packed INT4 expert methods, BF16 PLE on the GPU, the full 248320 draft
vocabulary, native learned MTP2, FP8 E4M3 main KV and FP8 indexer KV.

### HumanEval

Original extraction and functional evaluator: **159/164 (96.95% pass@1)**.
Thinking is enabled in all 164 responses; finish reasons:
`{"stop": 164}`. There are no truncated responses.
Each completion budget is `16384 - server-tokenized prompt length`.
Temperature 0, seed 42, one sample per task, client concurrency 8,
functional timeout 3 seconds. The exact previous thinking runner is reused
(SHA256 `98fb203a1a4b530204d9ed10b9259e9369995f417a3b63461d5c5faa2b81acc1`).

Failed tasks: HumanEval/57, HumanEval/62, HumanEval/108, HumanEval/116, HumanEval/145.
The prior original-procedure score was 156/164. This run also changes the
physical GPU and serving batch capacity, so the difference is not a
controlled estimate of the integration's accuracy effect.

A supplemental uniform opening-fence normalization on the same stored
responses gives 159/164 (96.95%). This diagnostic
makes no model calls, source-code corrections or resampling; the primary
score above retains the original extraction.

### Fixed 8K input / 1K output concurrency sweep

Single physical GPU0, TP1, context 16384, `max_num_seqs=128`,
`max_num_batched_tokens=2048`, GPU memory utilization 0.90, MTP2,
prefix caching disabled. All concurrency levels use the same service.
The allocator reports 2,257,091 KV tokens, sufficient for this workload.
GPU3 used by the earlier run was occupied by another workload.

Official `vllm bench serve`, random fixed 8192-token inputs and 1024-token
outputs, range ratio 0, no common prefix, streaming `/v1/completions`,
temperature 0, seed 42 and `ignore_eos=true`. This completions benchmark
does not apply a chat template. Each level measures `max(8, 4 * concurrency)`
requests; one initial endpoint check and up to four warmup requests are
excluded.

| Client concurrency | Requests | Output tokens/s | Mean TTFT ms | Mean TPOT ms | Max running observed | Preemptions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 148.98 | 1250.23 | 5.497 | 1 | 0 |
| 2 | 8 | 212.82 | 1760.49 | 7.625 | 2 | 0 |
| 4 | 16 | 320.05 | 1991.36 | 9.955 | 4 | 0 |
| 8 | 32 | 431.65 | 2755.70 | 15.205 | 8 | 0 |
| 16 | 64 | 508.32 | 4208.29 | 26.616 | 16 | 0 |
| 32 | 128 | 570.12 | 7704.56 | 47.164 | 32 | 0 |
| 64 | 256 | 632.42 | 14244.68 | 85.704 | 64 | 0 |
| 128 | 512 | 642.96 | 73553.20 | 121.534 | 91 | 0 |

All 1024 scored requests complete with zero errors. Every request's actual
input/output lengths are checked against 8192/1024. Output throughput is
measured total output tokens divided by benchmark wall time, including
prefill and draining. Per-request decode rate is `1000 / mean_TPOT_ms`;
it has a different denominator. Scheduler running/waiting counts, cache
usage and preemption counters are sampled throughout each level.
At client concurrency 128, the observed running peak is
91, the waiting peak is
125, and preemptions are
0. Client concurrency is the HTTP in-flight
limit; the running count is measured independently.
The previous sweep used GPU3, only 60% memory and `max_num_seqs=64`, so
these measurements should not be presented as a controlled speedup ratio.

Post-run checks verify all 417 plugin Python files,
all 2993 installed vLLM Python files, the native library,
evaluator and measured Git tree remain unchanged during acceptance.

Artifacts: `/pod/workspace/qwen4/experiments/fp8-w4a8-branch-20261211`. This directory preserves `service.json`,
`protocol.json`, exact commands, raw HumanEval requests/responses and
functional results, runtime/quantization audits, per-request benchmark
JSON, scheduler samples and source manifests. The supplemental fence-only
score is in `format-normalized/summary.json`.
