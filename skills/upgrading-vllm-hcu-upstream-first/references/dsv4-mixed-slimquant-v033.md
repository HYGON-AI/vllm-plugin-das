# V4 mixed SlimQuant v0.33 local qualification

The explicit checkpoint policy is routed signed INT4 high-nibble-first weights,
INT8 per-channel attention/shared/main projections, and BF16 compressor/wo_a.
Use its own `hcu_dsv4_slimquant_w4a8` config. Legacy SlimQuant, ordinary CT,
block FP8 and pure channel FP8 must retain their original owners.

Checkpoint expert scales already use the HIPC /16 domain. Pass them unchanged
to HIPC packing and kernels. Do not use CT offset-binary nibble conversion,
another divide-by-16, or a pure FP8 decoder. Core loaders retain expert mapping;
the load-scoped scale alias does not mutate the global model mapper.

DeepEP auto selects HT for prefill/piecewise and LL for full decode, using
the actual Core descriptor/capture intent and one jointly sized native buffer.
DSpark uses an owned AG-RS draft scope without changing the official algorithm.
The allowlist keeps wo_a, compressors, router and norms in their native dtype.

Host-dynamic HT dispatch cannot run inside a captured stream: it waits for GPU
counts that have not executed. Use Core's breakable eager boundary for the HT
kernel, with static routed and internally overlapped shared-expert output
buffers. Consume the real SharedExperts Python state inside every boundary
call; publish the static buffer to the Core consumer only during capture.
Leaving the shared result in its Python slot makes later replay assert or
reuse stale state. Surrounding operations remain captured and LL remains FULL;
do not force the whole model eager or reject Core's 512 PIECEWISE descriptors
merely because the distinct FULL/LL capacity is 384.

Scope: BW1100/gfx938, H4096/I2048, 256 experts/top6, TP1/DP8/EP8,
BF16 SiLU/clamp10, no LoRA/EPLB/DBO/offload. Original launch parameters,
including sparse MLA, E4M3 KV, prefix cache, probabilistic DSpark5, 8192/64
and automatic context length, are not relaxed.

CPU final cohort: 166 passed, 10 hardware skipped; this includes 95 mixed,
loading, transport and breakpoint cases, 21 Adapter cases and 50 legacy cases.
Native HIPC contiguous/masked probes pass two waves each, at unchanged
rtol0.01/atol0.001 and zero observed error. Independent reference arithmetic
includes the actual default BF16 SiLU and product storage rounding. A real
Core breakable Graph and SharedExperts state probe passes three waves with
zero error. These are structured local-shard probes, not broad random or
standalone eight-rank transport qualification.

Original-command target serving and main/draft FULL_AND_PIECEWISE capture pass.
Full HumanEval: 160/164, 97.5610% single-sample Pass@1; zero request errors,
161 stops and three 30000-token caps (99,129,145). Four failures (116,99,129,145)
remain scored. Use EvalScope1.15.1, n1, batch8, seed42, temperature0, top_p1,
max_tokens30000, timeout6000, low reasoning and the original parser. Generated
code runs only in the isolated Docker scorer with the official four-second
limit and scorer SHA256
`912739f5b439505aaf616de316793782d2a08405e82e1b9025190362c7ca406b`.

Target evidence: `run/qualification-20261212_1854`, samples/reviews under
`run/accuracy-20261212_185950-806018/20261212_190024`; native evidence:
`run/shared-state-native-20261212_1855`; final CPU:
`run/final-cpu-20261212_1924`. All product Python/packaging and original
startup/evaluation scripts match their frozen pre/post accuracy hashes.
Core is clean. Failed startup/capture/replay attempts remain archived in
the project's `MIGRATION.md`; they are not extra accuracy trials.

Initial equal prefix replies went to different DP engines and had zero cache
hits; they do not prove warm-cache behavior. The subsequent original-command
recheck pins two requests to each rank0–7. All eight engines record 1792 hit
tokens and equal final content; reasoning text differs for ranks2–7. Do not
claim complete response byte equality or cache numerical equivalence. All64
global concurrent short requests pass; this is not per-rank64 or full-length
concurrency. See `run/functional-final-20261212_1908`; the final code hashes
must still match the full-accuracy frozen source, not merely the old base SHA.

Same-checkpoint v0.28 full HumanEval: 160/164 (97.5610%), zero request errors,
160 stops and four caps (81,99,116,145). Aggregate target delta is zero points,
with task81 improved and task129 regressed. Per-task input messages/token
counts match, totaling26745 input tokens per run. One run per runtime is not
per-task or statistical equivalence. Preserve all samples and failures.
Baseline: `run/baseline-028-20261212_1854`; comparison:
`run/qualification-20261212_1854/humaneval-comparison.json`.

CLI `fp8_e4m3` is unchanged; Core canonicalizes FLASHMLA_SPARSE to dedicated
`fp8_ds_mla` storage. Auto-fit 1048576 does not prove a one-million-token
request, quality or full-length concurrency. Controlled target shutdown exits
the launcher with zero, but worker grace-period and nanobind warnings remain.
No throughput improvement, clean shutdown, other hardware or release claim.

Publication qualification freezes both repositories including new source
files, runs native/changed-input Graph gates, serves the original command and
evaluates all 164 HumanEval tasks with isolated code execution. The results
above compare the same weights and input protocol on v0.28. Keep actual
failures and request/truncation counts; never reuse a different weight format's
score. Bind final committed product blobs to the frozen accuracy hashes and
recheck the integrated original command after committing, before pushing.

Rollback means selecting the preserved independent base checkout/runtime,
not silently decoding this checkpoint as CT or changing the launch backend.
The clean v0.33 base rejects `deepep_auto`, so rollback alone is not a qualified
replacement for this original launch contract. Install the paired Adapter and
Plugin candidate source together; do not publish either as a standalone
Core modification or a performance qualification.

## Feature delivery

Use model branch `port/deepseek-v4-0731-mixed-w4a8-v033` in both user forks.
The first Plugin feature supplies DeepEP auto/Graph transport, documented in
`dsv4-deepep-auto-v033.md`. The second adds mixed checkpoint policy, unchanged
HIPC-domain scales, real Core loaders, dense allowlisting, model activation
and owned probabilistic DSpark draft scope. Each includes its tests and Skill
update; keep both feature commits in one model PR rather than separate PRs.
The paired Adapter supplies explicit communication registration and gfx938 C4
delegation. Neither repository alone is a qualified replacement for the pair.

Source bases are Plugin `9ff7c4f6b2140e0c97cec7c578aec6b849afd9c8`, Adapter
`d83d04a7acae9f640575aa5546894620dc2366f8` and unchanged Core
`3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d`. Source-overlay qualification
reuses installed native libraries; it does not qualify a fresh native rebuild
or installed wheel. AI assistance was used for implementation and reporting.
Remote CI authorization/results and human review remain independent gates.

## Original launch contract

Use the project `test.sh` with its three-repository source overlay. Only the
local weight path, loopback host/port and served name are endpoint metadata.
The user contract is:

```bash
export NCCL_GRAPH_MIXING_SUPPORT=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
vllm serve hygon/DeepSeek-V4-Flash-0731-W4A8-INT4-Channel-Attn-W8A8-INT8-Channel \
  --trust-remote-code \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":2}' \
  --gpu-memory-utilization 0.85 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --tokenizer-mode deepseek_v4 \
  --attention-backend FLASHMLA_SPARSE \
  --all2all-backend deepep_auto \
  --moe-backend deep_gemm \
  --dtype bfloat16 \
  --kv-cache-dtype fp8_e4m3 \
  --block-size 256 \
  --enable-prefix-caching \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}' \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v4 \
  --reasoning-parser deepseek_v4 \
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"","reasoning_end_str":""}' \
  --default-chat-template-kwargs '{"reasoning_effort":"low"}' \
  --no-async-scheduling \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 64 \
  --max-model-len -1
```
