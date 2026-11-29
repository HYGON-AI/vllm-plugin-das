# vLLM 0.28.1 Qwen3.6 FP8 paged-attention validation

Initial validation: 2026-11-28; updated 2026-11-29. Hardware: one BW1100 / gfx938 HCU (147440 MiB).

## Scope and failures reproduced

The unmodified container fails Qwen3.6-27B startup with
`RuntimeError: PA tensors must be contiguous`.

The initial PR 553 commit (`3e470d75`) fixes single-token decode but still
fails during MTP initialization. Extending the contiguous adaptation to
uniform multi-token verification exposes another vendor restriction:
`PA K/V cache exceeds kernel indexing limits for this kernel path` when
virtual pages span the full allocated cache.

A contiguous-control experiment also reproduces the D256/KV4 E4M3
non-unit-descale numerical failure documented in PR 551. The control and
remapped PA outputs are byte-identical: page remapping is not the cause.

## Follow-up implementation

- Mirror the native 64-token PA admission for both decode and uniform MTP.
- Keep the zero-copy virtual page remapping for qualified native PA shapes.
- Fold scalar K descales into the small query tensor and V descales into
  the output. Dequantize FP8 queries to BF16 and clear native descales to
  prevent ignored scales or future double application.
- For D256/KV4 E4M3 and output-only oversized/non-integral virtual page
  spans, use Core's stride-aware unified-attention kernel with FP8-per-tensor
  KV quantization. Oversized/non-integral paged LSE calls instead gather one
  active context at a time and call the native B16 varlen LSE implementation.
  Preserve scalar descales, output aliases and device metadata; neither path
  copies or dequantizes the whole allocated KV cache.
- Preserve the existing B16 strided-prefix and softcap fallbacks from the
  updated `v0.28.1-dev` base.

This is a correctness/compatibility fallback, not a throughput optimization
claim. It follows PR 551's geometry qualification and small-tensor scale
adaptation. Output-only fallbacks use the Core stride-aware kernel; paged
LSE consumers use a bounded gathered-KV composition on this 0.28.1 runtime.

## Runtime

- Python 3.12.12; Torch 2.11.0; HIP 7.2.26365.
- vLLM `0.28.1+dtk2610.torch2110.2610191943.g29071f`.
- Plugin wheel baseline `0.28.1rc1.dev491+dtk2610.torch2110.2611272111.gf78980`.
- FlashAttention `2.8.4+dtk2610.torch2110.2611272153.gece162`.
- The changed Python attention file is overlaid onto the existing wheel;
  no native extension or model-weight rebuild is involved.

## Reproduction command

Set `HIP_VISIBLE_DEVICES` to an idle physical HCU and use the local model path.
The validation server binds loopback on port 18553; the model/cache/parallelism
parameters below are unchanged from the reported failure.

```bash
export HIP_VISIBLE_DEVICES=1
export VLLM_KV_CACHE_LAYOUT=HND
vllm serve /model/Qwen3.6-27B \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --attention-backend FLASH_ATTN \
  --kv-cache-dtype fp8_e4m3 \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --prefix-match-unit 64 \
  --enable-mamba-fine-grained-prefix-cache \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 64 \
  --host 127.0.0.1 --port 18553
```

## Regression commands

```bash
VLLM_PLUGINS=__disabled__ python -m pytest \
  tests/runtime_patch/test_flash_attention_and_pp.py -q

VLLM_PLUGINS=hcu HIP_VISIBLE_DEVICES=1 python -m pytest \
  tests/kernels/test_flash_pa_contiguous.py -q
```

The hardware tests use random nonzero fused HND pages, shuffled page IDs,
non-unit Q/K/V descales, BF16 and FP8 queries, noncontiguous output, and an
independent FP32 attention oracle. Graph replay changes queries, lengths and
page IDs after capture. D128 tests exercise native decode/MTP; D256 tests
exercise decode, MTP and prefill. Oracle tolerance is atol=0.003, rtol=0.04.

## Validation limits

- This is a smoke/regression qualification, not a model-accuracy benchmark.
- Text requests are checked; image/video requests are not qualified here.
- Configured maximum length and batch size are retained, but 262144-token
  requests and sustained 64-way concurrency are not stress-tested.
- D256/KV4 E4M3 uses an output-only kernel. Cascade attention is disabled
  for this geometry at both selector and metadata construction; ordinary
  prefix caching remains enabled. DCP is rejected during implementation and
  metadata-builder initialization with an actionable LSE capability error.
- D128/KV2 oversized-cache local-shard output/LSE numerics and CPU DCP
  routing are qualified below, not real distributed multi-rank DCP collectives.
  No qualification is claimed for attention probabilities, dropout,
  per-sequence/per-head non-scalar descales, or other HCU architectures.

## Recorded results before the LSE-routing correction (e04c502c)

- CPU runtime contracts: **329 passed, 14 warnings** (9.00 s).
- Real HCU numerical / changed-input Graph replay: **10 passed** (26.60 s).
- A separate 16-case native/control experiment covers D128/D256, Q lengths
  1/4, BF16/FP8 queries and unit/non-unit scalar descales. Both dense-control
  equivalence and FP32-reference checks pass after scalar adaptation.
- Full model startup and CUDA Graph capture complete with the original
  TP1, HND, E4M3 KV, MTP3, prefix/mamba-cache and batch-token settings.
- **15 HTTP chat requests pass**: basic arithmetic, 256-token decode, three
  repeated long-prefix requests, eight concurrent shared-prefix requests,
  reasoning parsing and automatic function/tool-call parsing.
- Final metrics record 741 draft tokens, 669 accepted tokens and 23040
  prefix-cache hits. These are smoke-test counters, not benchmark results.
- Validated Python attention-file SHA256:
  `0900a475b8c9ad45dfdeb02b29b0193fca8a0d3f905522739c3d3ac062880f99`.

The initial 256-token reasoning budget truncated the model before its final
answer; the completed parser check uses a 1024-token budget. This was a test
budget issue, not an engine failure. A D128 long-prefill probe with deliberately
noncontiguous output still hits the unchanged vendor varlen rejection; that
non-PA geometry is not claimed by this qualification.

## LSE-routing correction after review of e04c502c

The review identified a real routing regression: the normal cascade heuristic
accepts eight requests with query length four, 24 Q heads / four KV heads and
a 256-token shared prefix. Both shared-prefix and suffix calls require LSE,
but the D256/KV4 E4M3 stride-aware kernel only returns attention output. The
previous HTTP concurrency test did not force this metadata shape and did not
qualify cascade attention.

The correction shares the E4M3 geometry predicate between dispatch and
capability selection. The metadata builder declines cascade optimization and
also clears an explicitly supplied common prefix before building metadata.
Full sequence lengths and block tables remain unchanged, so the ordinary
causal path still attends to the cached prefix. The implementation advertises
no decode-LSE capability for this geometry. DCP size greater than one is
rejected during initialization, using either configured topology or the
initialized group, rather than failing in kernel dispatch. E5M2, B16, D128
and other KV-head geometries retain their existing admission. This is not an
LSE implementation and does not re-enable the numerically unqualified native
D256/KV4 E4M3 kernel.

Review-specific validation on 10.16.1.30 / zb_028_faban_torch_1129 / HCU1:

- Original e04c502c with the new routing tests: **11 failed, 20 passed**.
  Failures reproduce missing cascade/DCP admission; no hardware-numerical
  conclusion is drawn from those CPU tests.
- Corrected runtime contracts, E4M3 dtype tests and CI-selector contracts:
  **494 passed, 14 warnings**. This includes both positional/keyword cascade
  selection, direct metadata construction, DCP a2a/ag_rs admission, configured
  DCP before group initialization, initialized DCP without a config, and
  unaffected-geometry controls.
- Real-HCU FP32-oracle and changed-input Graph replay: **18 passed**.
  Eight new cases use the exact eight-request / Q4 / prefix256 geometry,
  HND and NHD layouts, 64- and 128-token pages, BF16 and FP8 queries,
  non-unit scales, actual metadata construction and implementation forward,
  and noncontiguous output. Replay changes queries, page IDs and lengths.
- The corrected revision again completes full Qwen3.6-27B startup and Graph
  capture with the original TP1 / HND / E4M3 / MTP3 / prefix-mamba-cache /
  16384 batched tokens / 64 sequences configuration. All **15 HTTP requests**
  pass again (chat, long decode, repeated prefixes, eight concurrent requests,
  reasoning parser and automatic tool calls). These are service smoke checks;
  the exact cascade-admission shape is covered by the dedicated tests above.
- Validated installed source SHA256:
  - fa_utils.py: `ce17c7e5e3552f2d3c0d28ae271f425f4a3c3bd8361a46339bb77f45ae5aece0`
  - flash_attn.py: `877f0de6124ffae06fb8e4a43f65fed3b3aec452da7f0f1faa76ab8b203e54f9`
- The previously failing HCU CI run 46150726304 reported an unregistered
  hardware test file. The file is now registered in the gfx938 accuracy lane;
  local CI registry/selector contracts pass. This does not claim a successful
  complete remote CI run.

The first expanded local CI-selector invocation encountered CRLF in unchanged
Bash scripts transferred from the Windows checkout (six failures). Converting
only the remote snapshot's shell scripts to LF, matching Git contents, yielded
the passing 494-test result; repository Bash scripts were not changed.

## Oversized-cache LSE and CPU-only CI correction (2026-11-29)

Two further review findings against `1bd80fed` are reproduced and corrected:

1. D128/KV2 paged DCP/LSE calls above the native signed-32-bit address span
   still reached the output-only Core fallback. The fix checks physical K/V
   spans before the short-query admission heuristic, including shared-prefix
   Q32 and 128-token pages. LSE consumers gather/dequantize only one context
   at a time, with 64-bit page indices, and use native B16 varlen to produce
   both output and natural-log LSE. Full allocated caches stay quantized.
   Non-integral page-stride LSE fallback uses the same implementation.
2. `schedule()` resolved the FP8 native dtype even with AOT scheduling off,
   triggering a CUDA device query on CPU-only CI. Dtype resolution is now
   inside the AOT-enabled branch. CPU metadata tests explicitly forbid
   `torch.cuda.get_device_properties` and run with all HCU devices hidden.

The existing D256/KV4 E4M3 cascade/DCP restrictions remain unchanged. This
revision does not re-enable its numerically unqualified native geometry.

### Regression evidence

Environment: 10.16.1.30 (`nmz30`), `zb_028_faban_torch_1129`, HCU1 / gfx938.
Source snapshot and raw logs: `/tmp/mr553-review2-20261129`.

- Previous `1bd80fed` backend + current route tests: **9 failed, 7 passed**
  (8.20 s). Four failures reproduce the forbidden CUDA device query; the
  remaining five reproduce the oversized DCP/LSE output-only route or an
  unadapted vendor route. Low-span/unaffected controls pass. New-helper
  monkeypatches use `raising=False`, so these are route failures, not missing
  symbol failures. No baseline GPU-numerical claim is made by these probes.
- Corrected runtime, dtype and CI-selector suites with
  `HIP_VISIBLE_DEVICES=''` and CUDA/ROCR overrides unset:
  **519 passed, 14 warnings** (11.19 s).
- Corrected hardware suite: **66 passed, 14 warnings** (29.79 s), including
  48 actual >2-GiB D128/KV2 cases: HND/NHD, page64/128, Q1/Q4/Q32,
  causal/noncausal, BF16/FP8 Q, non-unit scalar descales, physical page IDs
  above 65535, invalid unused table entries and noncontiguous caller output.
  Independent FP32 references verify output and LSE. Graph replay changes
  Q, page IDs and lengths, including empty-to-nonempty local context.
- The first expanded hardware run exposed the native empty-context `+inf`
  LSE sentinel. The helper now normalizes fully masked rows to output zero
  and LSE `-inf`, so empty DCP shards contribute zero mass when merged.
  The failing log is retained as `hcu-empty-sentinel-failure.log`; the
  corrected 34-case intermediate and final 66-case runs both pass.
- An additional native hardware probe checks all-empty `max_k=0` and causal
  Q4/K1 and Q4/K3: zero outputs and the expected `-inf` fully masked LSE /
  finite visible-row LSE are observed (`empty-edge-probe.log`).

Reproduction from the source snapshot:

```bash
env -u CUDA_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES \
  HIP_VISIBLE_DEVICES= VLLM_PLUGINS=__disabled__ PYTHONPATH=$PWD \
  python -m pytest tests/runtime_patch/test_flash_attention_and_pp.py \
    tests/runtime_patch/test_flash_attention_e4m3_dtype.py \
    tests/patch/test_hcu_ci_selector.py -q

VLLM_PLUGINS=hcu HIP_VISIBLE_DEVICES=1 PYTHONPATH=$PWD \
  python -m pytest tests/kernels/test_flash_pa_contiguous.py -q
```

Scratch KV storage is O(one maximum context), not O(allocated cache) or
O(batch times maximum context). It introduces per-context gather/dequantize
and native launches; no throughput improvement is claimed. Multi-rank DCP
collectives, arbitrary per-head scales and maximum-length stress remain
outside this qualification. The former head's remote HCU CI run 46154746896
failed on the four CPU device-query cases; the local passing suites do not
by themselves establish a passing complete remote CI run for the new head.

### Original-config service rerun

Both backend files were overlaid into the installed wheel after backing up
`1bd80fed`. The final revision again completes full Qwen3.6-27B loading and
Graph capture with the original TP1/HND/E4M3/MTP3/prefix/mamba configuration,
16384 batched tokens and 64 sequences. The local model path is
`/llm-models/qwen3.6/Qwen3.6-27B`; this run binds `127.0.0.1:18555`.
All **15 HTTP chat checks pass**: arithmetic, long decode, repeated long
prefixes, eight concurrent requests, reasoning and automatic tool parsing.
Final smoke counters are 741 draft tokens, 669 accepted tokens and 23040
prefix-cache hits; these are not benchmark results or multi-rank DCP tests.

Validated installed file SHA256 (identical to the source snapshot):

- `fa_utils.py`: `168f5e13fcc8dc634aac8bf507771417cfaa74a677446e15b468b59a76737fe1`
- `flash_attn.py`: `37c6907e67485062c8d833cbfe8e92763836464872a23d2953867649ddb1cae4`

The owned server group was stopped after validation and HCU1 returned to 0%
VRAM. The raw log retains the output handler's `EngineDeadError` emitted
*during intentional SIGTERM teardown*, after all HTTP checks completed;
there is no such error during startup or request validation. No unrelated
service or process was stopped. Patched installed files and their backups
remain in the requested container for further verification.

## Subsequent accuracy CI result

The complete `0de15e56` accuracy jobs subsequently failed: gfx938 reports
the DSpark noncausal vendor-reference discrepancy and two native masked
FP8 DeepGEMM numerical failures; gfx936 reports the DSpark discrepancy.
All 66 PR553 PA regressions pass on gfx938. A same-environment run of the
original target base reproduces all three failures. See
`v0281-ci-dspark-deepgemm.md` for the corrected independent DSpark oracle,
strict replay validation and the still-unresolved native DeepGEMM failures.
This does not claim a green complete CI.
