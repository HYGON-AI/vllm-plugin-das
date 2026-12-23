# Qwen4 W4A8 `pcg_agent80` IFB — cc3 cudagraph capture profile handoff (2026-12-23)

> Status: **best known configuration so far, SLA not yet met**. This commit adds
> only the verified launch script and the handoff record; it does **not** change
> plugin runtime code. Runtime source remains at commit `4228bcd4`
> (`w4a8/ops-port-20261222`).

## Environment

- Old image: `42.228.13.241:5000/hcu/base_env/vllm:0.33.0-ubuntu22.04-dtk2610-py3.12-sf_b090-20261220-2203`
- Container: `qwen4-w4a8-pr815-20261220`; our W4A8 snapshot `/pod/workspace/qwen4/codes/vllm-plugin-das-682-ops3`, entry_points = W4A8 26 lines + `das_hcu_gdn_aiter` + `das_hcu_qwen4_optional_kernels`; 7 self-built `.so` libraries under `/root/.local/lib/vllm-hcu`.
- Only **GPU4/5/6** are used for the scheduled experiments at handoff time; GPU7 must not be used. The current best service (cc3) is on **GPU5 / port 38251**.
- Launch script: `scripts/qwen4_w4a8_ifb_cc3_fixed557.sh` (copy of the script actually run; GPU5/port38251).

## What this configuration changes

Starting from yesterday's `s5_final` (HDK CK + QSA top512 + qsa_gate + skinny + fast_qsa + HC BoltOPs, `fast_metadata=0`, `PLE=0`, `MTP=0`, GDN=hcu-ck), **only** a `--compilation-config` is added:

```json
{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE",
 "cudagraph_capture_sizes":[
   4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128,132,136,140,144,148,152,156,160,164,168,172,176,180,184,188,192,196,200,204,208,212,216,220,224,228,232,236,240,244,248,252,256,320,384,512,640,768,896,1024,1280,1536,1792,2048,
   2176,2304,2432,2560,2688,2816,2944,3072,3200,3328,3456,3584,3712,3840,3968,4096,4224,4352,4480,4608,4736,4864,4992,5120,5248,5376,5504,5632,5760,5888,6016,6144,6272,6400,6528,6656,6784,6912,7040,7168,7296,7424,7552,7680,7808,7936,8064,8192],
 "max_cudagraph_capture_size":8192}
```

i.e. the user-provided 75 sizes (4..2048) plus `range(2176, 8193, 128)` = 123 capture sizes. `enforce_eager=False`; vLLM default was `FULL_AND_PIECEWISE` with capture sizes only up to 512. vLLM pads runtime `num_tokens` upward to the next capture size; the benchmark's prefill `execute_total` reached 7144, so most prefill steps missed the default graph and ran eager.

## Root cause / evidence (trace)

- **Before capture (Codex trace)**: `prefill` steps had ~2499 kernels / ~2257 gap segments / ~6442 HIP launches per step; big prefill `wall 409.4ms / kernel union 334.4ms / gap 75.0ms`; tiny prefill `wall 156.3ms / kernel 38.3ms / gap 118.1ms`; decode `gap 0.7ms` (graph replay). The tail was dominated by prefill host-dispatch bubbles.
- **After cc3 capture (new 16-request/INF trace, 25.12s)**: 289 execs.
  - decode 241 steps: wall 28.8ms, kernel 28.1ms, gap **0.6ms**.
  - big prefill 42 steps: wall 354.9ms, kernel **341.2ms**, gap **13.8ms** (gap −82% vs 75.0ms).
  - tiny prefill 6 steps: wall 136.6ms, kernel 37.9ms, gap **98.8ms** (still host/launch bound; ~1176 eager launches/step).
  - total residual gap ~1.33s / 25.12s (5.3%).
- **Conclusion**: capture removed most big-prefill host bubbles; remaining TPOT tail is predominantly **prefill GPU kernel total (~341ms/step)**; only tiny prefill remains host bound. Single kernel is not dominant: top prefill kernel families are sparse GQA attention 2.96s (~20% of prefill kernel time), GDN CK family ~1.54s (~11%), HC up/combine ~1.45s (~10%), MoE W4A8 prefill up/down ~1.39s (~10%).

## Fixed557 clean results (`agent80.jsonl`, 80 prompts, rate0.6, seed0, ignore_eos/max_new=557, clear_cache)

| Profile | TTFT mean | TPOT mean | TPOT P95 | TPOT P99 | avg latency | P95/P99 latency | rps | token/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s5_final baseline (default capture≤512) | 1.574 | 24.10 | 45.12 | 51.51 | 14.972 | 27.376/29.271 | 0.57357 | 19,589 |
| + capture 4..2048 (75 sizes) | 1.466 | 20.25 | 34.43 | 40.73 | 12.725 | 22.903/24.544 | 0.57457 | 19,623 |
| + exact >2048 totals (101 sizes, max8192) | 1.384 | 18.39 | 32.33 | 38.77 | 11.609 | 19.430/22.628 | 0.57672 | 19,697 |
| **cc3 r1 (123 sizes, max8192)** | **1.385** | **17.98** | **32.64** | **37.29** | **11.379** | 20.126/22.236 | **0.57651** | **19,690** |
| cc3 r2 (repeat) | 1.376 | 18.99 | 34.97 | 37.98 | 11.934 | 21.479/22.687 | 0.57488 | 19,634 |

- ITL P95: 0.2927→0.155–0.172s; ITL P99 remains ~0.498s.
- Reference W8A8: TTFT 0.735s, TPOT mean 13.21 / P95 20.34 / P99 23.80ms, avg latency 8.622s. **SLA target is not met yet** (TPOT tail still ~1.6x reference); throughput and full-request latency tail already beat the reference.

## A/B rejections (all on top of cc3 unless noted)

| Variant | Result | Decision |
|---|---|---|
| GDN `hcu-aiter` (instead of CK) | TTFT1.391 / TPOT18.61 / P95 35.82 / P99 41.13 / avg11.738 | reject; keep **GDN CK (hcu-ck)** |
| `HCU_QWEN4_GFX936_QSA_FLASH_ATTN=0` (Triton QSA) | TTFT1.775 / TPOT24.29 / P95 44.78 / P99 52.77 / avg15.28 | reject; keep **flash sparse (=1)** |
| `HCU_QWEN4_GFX936_HC_PREFILL=0` | TTFT1.366 / TPOT18.00 / P95 32.14 / P99 39.11 / avg11.373 | tie/no clear gain; keep default HC prefill on |
| `--max-num-batched-tokens 4288` | TPOT20.77 / P95 39.98 / P99 45.28; ITL P99 0.213s (improved only) | reject |
| `--long-prefill-token-threshold 2144` | TTFT11.17s / TPOT69.44 / avg49.78s | reject |
| new image `20261222-2224` with our branch | baseline TTFT2.537 / TPOT49.77 / P95 88.90 / P99 91.39 (FA261221 also slow 3.204/52.01/83.1/91.0); new package versions regress this branch | switched back to old image per user |
| PR #713/#720/#736 | #713 is v0.28.1-dev; #720/736 require `speculative_config is None` and non-fp8 KV (plus gather only), while we run DMTp3 + fp8_e4m3 KV + QSA sparse flat-token path; not eligible and not present in old/new image plugin | no port; no expected gain |

## Artifacts

- Local archive: `D:\archive\qwen4\businessbench\pcg_agent80\compilecfg_20261223\` (raw perf/client for all runs, `traces_20261223_cc3_trace/`, `scripts/`).
- Detailed report: `D:\archive\qwen4\businessbench\pcg_agent80\analysis_20261223_compilecfg_breakthrough.md`; handoff: `...\交接_20261222_w4a8_newimg_ops.md` §12–§13.
- Codex unverified working-tree changes (not in this commit, not deployed): backed up under `compilecfg_20261223/codex_working_tree_20261223/`; working tree was restored to clean `4228bcd4` before this commit.

## Next steps / validation boundary

1. Kernel-level work on the top prefill families (QSA sparse attention, GDN CK, HC, MoE W4A8 prefill GEMM); generic config toggles are exhausted by the A/Bs above.
2. Optional generic knobs not yet tested: larger `max_num_batched_tokens` with extended capture max, DMTp step-token/spec knobs, MoE prefill kernel/config changes.
3. This validation is fixed557 clean only; natural EOS and accuracy/numeric regression for the capture-size change have **not** been evaluated yet. Capture is GPU graph replay of the same kernels and should be numerically identical, but accuracy/natural-EOS runs remain required before release.
