# Qwen4 CT W4A8 decode trace and opt-in fusion (2026-12-11)

The GPTQ compressed-tensors model already ran native packed INT4 experts, but its dense INT8, shared-expert, HC and router selectors excluded the CT quantization class. The W4A8 block selector also required the exact SlimQuant expert type. The initial steady BS1 trace retained 3,024 generic `scaled_mm_kernel` calls (16.73% of kernel time), alongside separate projection, activation, routing and quantization work.

The plugin now admits its exact `Qwen4CTW4A8Config` and `Qwen4CTPackedAiterExperts` when `HCU_QWEN4_CT_DECODE_FUSION=1`. This flag defaults to 0 and provides rollback. Existing shape, dtype, stride, hardware, parallelism and router guards continue to apply. Other CT formats retain their existing dispatch. The measured runtime enables 123 dense INT8 layers, 41 shared experts, 82 HC mixers and 41 packed W4A8 blocks, including the draft block.

CT shared-up epilogues preserve the native CT order `(float(int_acc) * token_scale) * channel_scale`. SlimQuant retains its previous combined-scale epilogue. The small-M CT shared-up path selects an integer MFMA kernel instead of the hipBLASLt combined-scale path. The fused CT shared-up kernel also disables floating-point contraction. These changes do not requantize model weights or prune the draft vocabulary.

W4A8 custom-op registry keys use stable layer names with duplicate-owner rejection. Object addresses from the previous key scheme were present literally in cached target and draft AOT graphs. A second process directly reloads both target and draft AOT compilations from the existing cache, passes the runtime audit and chat generation, and completes an 8192-input/64-output decode smoke. Restart evidence is recorded separately in the experiment directory.

## Environment and methodology

- Branch: `proj_033_qwen4_35B_A3B_FP8_W4A8`, parent `4029117b75914b3ce5a34f89991426f960872beb`.
- Model: `/model_fast/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors`.
- Host/container: nmz30 / `lwc-qwen4w4a8-test-2610`; physical GPU0 (BW1100/gfx938), TP1.
- Container-native vLLM 0.33. Its 2,993 Python files retain their accepted fingerprints. Only plugin source was changed; the private native library and HumanEval runner also retain accepted SHA256 values.
- Context 16384, MTP2, full 248320 draft vocabulary, BF16 target head, private INT8 draft head, GPU PLE, FP8 main and indexer KV.
- `max_num_seqs=128`, `max_num_batched_tokens=2048`, memory utilization 0.90; prefix caching disabled. Natural model acceptance; no synthetic acceptance or constant KV.
- Official serving benchmark: fixed 8192 input / 1024 output, random text, temperature 0, seed 42, ignore EOS. No profiler during benchmark measurement. Exact commands and per-request lengths are retained.
- C1 and C4 each use 8 measured requests for comparison. A separate C1 confirmation uses 16 requests; its request count differs and it is not presented as the identical request set.
- Trace requests use fixed token-ID prompts and are separate from the text benchmark. Capture starts only after repeated running=C / waiting=0 samples and at least 32 streamed chunks per request. Worker RPC delays 2 iterations and records 24 steady iterations. Raw trace files are unchanged; graph execution stays enabled.

## Performance

| Version | Concurrency | Requests | Aggregate output TPS | Mean TPOT ms | Decode TPS (1000/TPOT) | Acceptance length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 1 | 8 | 144.316 | 5.689270 | 175.769 | 2.608087 |
| Baseline | 4 | 8 | 302.260 | 9.412473 | 106.242 | 2.691196 |
| Prototype | 1 | 8 | 192.318 | 3.950239 | 253.149 | 2.575519 |
| Prototype | 4 | 8 | 315.937 | 9.532835 | 104.901 | 2.650809 |
| Prototype | 1 | 16 | 197.844 | 3.814484 | 262.159 | 2.645083 |
| Canonical CT scales | 1 | 8 | 185.237 | 4.113930 | 243.077 | 2.678221 |
| Canonical CT scales | 4 | 8 | 295.879 | 9.791487 | 102.130 | 2.488457 |
| Canonical CT scales | 1 | 16 | 186.517 | 4.115252 | 242.998 | 2.474471 |

The equal-count C1 comparison improves decode TPS by 38.29%. Aggregate output TPS includes prefill and draining and is reported separately. This is a focused C1/C4 optimization check, not a replacement for the earlier complete 1–128 concurrency sweep. A 300 TPS result has not been established.

## Accuracy and numerical checks

- Accepted baseline: 159/164, pass@1 96.95%, thinking enabled, context 16384; all responses stopped without truncation.
- Prototype: 157/164, pass@1 95.73%. HumanEval/130 and /148 reached the context limit. All prototype responses and evaluator outcomes remain archived.
- Final canonical-scale run: **159/164, pass@1 96.95%**. Thinking present in 164/164 responses; finish reasons: `{"stop": 164}`. Context bound, temperature, seed, task set, extraction and evaluator are unchanged; one completion per task, no resampling or score normalization.

The optimized run matches or exceeds the accepted 159/164 count in this single run. One 164-task run cannot prove distributional equivalence. The CT scale-order difference was a concrete integration issue; it has not been established as the cause of the prototype's changed answers or truncations.

Real checkpoint checks exercise 48 dense configurations with four input states, 48 HC states, 64 router configurations with exact expert IDs, four private-head batch shapes with four states and bit-exact INT8 reference results, and 96 MoE states across target layers 0/19/39 and MTP, including padding, NaNs and renormalization. Shared-up M=1–4 now matches the original CT path elementwise for all tested states. Full MoE blocks are bit-exact in 94/96 states; worst relative L2 is 5.70286647e-05, worst normalized maximum error is 0.000381097547. These finite numerical checks do not establish universal bit-exactness. Dense and HC tolerances and all per-case errors are retained.

Eight modified plugin Python files also pass AST parsing, Ruff F821 and Git whitespace checks. GPU0 was released after serving and calibration; the release record reports 3 MiB allocated and 0% GPU use.

## Trace findings

| Version | Concurrency | GPU kernels | Active kernel streams | Sum of kernel times ms | GPU span ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 1 | 39960 | 1 | 444.413 | 452.009 |
| baseline | 4 | 42432 | 1 | 493.358 | 500.175 |
| candidate | 1 | 25008 | 1 | 252.018 | 259.122 |
| candidate | 4 | 41304 | 1 | 479.421 | 486.098 |
| final | 1 | 25008 | 1 | 255.068 | 262.299 |
| final | 4 | 41304 | 1 | 493.144 | 499.931 |

Each row covers 24 profiled worker iterations. Kernel-time sum and GPU span are profiler observations, not unprofiled serving TPOT. The raw `(pid, stream)` inventory and execute annotations verify coverage. A smaller stream count was not a capture target.

Final BS1 kernel ranking:

| Kernel (prefix) | Calls | Mean us | Share of kernel-time sum |
| --- | ---: | ---: | ---: |
| `void MOE_W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_PREFILL_UP_GEMM1N256<__hip_bfloat16, char, 4, 16, 128, 64,` | 984 | 20.387 | 7.87% |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 288 | 61.975 | 7.00% |
| `qkv_int8_splitk` | 984 | 17.171 | 6.62% |
| `Cijk_Alik_Bljk_BBH_MT16x16x128_SE_AMAS3_BW_DTL0_BL1_DRB16_ALT_KME0_DRMT_NMZ0_ETSP_EPS0_FL0_GRVW2_GSU` | 984 | 16.799 | 6.48% |
| `hc_up_mix_tiled` | 2016 | 6.828 | 5.40% |
| `_pair_quant_down_gate` | 984 | 13.895 | 5.36% |
| `hc_down_mfma` | 1968 | 6.902 | 5.33% |
| `void MOE_W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_PREFILL_DOWN<__hip_bfloat16, char, 4, 16, 128, 64, 16, 32,` | 984 | 13.389 | 5.17% |
| `packed_dense` | 96 | 134.196 | 5.05% |
| `_gdn_mtp_update_kernel` | 720 | 15.271 | 4.31% |
| `_hc_combine_norm_kernel` | 1992 | 5.421 | 4.23% |
| `hc_down_finish` | 1968 | 5.482 | 4.23% |

A separate validated CUDA-graph streaming microbenchmark on physical GPU0 measured up to 2.039 TB/s of effective read payload bandwidth. This is payload bytes divided by event time, not an HBM hardware-counter utilization measurement. It does not establish the model's HBM utilization, account for cache reuse, or identify every short kernel as bandwidth-bound. The older prototype calibration contains a stale physical-GPU label; use the independently recorded GPU0 run for comparison.

`packed_dense` combines multiple shapes in the ranking. The BS1 trace contains 48 long calls immediately followed by argmax in the same graph-launch correlation, plus 48 short dense calls. Graph order, the audited full-vocabulary head and source dispatch identify the long calls as the private INT8 draft head by inference; this profiler does not expose kernel argument shapes. The long calls average 257.895 us. Reading the 248320 × 2048 INT8 weight once is 508,559,360 bytes, giving approximately 1.972 TB/s of inferred weight payload/time. This is close to the streaming calibration and suggests limited head speedup from tiling alone, while the shorter fused operations remain useful targets. It is not a hardware DRAM-utilization measurement and excludes cache, scale/output traffic and profiler effects.

The initial dispatch omission was the clearest optimization opportunity. After fixing it, remaining work is distributed across packed INT4 expert GEMMs, HC projection/mix, sparse attention, dense INT8 MFMA and the full-vocabulary head. BF16 rocBLAS calls have several roles and must not all be attributed to HC. In C4 the generic dense INT8 kernel is still a leading cost: current tiny-batch paths admit at most four rows, while MTP verification can present larger batches. Extending those paths needs separate numerical and performance qualification. HC projection tiling and INT4 expert launch/weight-reuse analysis are additional candidates; the current evidence does not establish hardware bandwidth saturation.

## Reproduction and evidence

The full experiment is `/pod/workspace/qwen4/experiments/w4a8-opt-20261211-trace01`, with `canonical/` for the final serving run and `qualification-canonical/` for component checks. `candidate/` retains the prototype, and `final/` retains the superseded stable-key experiment before canonical scaling. Exact launch environment, commands, runtime audits, requests, responses, evaluator output, metrics barriers, profiler RPCs, source manifests, logs and original `.pt.trace.json.gz` files remain available.

Local archive: `D:\archive\qwen4\w4a8\2026-12-11\optimization-trace01`. The earlier accepted archive at the date root is preserved. The new archive includes checksums and source snapshots for every measured variant, the final report and commit bundle. GPU release and final repository synchronization records identify the final state; historical manifests remain unchanged.
