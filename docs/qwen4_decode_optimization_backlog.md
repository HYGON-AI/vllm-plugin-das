# Latest closeout — GPU2, 2026-12-08

This batch is complete; see [the detailed closeout](qwen4_bs1_closeout_20261208.md).
Original container vLLM0.33, W8A8, native learned MTP2, full248320 draft vocabulary,
BS1 official random8192/1024 n40, FULL decode graphs. No periodic speculation.
QSA derived operands are retained as an opt-in allocator-owned cache (default0).
ABBA:273.219617 baseline vs288.165280 candidate decode TPS (+5.4702%).
Independent cleaned-source cold start:274.754646 TPS. Candidate three-round
pooled120:283.551938 TPS; observed274.75–291.45, not stable290.
Smoke10/10; fullHumanEval155/164 (gate155). Current GPU2 counters and a new trace
are complete; the trace has23040 kernels and72 graph launches. Goal500 is unmet.
Five MoE compiler-scheduler variants regressed. Draft-head greedy fusion saves
only4.905us in a component graph and is not integrated. HC finish already issues
all16 independent loads before its first VMEM wait. Existing closed candidates
remain closed. All tools and raw artifacts stay outside this repository.

Older sections below are historical snapshots and do not describe the current
GPU allocation, service pointer or acceptance score.

---

# Current acceptance contract — resumed GPU0, 2026-12-07

The user has made the official `vllm bench serve` standard authoritative: random dataset, BS1, 40 prompts, fixed8192 input/1024 output, random-range-ratio0.0, temperature0, ignoreEOS, seed42, two warmups. Use `1000/official mean_tpot_ms` for decode output TPS excluding TTFT. Native benchmark output throughput includes prefill duration; total token throughput also counts input tokens.

Previous official reference: **252.014419460 decode token/s**, meanTPOT3.968026917ms, all40 requests retained. Native wall-time output throughput187.297963805 token/s is separate. The custom constructed repository-text workload257.2499TPS and the accessible SPEED qualitative subset176.2227TPS are distinct measurements and do not replace this acceptance contract. Older uses of "real prompts/requests" below describe constructed API workloads, not production traces or a public natural-request benchmark.

User released GPU0 earlier and has now authorized resumption. Native learned MTP2 retained recipe is cold-starting/running on GPU0; inspect the live pointer and job status. GPU1/2/3 belong to other workloads. No periodic/synthetic speculation, only plugin implementation edits, HIP_GRAPH_ACCUMULATE_DISPATCH=0, shared-expert multistream disabled. Goal500 remains unmet.

BA scheduling candidate passed288 exact full-chain cases, but41.677020->41.601455us (~0.18%) is insufficient to promote. Candidate remains offline only. Current sequence: smoke10 -> official40 -> compact expert-layout read diagnosis -> separate official8K1K trace. No full HumanEval for this unchanged retained inference configuration.

Resumed job: `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/resume-official-mtp2-101747`.

---

Latest status 2026-12-07 07:41:12:500 NOT MET. Current restored40 puredecode256.374779122TPS /TPOT3.900539684ms,smoke10/10,nofreshfull164. Earlier same-recipe retained80=257.984127896TPS. Native index refresh closed;two fullMoE fusion mechanisms closed;exact greedy/inputmetadata components are unhooked composition candidates. Read last dated sections and live pointers.

# Qwen4 BS1 decode optimization backlog

Updated 2026-12-06 01:42:09. Goal **500 pure decode token/s: NOT MET**.
Latest quality-validated retained result **241.578064TPS,4.139449ms/token,fullHE158/164**.
Current retained job: route-quant-parallel-telemetry-retry-job.json; offline follow-up: bf16-wave-stream-job.json. Read the last dated sections for current status; historical snapshots below retain their original numbers.

## Measurement contract

- Physical GPU0, TP1/PP1/DP1, BS1. W8A8 slimquant checkpoint.
- Same20 real prompts, each8192 input/1024 generated tokens; formal comparisons use two rounds/40requests. Exclude prefill and first streamed chunk. Temperature0, ordinary learned native MTP; periodic speculation forbidden.
- NativeMTP2, target vocabulary head BF16, private draft INT8 head; BF16 parameter shared with draft. Async scheduling on; main KV FP8e4m3, indexer FP8.
- HIP_GRAPH_ACCUMULATE_DISPATCH=0; shared-expert multistream off. All implementation changes in plugin branch dev/qwen4-35ba3b-bs1-tpot.
- Candidate HE10 smoke; full164 after meaningful combined changes. Current retained configuration fullHE **158/164**, evidence `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/w8a8-qsa-m3-restored-173800/humaneval-164`. Current HC M3 combination has its own full158/164 result; this is not borrowed from older MTP3.

## Retained history

| Experiment | Pure decode TPS | TPOT ms |
|---|---:|---:|
| w8a8-draft-int8-head-134537 | 210.6736 | 4.7467 |
| w8a8-moe-joint-151343 | 215.7536 | 4.6349 |
| w8a8-quant-ba-155431 | 219.4894 | 4.5560 |
| w8a8-joint-down-tile32-160926 | 224.0101 | 4.4641 |
| w8a8-native-mtp2-164615 | 227.6862 | 4.3920 |
| w8a8-hc-m3-170701 | 232.8607 | 4.2944 |

Retained directory: `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/w8a8-hc-m3-170701`.
Active directory: `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/w8a8-native-mtp1-restored-181114`; state `restoration/startup; inspect health`, phase `n/a`. Active restoration directories may not contain pipeline-status.json; check health and service.json before drawing conclusions. Watcher period120s.

Current clean SSE interval 10.386391502007823ms, mean 2.4185826585495596tokens/chunk. This is client streaming time, not GPU-only latency.

## Current real trace hotspots

Trace `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/w8a8-hc-m3-170701/trace/real-code_dp0_pp0_tp0_pcp0_dcp0_ep0_rank0.1796462278239934497.pt.trace.json.gz`; rankings `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/w8a8-hc-m3-170701/operator-ranking-code/ranking.md` and prose equivalent. 1007 kernels/step; kernel duration sum 10.923273ms/step under profiling. Sum is not clean serving latency and may double count overlap.

| Kernel | Calls/step | Profile ms/step |
|---|---:|---:|
| joint_gate | 42 | 1.225663 |
| _qsa_sparse_paged_gqa_splitk_kernel | 12 | 0.727334 |
| joint_down | 41 | 0.720471 |
| qkv_int8_splitk | 41 | 0.684838 |
| Cijk_Alik_Bljk_BBH_MT16x16x128_SE_AMAS3_BW_DTL0_BL1_DRB16_ALT_KME0_DRMT_NMZ0_ETSP_EPS0_FL0_GRVW2_GSU1_ISA938_IU1_KME_GRCMn2_K1_KLA_LDL1_LRVW2_MAC_MMAC_BW1_MMAC_KM0_MMAC_KME1_NBWB1_NLCA1_NLCB1_OLDSR0_PGR2_PLR1_RK1_SU0_SUM0_SUS256_SVW4_TT2_2_TLM0_ULDSWM0_USFGRO0_USSB0_VAW1_VSn1_VW2_WG8_8_1_WGM1 | 41 | 0.667145 |
| hc_down_mfma | 82 | 0.618617 |
| hc_up_mix_tiled | 84 | 0.561968 |
| packed_dense | 3 | 0.532616 |
| _skinny_projection | 1 | 0.531472 |
| _gdn_mtp_update_kernel | 30 | 0.458876 |
| _hc_combine_norm_kernel | 83 | 0.446957 |
| hc_down_finish | 82 | 0.442184 |
| route_shared_gate | 42 | 0.393091 |
| Cijk_Alik_Bljk_BBH_MT32x32x4_SE_AMAS3_BW_DTL0_BL1_DRB16_ALT_KME0_DRMT_NMZ0_ETSP_EPS1_FL0_GRVW4_GSU1_ISA938_IU1_KME_GRCMn1_K1_KLA_LDL1_LRVW4_MAC_MMAC_BW1_MMAC_KM0_MMAC_KME1_NBWB1_NLCA1_NLCB1_OLDSR0_PGR1_PLR1_RK1_SU0_SUM0_SUS256_SVW4_TT4_4_TLM0_ULDSWM0_USFGRO0_USSB0_VAW2_VSn1_VW4_WG8_8_1_WGM1 | 43 | 0.261597 |
| _qsa_mqa_paged_kernel | 11 | 0.235295 |
| moe_pair_silu_quant | 42 | 0.225751 |

## Recent decisions

- HC M3 MFMA retained: existing M4 split16 path enabled forM3, six actual weight banks/144 tolerance checks, eighteen module/strided/graph/compile/fallback cases. 227.6862->232.8607TPS, +2.2726%; HE10/10 and full158/164. Opt-in HCU_QWEN4_HC_M3_MFMA=1.
- QSA M3 split32 rejected: actual trace QSA0.727334->0.523368ms/step, but formal two-round pure decode232.457744TPS versus232.860725 (-0.1731%). Clean SSE interval unchanged within observations. Keep split16; do not equate component gains to serving gains.
- QSA matching-layout counters: `qsa-m3-layout-counters-174258/interpretation.md`. q[3,16,256], stride[4096,256,1], index2051, K/V stride[25276416,1024,512,1], Voffset256; synthetic eight pages, GPU4, formalrows2/3. HBM97.092->143.890GB/s (3.6468%->5.4045% of tool2662.4GB/s); CU68.75%->68.23%; VALU28.65%->38.86%; compute-pass67->49us. These are independent probes, not live-service counters. Raw xprof kept. Older2050/head-plane probe is explicitly distinguished.
- NativeMTP1 initial two isolated services failed while allocating **CPU pinned** PLE table; no runtime TPS from those attempts. Disabling startup GPU reservation did not fix the pinned allocation. Root cause beyond allocation site is not established.
- NativeMTP1 primary GPU0 screening:208.465675TPS,20 fixed real requests, HE10/10, -10.4762% versus retained. Only one round: original trace-audit expected joint_down40 instead of41; draft prefill also hasM2, so correct count41. Both raw traces now validate; original failure preserved. `w8a8-native-mtp1-180008/screen-result.json`. Not a completed two-round formal result. MTP2 restoration launched automatically.
- MoE gate prepack: P4/8/16/32, two tensor orientations,32 configs×8 changing states exact. Initial best four-bank chain appeared~2% faster, nine-pair recheck M3 **65.970->68.795us**, slower4.28%; M1 negligible, M2/M4 slower. Needs~20GiB additional production copies; not integrated.
- HC M2 MFMA screen: six configs/six actual banks/four changing states, tolerance checks pass. Best full chain16.513->16.099us (~2.6%); no service claim or hook, since nativeMTP1 itself regressed.
- Lossless BF16 head compression: all65536 BF16 bit patterns and full real checkpoint roundtrip bit-exact; packed0.890GB versus original1.017GB. M3 outputs exact in tested configurations, but decomp+projection8-10ms versus~0.582ms. Vector-load/arithmetic-codebook revision also slower10-30ms. M1 tiny-value exact output check failed (max5.3e-23), so both probes terminated; not qualified replacements and not integrated. No precision tolerance loosened. Rejected due measured regression.
- Plain BF16 head prepack:12 configs?6 changing states exact, best620.640us versus588.790us, slower; no serving hook. NativeM3 original row-major tuning qualified18 configs?6 states, best589.010->579.920us (~9us saved per verification step); no serving deployment. BN256/two-stage requested69632B LDS over65536B limit, one final config not attempted; original resource failure retained.

## Current probes

| Probe | State | Best component comparison |
|---|---|---|
| moe-gate-prepack-175334 | complete | 65.420->64.062 us; x1.0212 |
| moe-gate-prepack-recheck-180818 | complete | 40.212->40.162 us; x1.0012 |
| head-lossless-180211 | failed | 582.290->8343.614 us; x0.0698 |
| head-lossless-vector-180644 | failed | 833.809->13991.886 us; x0.0596 |
| head-bf16-prepack-181648 | complete | 588.790->620.640 us; x0.9487 |
| head-bf16-m3-rowmajor-182000 | complete | 589.010->579.920 us; x1.0157 |
| hc-m2-mfma-component | complete | 16.513->16.099 us; x1.0258 |
| hc-norm-mfma-182711 | complete | 19.578->85.818 us; x0.2281 |
| hc-norm-mfma-split16-182952 | complete | 19.649->60.644 us; x0.3240 |

## Remaining directions, in priority order

1. Evaluate plain BF16 vocabulary-head weight layout using full248320×2048 real weight, same K128 arithmetic, graph replay with changing hidden states. A small extra~1GiB copy is feasible; retain only a controlled serving gain.
2. Revisit gate/QKV/output projection changes only with a new mechanism; ordinary BN/warp sweeps, grouped/hybrid MFMA, route-map reuse, INT32 dot4 accumulator chains, and gate prepack already failed. Baseline joint-gate same-shape counter HBM1513GB/s/56.83%, CU79.75%, VALU23.53%; compute peak fraction unquantified. These are earlierM4 probes, not M3 serving counters.
3. HC boundaries: down+finish+up and combine_norm total many launches. Last-CTA drain was exact over288 changing cases but9.57->9.59us; partial-up/tree fusion and two-stage/folded variants regressed. A new design must reduce repeated work/resources as well as launches.
4. Native MTP graph metadata: current vLLM already contains `_run_fused_multi_step_decode`/`_fused_multi_step_decode` and QSA common/indexer in-place update support. This is source evidence, not proof of selected runtime branch. Plugin read-only runtime audit now exposes draft_decode flags for newly loaded workers. Do not claim a new fused-graph optimization before checking runtime/trace. ForMTP2 there is only one extra draft decode step.
5. Random sampling top-k20/top-p.95 remains a separate workload; formal temperature0 results do not establish stochastic throughput. Inspect actual sampling trace before patching. Local argmax flag reduces TP communication, which is already absent atTP1; it is not automatically a large win.
6. QSA/GDN downstream fusion remains research only: vector/value-split, index sorting, BV/warp/prefetch and full-value update+norm variants already regressed. Consider a distinct downstream fusion only after projection economics are established and all state-slot semantics checked.

## Rejected combinations to avoid repeating

- Cooperative resident MoE exact but81.51->115.01us; three grid barriers24us versus6-8us for kernel boundaries. Scoped token-expert teams~106us versus~65us. HIP cooperative launch is not CUDA PDL.
- INT32 dot4 accumulator chains36configs/8states exact, M3~7.8% slower. Down+sum vectorM3~10% slower; sequential routeM3~0.22% better only, M4~3.1% better but not current mainM3.
- Full INT8 target head HE6/10; do not replace BF16 target. Output weight-onlyINT8 and output MFMA/vector, two QKV quant-fusion generations, QSA vector/value split/pipeline and sorted-index, GDN prefetch/update+norm, HC partial-up already tested/rejected.

## Evidence integrity

Core vLLM original diff SHA256 remains `032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b`; no core edits, no commit/push, dirty plugin worktree preserved. `git diff --check` must pass. Cross-run baseline generation itself was0/20 identical complete outputs; do not misuse full-output bitwise equality as a numerical gate. Prompt IDs, component/module exact or tolerance checks, HE, and repeated serving throughput are distinct evidence.

Counter instructions are reusable in `C:/Users/liuwenchao/.dsh/skills/dcu-kernel-utilization/SKILL.md`. HBM percentages use tool2662.4GB/s reference. CU/VALU activity is not useful compute peak utilization; INT8 dot4 uses vector instructions, so MMOP I8=0 does not mean zero INT8 work. No verified useful instruction peak denominator: do not invent a saturation percentage. Memory/compute/util passes are separate; xprof artifacts retained.

## Fresh restored configuration validation

Two rounds 233.070012/232.388023 TPS; combined **232.728518TPS**, TPOT4.296852ms. Same40 real prompts,8K/1K,BS1, excludes prefill and first streamed chunk. This validates restoration, not a new optimization gain. Historical retained232.860725TPS remains separately preserved.

Latest restored code trace: `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/w8a8-native-mtp1-restored-181114/trace/real-code_dp0_pp0_tp0_pcp0_dcp0_ep0_rank0.1796466323788966878.pt.trace.json.gz`. Result `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/w8a8-native-mtp1-restored-181114/restoration-validation/result.json`; rankings in that directory.

NativeMTP3 baseline, retainedMTP2 and fresh restoredMTP2 raw traces each have72 cuda_runtime hipGraphLaunch events for24 decode steps (3/step). See native-mtp-graph-launch-source-audit.json. Combined with source this is consistent with existing graph reuse, but counts alone do not prove the contents of each graph; current worker loaded before the new audit fields, so runtime draft_decode branch fields are not available.

## 2026-12-05 continuation after18:32

This section supersedes earlier active-service pointers. Updated 2026-12-05 21:14:58. Retained result remains232.860725TPS;500 NOT MET. Active service `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/w8a8-certified-combo-210727` is a pending certified-head+QKV/conv trial, not a retained TPS result.

- BF16 draft head MTP2:219.530422TPS versus233.070012 first-round baseline, -5.8092%; HE10/10. Acceptance1.41246 versus1.41605 accepted drafts/step; no acceptance recovery. Rejected, INT8 draft restored. One screening round only.
- Predicated expert reuse: exact but ordinary/noisy routes regress; fully identical routes only~6.9% benefit. No serving hook.
- MoE sum into nextHC norm: exact actual-bank component, M3 67.861->68.422us; grouped variant best70.577->70.756us. Rejected. Future integration would have to cover PLE/deepstack/final use_combine=False boundaries too.
- QKV+conv fusion:576 exact projection/state cases and144 exact fullGDN module cases. Best four-bank component23.049->18.331us; resources60regs/0spills/20480BLDS. Real service selects30layers, HE10/10, two-round40 fixed real requests **234.131144TPS/4.271111ms**, **+0.5456%**. Trace977kernels/step versus1007;30qkv_conv/0separateconv/11remainingQKV. Below1pct retention gate; auto-restored and kept as a combination candidate. Evidence `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/w8a8-qkv-conv-204218`.
- QKV+conv independent counters:actual layer0 weights/synthetic contiguous state, NOT live layout. Formal bareQKV1317.56GB/s49.49%,CU58.72%,MMOP39945.75GIOP/s; standaloneconv33.34GB/s1.25%,CU21.81%; fused1246.52GB/s46.82%,CU61.84%,MMOP35196.96GIOP/s. Tool reference2662.4GB/s. Useful arithmetic7549.75/6565GIOP/s baseline/fused compute pass; padded matrix work differs. See `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qkv-conv-counters-204711/interpretation.md` and raw xprof. No measured compute peak fraction.
- New interval-screened BF16 greedy head:INT8 approximate center plus conservative norm/numerical error bound, all possible winners refined by original BF16 arithmetic. First sparse-grid revision M3 587.431->563.128us. Compact candidate revision M3 **587.786->362.533us**, M2/M4 also faster.60 real-weight synthetic hidden-state/graph checks pass intervals, selected values bit-exact and argmax;21 CPU request-guard cases pass. Full logits intentionally incomplete: only unprocessed greedy allowed; random/logprobs/penalties/grammar/masks and other request types use full BF16 fallback. No serving gain claimed before trial.32 real-input shadow comparisons plus real API fallback checks precede formal benchmarks. FullHE164 only after >1pct combined measured gain.
- NativeMTP runtime audit on fresh restoration confirms supports_decode_metadata_update/can_reuse_target_attn_metadata true and ordinary greedy draft flags;3graph launches/step alone still does not prove graph contents.

Priority:finish current combo trial and real-input counters, then evaluate packed INT8 screening (offline GPU3); update retained evidence only after actual formal+accuracy validation. Keep entire vLLM diff invariant and plugin-only modifications.


## 2026-12-05 retained certified greedy head + QKV/conv

Updated 2026-12-05 21:39:28. Retained service `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/w8a8-certified-v2-212133`. Two BS1 fixed20 real-request rounds 236.736831 / 236.197568 output TPS; combined **236.466892TPS**, TPOT4.228922ms, +1.5486pct vs232.860725. Excludes prefill and first SSE chunk; native MTP2 only. HE10/10 and full158/164. Target head preserves BF16 candidate refinement and greedy decision in tested inputs; full logits are intentionally incomplete, with BF16 fallback for distribution consumers. Runtime target head prepared once.

Evidence correction: original32-real-input label included `_warmup_0_`. Actual31 real API-input comparisons plus1 startup warmup, all interval/selected-value/argmax checks pass. Raw records preserved; correction JSON provided. Future source explicitly excludes `_warmup_*`; current loaded worker retains old admission until restart. Initial v2 head counters use hidden0 startup warmup and are labeled accordingly in scope-correction.json. New real-input counter job uses confirmed chatcmpl hidden1.

GDN norm+output fusion remains OFF: initial compiler issue fixed, then exact intermediate normalization check found a rounding mismatch. Diagnostic sweep of reduction order and FP fusion is running; no serving benefit claimed. Goal500 remains unachieved. Core vLLM diff unchanged; plugin-only changes.


## 2026-12-05 real-input counters and head-tail combination

Updated 2026-12-05 22:01:50. Latest retained236.466892TPS/4.228922ms/fullHE158 remains valid. New hardware evidence `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/certified-head-real-counters-213700/interpretation.md`: real saved API input; formal BF16 HBM1766.076GB/s66.334%,CU94.629%,MMOP27065.426GFLOP/s; INT8 interval screen1719.783GB/s64.595%,CU95.367%,MMOP54073.297GIOP/s; tiny BF16 refinement1.592GB/s0.060%,CU9.548%. Tool denominator2662.4GB/s, compute peak fraction unquantified.

GDN norm/output fusion rejected:576 diagnosis cases across8configs, several exact intermediate configurations but about93us versus16us baseline. Repeated nonlinear work in each projection tile overwhelms saved launch; no production hook. New head refinement+fallback merged kernel and screen staging qualified462checks:354.63->334.30us, component only. Combined with previously qualified QSA M3 split32 for formal evaluation. First trial `w8a8-head-tail-qsa-215059` failed BEFORE readiness at CPU-pinned PLE embedding allocation; no performance/accuracy result. Bounded driver automatically launched retained-config restoration `w8a8-head-tail-qsa-restored-215557`. This is an allocation failure, not numerical rejection of candidate. Inspect readiness before retrying; preserve unrelated GPU jobs.

Profiled current trace983kernels/step, kernel-union256.250ms over263.757ms window, gap7.507ms (~2.85%). This is a profiler-disturbed timeline and cannot alone measure clean CPU overhead, but provides no support for a2x win from CPU gaps alone. New GDN M3 counters are collecting separately with actual checkpoint norm/gating weights and explicitly synthetic state, not a captured request.


## 2026-12-05 22:28 continuation toward500

Retained236.466892TPS/fullHE158 remains baseline. Head-tail+QSA32 combination measured244.878139TPS over40fixed real8K/1K requests, but fullHE157/164 missed158 gate; rejected and automatically restored. This is a measured speed result, not a retained quality-validated result. Per-task changed results do not establish which component caused it; baseline repeat outputs are already nondeterministic. Original shadow32 were all real API inputs, no warmup.

GDN prepared gates: original FP fusion-disabled BA producer preserved output but not FP32 state; enabling fusion to match original arithmetic passed288 output/conv/SSM exact checks across6actual banks,2stateprecisions,2layouts,stridedinput,changedstates and graph replay. Full-chain component42.436993->41.657739us (~1.87pct); no serving hook yet. GDN counter interpretation/formal indices2/3 saved in gdn-m3-hardware-counters-220030; HBM423.446GB/s15.90%,CU56.79%,VALU14.95%, no useful compute peak fraction claim.

PLE device placement trial w8a8-ple-device-222633 launched onGPU0 with native cpu_offload=false, using retained236 flags and unchanged INT8 tables/scales. Check runtime audit, HE10, same40requests, trace, >1pct gain then fullHE158 gate before retaining. Goal500 NOT MET. vLLM core diff invariant preserved.


## 2026-12-05 23:00 candidate disposition and live trial

PLEdevice formal238.878364/236.004060TPS, combined237.432513TPS(+0.40835pct vs236.466892), below1pct gate; HE10passed and fullHE intentionally skipped. Placement audit confirms21120473088bytes oncuda:0. QSA split was16; corrected accidentally staged64 metadata in result to match service environment. GPU placement remains available to avoid recurring CPU-pinned PLE allocation startup failures, but is not itself a retained performance optimization.

Head-tail/GDN first attempt failed driver precondition path replacement before launch; corrected. Second attempt failed actual CPU-pinned PLE allocation before readiness, with no performance/accuracy result. Current w8a8-head-tail-gdn-ple-v3-225356 adds native GPU PLE placement, uses QSA16 and compares against same GPU-PLE baseline237.432513TPS. Do not interfere with its pipeline or claim a retained gain before repeated serving and fullHE158.

Rejected offline: INT4 interval center108checks passed but huge candidate sets/full-BF16 overflow,355.92->985.36us. INT6 interval center108checks passed but best355.14->590.39us; some saved real inputs also overflow8192cap. No target-weight quantization or service hooks were introduced. BF16 output weight N-tiled/K-major layout preserves every weight bit but regresses native GEMM over41rotated actual banks; no service hook. CompactM3 HC partial-up keeps sequential split sum and original BF16 cuts, all admitted output/injection checks exact, but no robust improvement over82rotated HC banks; no service hook. See each decision.json for selected timings and scope.

New joint-gate cache/eviction/waves experiment:800exact cases overM1/M3,4full realbanks,changedinputs/graph/padding, some full-MoE component results~66->64us; requires independent varying-route recheck before integrating. Current M3 gate/down hardware counters collecting separately to replace mismatched historicalM4 evidence. Target500 remains unmet; only plugin edited and original vLLM diff hash reverified.


## 2026-12-05 23:35 continued actual-input investigation

Retained quality-validated result is still236.466892TPS/4.228922ms/fullHE158. Target500NOTMET. The head-tail/GDN/GPU-PLE combination v4 measured236.219865/237.046885, combined236.632652TPS, -0.336879pct versus the same GPU-PLE237.432513 baseline, below1pct gate. HE10/10;32actualAPI input interval/argmax checks passed; no fullHE was spent. Actual30layer prepared-gate admission withFP32A_log/BF16dt_bias verified. Trace982kernels/step,10.662099profiled ms versus983/10.677030baseline: component savings did not materially change serving. Rejected; automatic baseline restoration launched.

The earlier v3 warmup failure was a too-strict candidate dtype assertion: real dt_bias isBF16 while A_log isFP32. Explicit FP32 loads and BF16/FP32 bias admission now pass576exact output/conv/SSM checks across two bias dtypes. This corrects the candidate contract, not an accepted performance win.

Gate cache/waves recheck rejected: all11changing-input/router comparisons lost on6full real banks, including no-op control. Native output skinny rejected: isolated vLLM wvSplitK childVMFault(rc-6); AITER passes numerics/changed-input graph checks butM3 13.624->331.885us andM1 12.296->110.703us. No serving hook. PyTorchROCm TunableOp offline selection also rejected:Default chosen forM3/M1;246checks over41real weights and changed graph inputs, nine alternating full-bank comparisons13.6269->13.6296us(M3),12.3028->12.3024us(M1), no robust gain. Tuning rotation64MB, bounded2ms/12iterations per solution; no global serving tuning enabled.

Current priority is real route distribution before another MoE reuse design. Added defaultOFF HCU_QWEN4_MOE_ROUTE_CAPTURE observer and two bounded reset/export worker RPCs. Copies actualM3hidden inputs/expert IDs/routing weights into diagnostic-only128step buffers per layer; no captured data is consumed by inference. Qualification checks changed-input graph replay, buffer-limit protection andreset; fresh diagnostic service onGPU0 will collect four fixed real8K/1Krequests then automatically restore. Its timestamps are explicitly excluded fromTPS. Older predicated/grouped reuse tests used synthetic hidden inputs and do not establish actual consecutive-token expert overlap.

M3 gate/down counters in moe-m3-gate-down-counters-225724: real layer0weights/router-selected experts, synthetic hidden. Formalrows1/3 after1GiBflush; gate1480.978GB/s55.626pct, CU74.186pct,VALU21.583pct,35computeus,useful3235.606GIOP/s;down1153.871GB/s43.340pct,CU65.480pct,VALU28.259pct,22computeus,useful2573.777GIOP/s. ToolHBMreference2662.4GB/s. CU/VALU activity is not useful compute-peak utilization; no matching verified peak denominator. Rawmemory/compute/util/xprof retained.

Core vLLM diffSHA256 unchanged; plugin-only edits, no commit/push. NativeMTP only; prefill/firstSSEchunk excluded from formal results; no periodic speculation.


## 2026-12-06 00:10 actual-route evidence and M4 extension

Quality-validated retained236.466892TPS remains unchanged;500NOTMET. Four actual fixed8K/1Krequests(0,1,10,11),40targetlayers x128M3steps each, now captured at real-moe-routes-v3-235753. These are actualAPI inputs/routerIDs/weights, not random inputs. Qualification384tensorchecks includes changedGPUgraph inputs, bufferoverflow bound, inference_tensor_reset and draft-prefix exclusion. Initial failed diagnostic v1reset lacked inference_mode;v2count assertion included the draft's warmupM3layer. Raw failures preserved. Corrected target-only v3 completed; all diagnostic request times excluded fromTPS. Draft capture remains excluded by actual runner prefixmtp., which runtime audits identify asmtp.layers.40 versus40language_model.model.layers target layers.

Actual distribution over20480M3steps:mean16.23081055unique experts per24routes, theoretical uncached weight-copy ratio0.67628377. This is not measured physical HBM traffic, speedup or a compute saturation measure. Offline6full actualcheckpoint banks x32changing REAL saved inputs,192routerID/weight exact reproduction checks and1920wholeMoE exact output checks. Nine reuseconfigs(3predicated,3branched,3newadaptive) all lost all32paired comparisons; no-opcontrol63.1199->63.1066us isflat. Bestbranched-up63.0466->67.3546us;adaptive-up63.0706->67.6973us;adaptive-both62.9999->69.9986us. No production hook; real-data recheck rejects these kernels despite real expert overlap. Newadaptive mechanism packs first/second/third destinations once and performs only present-token dot products, rather than all3predicated rows.

New GDN per-head last-CTA norm: preserve original recurrent arithmetic/state, publish4value tiles with release/acquire counter, lastCTA normalizes all3token outputs, no spinning/no extra normalization kernel.288full-module exact cases over6actual banks, two state precisions/layouts, null/permutedslots, stridedinputs and changedGPUgraph.73regs/0spills/64B LDS. Full6-bank chain42.2577->42.6000us, all7pairs slower; reject, no serving hook. This independently shows savedlaunch can be consumed by synchronization/resource cost.

QKV/conv fusion extended fromM3toM4 behind defaultOFF HCU_QWEN4_QKV_CONV_M4/--qkv-conv-m4, requiring --qkv-conv-fusion. PreserveM3 eligibility and prepared-gateM3guard; M4uses matching six-position convstate.576exact module cases coverM3/M4, realBF16andFP32bias, twoSSMprecisions, two convlayouts, stridedinputs, changing accepted lengths/slots, nullslots andGPUgraph replay.Independent unfused reference retained. M4full6-bank chain51.1555->46.8889us(actualBF16bias);FP32bias52.2266->46.9600us. These are component timings, not serving gains.

Current formal NativeMTP3+M4fusion+qualifiedheadtail trial queued at native-mtp3-qkv-m4-service-job.json after real-route capture restored. Same physicalGPU0/W8A8/8K1Kfixed40requests,HE10 then full164>=158 only on>1pctgain, shadow32realAPIinputs and actualkernel-counttrace checks. GPU-PLEmatches237.432513baseline placement. This changes nativeMTPdepth2to3 and adds exactM4fusion; any gain must be labeled configuration+kernel combination, not an isolated same-config kernel gain. No periodic speculation. Current trial launch is not success.


## 2026-12-06 00:44 M4 admission and exact kernel candidates

Retained236.466892TPS/fullHE158 remains unchanged;500NOTMET. First NativeMTP3/M4 trial reached readiness and HE10/10, but original certified-head CPU/tensor guards admitted onlyM3, so all744head calls used the fullBF16 fallback. No serving performance result. Second trial enabled explicitM4 admission (runtime audit true) but pipeline stopped because service.json omitted the new env field. These are integration/acceptance-tool failures, not measured throughput or numerical failures. Both original logs and automatic restorations preserved.

Plugin now admitsM4 only behind defaultOFF HCU_QWEN4_CERTIFIED_HEAD_M4 / --certified-head-m4, requiring the certified greedy head and nativeMTP3. ExistingM3 defaults unchanged. All request distribution guards remain; warmup excluded. Prior tuned-head qualification includes40M4changed-graph exact interval/selected-value/argmax checks; newly expanded38CPUguard cases cover explicit/default modes, invalid shapes, random/logprobs/topk/topp/penalty/grammar, warmup and unknown requests. New service environment field recorded and watcher roundtrip restored; five mocked-launch consistency cases initialize noGPU and stop/start no real PID. Formal pipeline preflights service flags before model load and requires32real shadow records of[4,2048]. Corrected quantBA selected_m audit records actual M, not a hardcoded3. Third formal NativeMTP3/M4/headtail/GPU-PLE combination is active via native-mtp3-qkv-m4-v3-service-job.json; deployment pending is not success.

Private-draft W4A8 packed vector projection:78full-logit exact checks against independent quantized arithmetic (notBF16 logits), full real head weight, target-hidden slices plus synthetic scales. Best250.8796->238.6747us, about12us saved/component despite halving weight bytes. Would change draft logits and acceptance; parked without production hook because component gain is too small. No main-model weight/precision change; no HE/TPS claim.

HC up projection tile-contiguous K-major prepack preserves every BF16 bit across all82real HC banks.540exact full down/up/injection checks overM1/M3/M4, changing strided inputs and GPUgraphs. All15 paired full82-bank comparisons regress: representativeM3 16.0377->16.9405us; M4 15.9652->16.9554us; M1 12.0208->12.9977us. Reject; no serving hook.

Router32bit probability top-k plus direct rank scatter, with original64bit probability/ID fallback on both internal ties and8th/9thboundary ties:216exact seven-output quantization cases including192actual route inputs and24synthetic changed-graph tie/padding/NaN/Inf cases;192saved actual routeID/weight reproductions and384wholeMoE changed-graph exact checks. Initial compile SSA shape issue and missing cutoff-boundary-tie guard retained in failed runs; deterministic boundary fixture added. Correct candidate still regresses62.8466->66.2186us,0/32real-input paired wins, controlflat. Reject; no serving hook.

Next bounded probe uses the original64bit selector, separating independent input-quant/shared-gate work and route selection into two CTA groups within ONE launch. It changes scheduling only, not numeric formulas; must pass the same actual-input exact/whole-chain tests before any integration. See route-quant-parallel-job.json. Core vLLM diff invariant remains mandatory.


## 2026-12-06 00:58 formal MTP3 rejection and parallel-CTA evidence

NativeMTP3/M4/headtail formal v3 completed both fixed20real-request8K/1Krounds:228.876938/229.090239TPS, combined228.983539TPS/4.367126ms, -3.558474pct versus matched GPU-PLE237.432513 baseline. HE10/10,32REALM4head interval/selected-value/argmax shadows, all trace count checks passed (1022kernels/step). FullHE intentionally skipped because serving regressed. Rejected and automatically restored; prior two integration failures remain separately preserved. Retained236.466892/fullHE158 unchanged;500NOTMET.

Parallel quant/router CTA groups preserve original64bit top-k/quantization/shared-gate arithmetic. First192real input cases from6full weightbanks x32steps:384wholeMoEchangedgraph checks (includes control),216seven-output quant cases and192actual routeID/weight reproductions.62.113282->59.906616us,32/32wins; controlflat. Independent192new real positions[2,6,12,20,40,72,112,126] across fourrequests: same checks,63.279942->59.462608us,32/32wins, controlflat. DefaultOFF production hook HCU_QWEN4_ROUTE_QUANT_PARALLEL / --route-quant-parallel, requiring the existing joint projection/dualquant/finish/pair flags. Launcher environment record and watcher restoration included; current earlier MTP3 was not hot-patched.

Actual saved request0/layer0/step64 counter replay: formal filteredrows1/3;3/6CTAs (tool grids768/1536threads,workgroup256). HBM3.013514->4.559184GB/s,0.113188->0.171243pct of2662.4tool denominator; CU2.385111->3.597690pct; VALU0.287412->0.364219pct. Compute13->8us; memory12->8us; util13->8us.40VGPR/0scratch both. Tiny payload/3CTAoriginal means lowtaskparallelism, not saturatedHBM; parallel independent task groups overlap quant/shared-gate and router within one launch. Compute peak fraction unquantified; noGEMM throughput claim. See route-quant-parallel-real-counters-005118/interpretation.md and raw xprof.

Formal NativeMTP2 + parallelquant/router + qualifiedheadtail + GPU-PLE service started004941 via route-quant-parallel-headtail-service-job.json. QSA16/preparedGDNoff/sharedstreamoff/HIP_GRAPH_ACCUMULATE_DISPATCH0. Compare sameGPU-PLE237.432513baseline, full164>=158 only if40request gain>1pct. Pending is not retainedTPS. New offline three-group separation of quant/sharedgate/router tests against the qualified TWOgroup baseline; no serving hook for threegroups.


## 2026-12-06 01:26 anomaly-preserving retest and new mechanisms

Parallel quant/router+headtail original formal40requests yielded242.135457/185.955093TPS, combined210.358866TPS; rejected and restored. Original second-round requests17/18 have67.436842/57.314757TPS with repeated0.4-1.6second SSE intervals. Acceptance length remained~2.5, but cause of stalls is NOT established. No slow requests were removed. New telemetry retry separately remeasured full40-request matched GPU-PLE baseline237.087229TPS, then launched same candidate atw8a8-parallel-route-retry-011422. Telemetry records CPU schedstats/load/pressure and GPU memory/clocks/power/use. This retry does not invalidate or erase the original result. FullHE only if new complete40-request comparison clears1pct; still>=158/164.

ThreeCTAgroup quant/gate/router rejected versus TWOgroup baseline61.667968->63.053283us,0/32wins. No production hook. New outputW8A8 all41actualweightbanks,440changed-graph independent quantized-oracle exactchecks; synthetic inputs only. BestM3packedBN2 13.706821->13.253655us, M1packedBN4 12.551702->10.174631us. MaximumNRMSEvsoriginalBF16 .028974, therefore NEW precision and NOT BF16-equivalent; parked without production hook orHE/TPSclaim because mainM3component saving is tiny. MainBF16 vocabulary head untouched.

BF16HCdown pair-product instruction experiment rejected before loading bank: actualgfx938 assembler reports v_dot2_f32_bf16 unsupported. No timing/numerical result. New MoE persistent-row experiment is OFFLINE ONLY: cyclic gate/down tile tasks in a bounded resident grid; lastgateCTA eachrow performs exact original distinctshared/routed SiLU/quant formulas and publishes ready with release/acquire. No cooperative grid barrier; spin bounded with explicit error counter. Uses saved realM3inputs/sixfullweightbanks, exact wholeMoE and intermediate checks required. See moe-persistent-rows-job.json. Not a serving gain.

Local archive D:/archive/qwen4/w8a8/nmz30_bs1_500_dec6_continuation_20261206_011219, zipSHA2565b68134dc5e144006d2d4218bdf3e8fc35ecb671301a808c2c37311fcc8a651b;1803files verified,168remote binary artifact hashes. Point-in-time snapshot, newer retry/persistent results need final archive. Retained236.466892/fullHE158 remains;500NOTMET.


## 2026-12-06 retained parallel-route/head-tail at241.578064TPS

Matched telemetry baseline40fixed real8K/1Krequests237.087229TPS. Same physicalGPU0/TP1/PP1/DP1/BS1, NativeMTP2, GPU-PLE placement; candidate rounds242.231549/240.928096TPS, combined241.578064TPS/4.139449ms, +1.894170pct matched baseline. HE10/10, full158/164;32REAL[3,2048]head interval/refinement/argmax shadows and all runtime/tracecount gates passed. RETAINED atw8a8-parallel-route-retry-011422; latest-verified pointers updated. SameQSA16, preparedGDNoff, sharedstreamoff, HIP_GRAPH_ACCUMULATE_DISPATCH0. Original stalled210.358866trial preserved, not silently filtered or erased; new complete repeat is separate evidence. This combination includes parallelquant/router and headtail; not an isolated kernel speed claim.500NOTMET.

New rowpersistent MoE768wholeMoE realinput graph checks and first-position stagechecks passed, but best61.514616->278.627753us,0/32wins; gridlimitedtohalfCUcount harmsparallelism. Reject. Alternative unrestricted last-gateCTA quantization also768exact wholeMoE realinput checks; best62.857275->65.303942us,0/32wins. No spin/globalbarrier in alternative, but publish/arrival/resource cost exceeds savedlaunch. All fourconfigs each rejected; no serving hooks.

Source analysis of local D:/codes/ref/aiter-das/csrc/kernels/custom_kernels.cu lines1445ff: BF16 wvSpltK uses typedgeneric scalarFMAloop, and wv_hcu_typed launches once per inputtoken. This explains a plausible source of the previously measured veryslowAITER BF16 path, not proof of the installedbinary source identity. New plugin-only compiledHIP streaming BF16 candidate uses vector128bitloads, reusesweightsacrossM3, and independent FP32accumulators. Separate output/HCdown component probes only, no extra quantization or servinghook. See bf16-wave-stream-job.json.


## 2026-12-06 02:20 new full-chain mechanisms and counters

Retained241.578064TPS/4.139449ms/fullHE158 unchanged;500NOTMET. Latest retained trace ranking refreshed in retained directory/hotspots-latest.json:982kernels/step, jointgate11.71pct+jtdown7.02pct, HC combine/down/finish/up19.94pct of summed kernel time, target interval screen2.75pct. Profiled sum is not clean serving latency. Main service health200; no candidate restarted it or spentHE.

Lossless tiled INT8 grouped MMAC:1152changed-real-input wholeMoE exact checks, six full checkpoint banks x32positions. All6configs lose; best60.694617->74.442609us. Offline only. HC lossless down prepack and[M,272,16]interleaved splitpartials let consumer vector-load all16parts and preserve sequential sum with register splits;144two-output checks with original .003NRMSE bound, all82banks rotated. Best15.986979->19.388276us,0/9pairedwins; separate packed-only path also slower. Offline only.

Compiled HIP down+sum localCTA:1152fullMoE exact real-input checks, sixconfigs. Generic shuffle generates ds_bpermute+lgkmcnt wait chains; first build printed launch-bound warnings but completed numerical/timing checks, then explicit576launch_bounds cleanly rebuilt in separate trial. Best60.818592->92.966574us. DPP integer reduction preserves exact checks(768cases), best59.451966->84.953274us. No serving hook. Route subgroups8/16/32lanes with128bitloads and multiple precomputed row accumulators:1152exact fullMoE cases; best SUB16/BN8/extraShared60.126625->63.245300us, still0/32wins. Last bounded follow-up tests early full-exec volatile scale prefetch to remove serialized lane-leader scale loads; do not claim gain before result.

Actual prompt0/layer0/step64 independent counters atmoe-wave-down-sum-counters-020833:formal filteredrows3/4/5. Originaldown992.185GB/s37.2666%,CU64.2286%,VALU28.3186%; HIP507.455GB/s19.0601%,CU79.3578%,VALU41.9882%. Compute originaldown22us+sum4us versusHIP54us. Useful INT8 arithmetic2573.777vs1048.576GIOP/s; same-device matching peak fraction unquantified. ToolHBMdenominator2662.4GB/s. All0scratch; original48VGPR/64BLDS,HIP24VGPR/144BLDS. Activity is not saturation or useful performance. ISA confirms nativev_dot4_i32_i8, no assumed emulation; rawreports/xprof retained.


## 2026-12-06 02:26 early-scale prefetch closed

576 full-chain real-input exact checks passed, all three configurations have 0/32 paired wins. Best ratio {'config': {'bn': 4, 'sub': 16, 'extra': 1}, 'baseline_us': 62.598616878191635, 'candidate_us': 65.62395095825195, 'wins': 0}. No production hook. End plain subwave down/sum tuning. Next: compiler-only FP16 dot2 capability and CPU full-bank lossless scaled-weight feasibility, without serving claims.


## 2026-12-06 02:54 grouped projection scheduling formal trial

Retained241.578064TPS/fullHE158 unchanged;500NOTMET. New matched40-request retained-config baseline240.834634TPS/4.152227ms, complete40requests,no exclusion. Current candidatew8a8-moe-schedule32-024816 is starting via moe-schedule-formal-job.json; no serving result yet. Only M3 gate/down launch ordering changes, Group32; other shapes/profiles use original kernels. HIP_GRAPH_ACCUMULATE_DISPATCH0/nativeMTP2/sharedstreamoff retained. DefaultOFF hook HCU_QWEN4_MOE_SCHEDULE_GROUP/--moe-schedule-group; launcher/watch/audit roundtrip updated. Candidate pipeline HE10,40fixedreal8K/1Krequests,rawtracecounts,full164>=158 onlyafter>1pctgain; automatic retained-config restoration on rejection.

Initial1536exact fullMoE saved-real-input graph checks: expert-ID sorting addslaunch and loses; unsortedgroup16 62.171933->60.103951us,31/32wins. Independent1152checks/new positions:group16 62.031943->60.357258us32/32,group32 62.027942->59.647951us32/32. Actualproductionhook384real-input checks(6banks x64positions),96padding/renorm/strided/alternate-tile/M1M2M4fallbackchecks;outputsbitexact. WholeMoEhook62.266616->59.359951us,64/64wins. Component only, no servingTPS claim.

Group16 actual-input counter replay/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-schedule-counters-024002: formalglobalfilteredrows4/5/6/7. GateHBM1366.351628->1364.224870GB/s(51.320299->51.240417pct),CU73.384828->66.647280pct,VALU21.950274->24.076501pct,compute34->30us/memory34->31us/util35->30us. DownHBM1007.779104->999.332331GB/s(37.852280->37.535018pct),CU64.710178->56.560897pct,VALU28.244920->30.305344pct,compute22->20us/memory21->21us/util22->20us. Tooldenominator2662.4GB/s. Matching compute peak fraction still unquantified. Independentreplay,notlive-service;Group16mustnotbemislabeledselectedGroup32.

FP16dot2 compiler supported; CPU125full checkpoint output/HCdown banks have one nonexact scaled-FP16weight element, retained as exceptional. First guarded-inner-loop nativeprojection576NRMSEgraphchecks+4explicitexceptionalpairchecks passed but all16fullbanktimings regress;M3output13.64->60.31us,HCchain16.02->61.00us. No productionhook. Next offline bounded mechanism, if pursued, must hoist exact-conversion guards outside innerloop and include conversionlaunchcost; no unsupported BF16dot2 retry.

Two formal-preparation attempts failed BEFORE spawning any service/benchmark (wronghelperfilename;templateOUTtoken collided withSTDOUT). Queues024656/024745markedfailed-before-launch; corrected024816runhas freshbaseline and boundedrestoration. No numerical/performance rejection inferred from preparation failures.


## 2026-12-06 03:09 metadata correction and empirical compute reference

OriginalGroup32service passed actual runtime tile_schedule_group32 but acceptance exited before HE/TPS because service.json environment whitelist omitted HCU_QWEN4_MOE_SCHEDULE_GROUP. This is an integration-metadata failure, not measured performance or accuracy rejection. Automatic restoration launched030032; corrected whitelist and9 mocked-launch checks(allQwen4envvalues0/16/32,5invaliddependencycases,watchroundtrip) pass. Retryw8a8-moe-schedule32-retry-030406 uses unchanged fresh40-request240.834634baseline; no baseline rows rewritten. Pipeline now checks recorded flag before readiness wait. Retrypending, retained241.578064/fullHE158 unchanged;500NOTMET.

Hoisted FP16 input conversion/row-weight guards preserve exact admitted conversions and use full BF16 projection fallback otherwise.288NRMSEchecks+4explicitexceptional graph cases pass, but all8M3fullbankcomparisons lose:output13.6780->25.0790us;HC16.0283->29.2569us. Extra encode/guardlaunchincluded. No servinghook; closevectorFP16route.

Nativev_dot4_i32_i8 register-only reference onGPU7(BW1100/gfx938,64CU,8MBL2):8configs4/8CTAperCUand1/2/4/8independentchains,exact integeroutputsverified. Highest41218.54698507977GIOP/s; source and before/afterclocks saved at/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/dot4-instruction-reference-025826. This is measured registerinstruction throughput,NOTarchitecturalpeak orGEMM/servingTPS. SameGPU7 Group16actual-input counters now reportusefularithmetic vsmeasuredreference: [{'kernel': 'joint_gate', 'useful_giops': 3330.7708235294117, 'percent_of_empirical_dot4_reference': 8.080757491852102}, {'kernel': 'joint_gate_ordered', 'useful_giops': 3774.8736, 'percent_of_empirical_dot4_reference': 9.158191824099047}, {'kernel': 'joint_down', 'useful_giops': 2573.7774545454545, 'percent_of_empirical_dot4_reference': 6.244221698249351}, {'kernel': 'joint_down_ordered', 'useful_giops': 2831.1552, 'percent_of_empirical_dot4_reference': 6.868643868074287}]. Architecturalcomputepeakfraction remainsunquantified. HBMtoolpeakdenominator2662.4GB/s unchanged.

New offlinegateMMACsplitK experiment addsSPLIT2/4parallelism and fuses exactINT32partialsum+originalBF16cuts into existing shared/routed pairedSiLuquant launch; sharedgateMMAC in samegatekernel, totalMoElaunchcountunchanged. This is differentfrom prior unsplit groupedexpertMMAC and retains integerweights/activationformulas. All6banks/32savedinputs perconfig require wholeMoEexactness before anyintegration. Jobmoe-splitk-quant-job.json pending; noTPS/HEclaim orproductionhook.


## 2026-12-06 03:20 Group32 retained at247.770540TPS

Group32 formal rounds246.729138/248.820770TPS, complete40fixed real8Kinput/1Koutput BS1requests, combined247.770539689TPS/4.035992339ms. Fresh matched retained-config baseline240.834633774TPS/4.152226714ms; +2.879945pct. HE10/10 and full158/164,32real head shadows and runtime/tracecounts pass. RETAINEDw8a8-moe-schedule32-retry-030406, source hook defaultOFF, actualselected32. Only M3 gate/down CTA order changes versus sameplacementbaseline; target/draftprecision/nativeMTP2 unchanged. No requestremoved,prefillandfirstSSEchunkexcluded,no periodic speculation. Goal500NOTMET.

Latestcode trace under retained directory/trace/real-code_dp0_pp0_tp0_pcp0_dcp0_ep0_rank0.1796498089275968337.pt.trace.json.gz:24steps,982kernels/step;41orderedgate+1originaldraftgate/41ordereddown perstep. Profiled span10.785195->10.619315ms, gatefamily1226.417->1142.004us/step, down735.018->689.425us/step. Profiler-disturbedtimesarenotcleanTPOT. HardwarecounterscurrentlyGroup16ONLY; Group32countersstillpending.

SplitKquantMMAC INT32finish route1152exactwholeMoErealinputgraphchecks,all6configs0/32wins; bestBN64split2 62.887950->73.021283us. NativeMMAC/zeroscratchconfirmedinISA, paddedM16andLDS/barriercostsremain. Rejected,noproductionhook. BoundedNKcontiguousweightlayoutprobe(stagedpreviously)launchedGPU1onlyafterbothformalTPSroundsfinished;fiveconfigsBN64/128/256withoptionalfirst-slotexpertscatter. Require960wholeMoErealinputexactchecks;noresultsclaimed. vLLMdiffSHA256invariantreverified.


## 2026-12-06 03:48 retained result and closed mechanisms

The verified result remains **247.770539689 output decode token/s**, TPOT **4.035992339 ms**, HE **158/164**, from 40 fixed real 8192-input/1024-output BS1 requests. Goal 500 is **not achieved**. All later experiments below were offline; no additional HumanEval was spent and no service hook was enabled. Main BF16 head, learned MTP2, GPU0/TP1/PP1/DP1, shared streams off and HIP_GRAPH_ACCUMULATE_DISPATCH=0 remain in the retained service.

Actual Group32 counter evidence is in `moe-schedule32-counters-032237/interpretation.json`: prompt0/layer0/step64 exact independent replay, physical GPU7, 1 GiB flush before each formal projection, separate memory/compute/util/xprof passes. Formal gate original/Group32: HBM 1386.248/1356.784 GB/s (52.068/50.961% of tool denominator 2662.4 GB/s), compute 35/31 us, CU 73.234/67.086%, VALU 22.079/24.323%. Down: HBM 1015.705/956.737 GB/s (38.150/35.935%), compute 22/22 us, CU 64.579/60.580%, VALU 29.429/29.768%. This sample shows no down time improvement. Group16 evidence remains separate. Useful arithmetic relative to same-GPU register-only dot4 reference: gate 7.850/8.863%, down 6.244/6.244%. These are not architectural compute-peak utilization percentages or online-service cache measurements.

Closed offline mechanisms:

- NK-contiguous MMAC splitK and first-slot expert reuse: 960 exact whole-MoE graph checks across five configurations, combining two completed original configurations and three corrected retry configurations. Best 62.042608 -> 67.499934 us, only 1/32 wins. Initial compiler variable-shape conflict was corrected; partial evidence and failure log preserved.
- Compact expert metadata fused with serial original per-row routing: 192 exact quantization/routing and destination coverage checks, 768 exact whole-MoE graph checks, 64 padding/renormalization/stride/zero-input boundary checks. All four configurations lose; even no-reuse control 61.009259 -> 68.077268 us. Initial batched floating routing changed weights and was rejected before timings; corrected original 1D arithmetic is exact.
- Parallel metadata CTA in the same routing launch: original routing/quant math retained, metadata recomputed independently. Same 192+768+64 checks passed. All four configurations lose; no-reuse control 60.543942 -> 64.850609 us; up-only 60.490600 -> 68.122590 us. No additional launch, but metadata/control cost still dominates reuse.
- Lossless BF16 HC storage: sign/mantissa byte plus exponent nibble, per-128-element base and masked original-BF16 fallback for wide exponent spans. All weights in 82 down/up pairs roundtrip bit-exact; 16 compiled decoder checks include signed zero, subnormal and wide-range fallback. 144 full-HC changed-graph output/injection cases passed. Stored bytes 709361664 -> 537563136 before fallback reads; 62108/2770944 blocks require fallback. All three full-bank chains regress, best up-only 16.006492 -> 49.329064 us. ISA confirms native MMAC, no scratch, but down/up VGPR 128/174 and extensive bit/LDS/wait instructions. Do not mistake compressed storage size for measured HBM traffic reduction.
- Native HIP gate with coalesced 128-bit loads, four independent dot4 chains and DPP reduction: 1152 exact whole-MoE real-input checks, all six configurations 0/32 wins. Best 59.447932 -> 61.847934 us. Explicit void return was added afterwards only to silence a compiler host warning; the already-tested binary and build log remain identified. No production hook.
- Paired gate/up lossless prepack plus branch-specific SiLU in the gate projection: 768 exact whole-MoE real-input graph checks. Dense and routed exp/BF16 boundaries retained; follow-up kernel does only amax/scale/quantization. No extra launch, counters or global barrier. All four configurations lose; best 60.119934 -> 60.574617 us. Reduced low-parallelism nonlinear work is offset elsewhere in the complete chain. No production hook.

Current ranking still places ordered MoE gate/down, HC combine/down/finish/up, BF16 output projection, QSA and QKV/conv ahead of sampling/CPU gaps. The retained trace has 982 kernels per step; profiled gaps about 2.62% do not support a twofold gain from CPU gaps alone. Next work should target a changed whole-submodule mechanism and preserve BF16/quantization cuts. Do not repeat closed minor sweeps without new source or hardware evidence. No commit/push; original vLLM HEAD diff invariant remains required.


## 2026-12-06 04:12 HC mixed precision qualification and unchanged retention

Goal remains 500 pure decode output token/s. Retained service remains Group32 247.770539689 TPS / 4.035992339 ms / full HE158/164, health200; no candidate below was enabled in serving or spent HumanEval. All82actualcheckpointHC banks, synthetic changing strided residual states, physical GPU7; not captured HC hidden states or online cache conditions. No vLLM changes.

Initial INT8 down/up mixed candidate stopped on bank38 state2: residual/norm/injection exact, output NRMSE .01563771 and normalized max .05524862 exceeded the preset .05 bound; no timing. Initial up-only comparison used different random samples per configuration: its precision pass/fail cannot rank the implementations.

Corrected shared-input qualification (`hc-shared-input-040212`) has 2624 graph checks (82banks x8states x4configs). All4 INT8 up implementations have bit-exact identical outputs on each SAME input, residual/norm/injection/low/quant/scales exact; 14 independent CPU INT32 oracle checks passed (only two tiny BF16 sigmoid differences, worst normalized max6.90e-7). Every config fails7/656 original component error cases, worst NRMSE .02035430 and normalized max .07558139. Fastest MMAC BP8 whole-HC20.291687->18.719654us,9/9pairedwins; this is component speed, not acceptable model precision or TPS.

Fine groups (`hc-fine-groups-040433`) use identical deterministic inputs and independent CPU INT32 oracle pergroup. 1968 component cases, 42oracle cases. Group128 fails7/656,20.318353->18.720307us. Group64 fails1/656,max .05990783,20.307622->19.988923us. Group32 fails2/656,max .08294931,20.302094->25.602901us,0/9wins. Smaller quantization groups do not guarantee lower final sigmoid/mix max error; no bound relaxed and no selective input removal.

Weight-only INT8 with BF16 activations (`hc-weight-only-040720`) avoids activation quantization and leaves injection BF16. 2624 cases and32CPUFP32 oracle cases pass declared independent-arithmetic checks. Down-only group512 passes all656 original output bounds (NRMSEmax .02061883, normalized max .04473684), but whole-HC20.265345->20.075106us is only .94% component saving, too little to justify extra model precision. Down128 fails1/656,up-only fails6/656,both fails6/656; both also slower. All four parked without a serving hook. These are qualification outcomes, not HumanEval accuracy claims.

Next investigate BF16 output projection split finish fused with following HC combine/norm, preserving materialized BF16 boundary and exact fused-vs-unfused arithmetic. This is distinct from closed MoE-sum/HC and norm/down fusions. First measure full output+HC chain before any service integration. Existing MTP runtime already supports GPU metadata updates and fused later draft graph; do not claim an unimplemented CPU-metadata fix as a new opportunity.


## 2026-12-06 04:35 output/HC boundary, router projection and cooperative execution

Retained247.770539689TPS/4.035992339ms/fullHE158 remains unchanged,500NOTMET. No serving restart or new HE spent. Additional candidate source is in plugin only.

Output split-K finish fused with following same-layerHC combine/norm (`output-hc-finish-041453`) completed4configurations x164deterministic changing-inputchecks with materialized BF16 cut and fused-vs-same-split arithmetic exact. Whole41bank output+HC chain all regress: best32.366150->34.440944us,0/9wins. Fifth config (8finishwarps) failed exact norm at layer28/state1 (residual exact, final outputNRMSE .000396619), so stopped, no timing for it;740checks saved before failing row, exact failing row in status/log. Do not call whole job fully qualified or relax norm gate. Closed.

Horizontal router projection/inputquant/sharedgate (`router-project-quant-042052`): first launch computes BF16 split-K router projection and independent inputquant/sharedgate CTAs; second launch sums partials toBF16 then original1Dsoftmax/topk. No atomic or global barrier. All5configs x192capturedrealhiddenstates retain exact quant/sharedgate and exact same-rounded-logits routing oracle; no changed expertIDs. Four configs slower, though small FP32order differences affect probabilities up to5.96e-8. Split8/BN32 has all logits and7metadataoutputs bitexact,9.226008->8.226984us9/9wins rotating41actualrouterbanks. This is a component result.

Full retainedGroup32MoE follow-up (`router-whole-moe-042555`):192realinput fullMoE graph outputs exact across6fullcheckpointbanks/32savedstates;32strided/zero/padding/renormalization synthetic boundary cases atoriginal .003NRMSE. Original result scope string accidentally said64boundaries; corrected to observed32, old JSON preserved, numerical rows and scalar boundary_checks untouched. FullMoE58.705275->57.823942us,32/32pairedwins. Qualified as composable OFFLINE candidate, no serving hook yet. A ~.88us perMoE saving does not imply1.5%whole-service gain; combine with a larger new mechanism before formal evaluation.

Official HIP cooperative launch capability (`cooperative-graph-capability-042749`), physicalGPU5/gfx938/64CU: supported, graph replay and changed seed24checks pass at32/64/128CTAs.32minimal separate write/check kernels take65.888/66.048/67.264us versus one kernel containing32official grid syncs50.368/53.600/59.424us. This measures simple synchronization/launch chains, notHC occupancy or throughput. Initial compile has explicit missing-void-return warnings recorded; tested binary preserved.

Installed primary Triton AMD driver.py lines303ff and driver.c lines674ff explicitly implement launch_cooperative_grid via hipModuleLaunchCooperativeKernel. New `hc-cooperative-043435` uses that required flag, bounded reusable3phasebarrier and one resident kernel for original4BF16HC stages. Scratch allocated beforegraph, per-invocation synchronization state private. Unlike prior ordinary-launch persistentMoE, residency is runtime cooperative; still no HC benefit claimed before whole82bank numerical, synchronization, resource and timing tests. Candidate unhooked, running/pending state is recorded in progress JSON.


## 2026-12-06 05:06 cooperative HC closed; packed-head QSA indexer

Retained247.770539689puredecodeTPS/4.035992339ms/fullHE158unchanged. Goal500NOTMET. Service not restarted; no newHE. vLLM existing HEADdiff remains invariant.

Original customatomic cooperativeHC (`hc-cooperative-043435`) finished1968checks bitexact residual/norm/output/injection; grids64/128/32 completeHC20.279330/20.263071/20.309572 ->53.888724/46.097511/72.078627us,all0/9wins. Volatileloadpoll (`hc-cooperative-load-poll-043816`)1312bitexactchecks, grid128/64 fullHC20.290388/20.268923 ->48.895235/54.056858us;3phasebarrier cost remained34-37us. Thus repeatedatomicload alone was not the cause.

Official HIP grid primitive linked as devicebitcode into Triton is now verified (`official-grid-sync-v5-retry-045919`):24changedinputgraphchecks; LLIR explicitlycontainsllvm.amdgcn.ds.gws.barrier. Minimal3phasecost32/64/128CTAs31.813333/32.240001/33.600000us versusatomic34.639833/34.719832/35.493334us. Scope is minimalprobe, not actual HC or TPS.

Important integration evidence: installedHIP details/driver_abi.h get_grid_workspace uses ((1 << 32) | 2), undefined32bitshift, yielding ret i32 poison in this_grid wrapper underbothclang17and22. Use official __ockl_grid_is_valid/__ockl_grid_sync directly, matching actual helperprimitive. This avoids the brokenplaceholder and retains officialruntimecooperativechecks. MatchTriton codeobjectversion5, removeHIPfrontendfunctiontargetattributes beforetargetlink, pass explicitextern_libs and @tlcore.extern. Externalbitcodepaths are contenthashversioned: unchangedpath had reusedstaleTritoncache afterlibrarycontent changed; failednocachebarrierprobes are NOTsync/performanceevidence. Build/staticguards check nonpoisonrealbarrier; graphchecks remainmandatory. Everyfailedcompile/link/visibilityattempt retained via official-grid-sync-attempts.json.

Fullofficial-syncHC (`hc-official-sync-050034`)1968changedstridedgraphchecks, allresidual/norm/output/injectionbitexact,zeroerrors. Grid64/128/32 full82bankchain20.258518/20.250388/20.259818 ->52.087105/44.713455/69.758958us,all0/9wins;73VGPR/0spills/8192BLDS. Hardwaregridbarrier does NOT rescue thisresidentfourstageHCdesign. Closedall3cooperativeHCdirections; nohook/noservinggain.

NewdistinctQSAindexerprobe (`qsa-headpack-050606`)packs up to4querytokens x4indexerheads into one16rowMMAC, sharingonekeytile, then sumspositiveheads in originalFP32order. Existingkernel loops4heads with4mostlypaddedMMACs. This targetsactualtrace _qsa_mqa_paged_kernel, not closed sparseattentionGQA tuning. DefaultOFF/unhooked. Require bitexactvisiblevalidprefixscore/native512topk/expanded2051indices underchangingstridedgraphs, mixedreq/badpages/shortcontexts/BF16andFP8, CPUscoreoracle, and complete11bankscore+topk+expandpairedtiming. Synthetic indexerinputs are not capturedrealactivations. Qualifiedrouterproject8 remainscomposableofflinecandidate.


## 2026-12-06 QSA head packing qualified offline; counters recovered after container restart

288 changed-input graph checks passed: exact valid scores/visible, native topk512 and expanded2051 unordered multisets. Native order itself varies. Best full score+native-topk+expand over11 distinct synthetic cache banks:24.133317→22.627863us,9/9 wins, BN32/warps2. Not captured service input; no production hook/TPS.

Hardware counters completed in /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-headpack-counters-051447; see interpretation.json and per-pass raw reports. Old/new formal score HBM14.737333/19.048696GB/s,0.553536/0.715471% of tool peak~2662.4GB/s; CU36.4499/31.9178% is activity only. Padded MMAC BF16 throughput1446.898701/977.291228GF/s, useful QK267.38688/371.370667GF/s from separate compute-pass25/18us, not architecture peak utilization.

Original top-k job qsa-topk-052010 interrupted when container stopped, before any log/status/result. Explicit user-authorized container start at07:48; restored same verified service configuration and retried top-k at07:50. See restored-service-job.json and qsa-topk-retry-job.json, do not infer readiness/result from launch. Stable ascending-ID tie selection can differ from native at tied cutoff, so require selected-score CPU/native oracle, report IDs separately and validate model accuracy before any production hook. Current verified247.770539689TPS remains historical.


## 2026-12-06 08:06 container restored; fresh40 baseline and native top-k candidate

User explicitly authorized starting stopped task container. Started07:48, same retained config onGPU0 restored07:50; health200, HE smoke10/10, certified greedy shadow32/32 with0failures. Fresh same-workload40requests:243.954973040TPS, TPOT4.099117093ms; exclude prefill/firstSSE, keepallrequests,8K/1K/BS1. Historical retained247.770539689TPS/full158/164 unchanged; this is a restored configuration validation, no new optimization claim/fullHEscore. Components ran onGPU7 during portions of baseline; no cross-run gain inferred.

Triton sort/radix432checks and parallel-rank432checks pass specifiedCPU/native score-set oracles, but every timing config slower; rejected for latency. Native plugin-built source copy changes block/sort only; original vLLM unchanged. 1024-thread nonradix variant passes72groups,10.956439→8.503091us,9/9wins. Specialized1024radix8.969758us;128/512radix variants fail all-negative-infinity boundary tests, exclusions preserved. See /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-topk-native-075919/decision.json and build/sourceprovenance.

Combining headpackBN32/warps2 plus native1024 topk with original expand:48groups pass exactscore/visible and selectedSCOREmultiset; complete11-bankchain23.551121→20.448152us,9/9wins. Topk-IDmultiset equal in48/48 and expanded-IDmultiset equal in48/48; boundary-tie IDs may differ. No hook, no model-level precision or serviceTPS result for this combination. Next combine with router candidate only after actual input/quality guards; component13%latency reduction is not13%service gain.


## 2026-12-06 11:12 installed candidates and matched A/B in progress

Container was stopped again at10:08:25 local, exit137/OOMKilled=false; cause undetermined. Started10:52:42 under existing explicit user authorization. Plugin-only candidate hooks added, defaultOFF: --qsa-headpack-native (packed16row score BN32/warps2 plus qualified native1024thread/mode4 topk) and --router-project-quant (qualified M3/Group32/parallel-route/joint-MoE contract only). Unsupported shapes retain original functions. --qsa-live-diagnostic retains bounded graph input references only for explicit idle-worker validation; no cached predictions or outputs are reused. Rebuild tool tools/build_qwen4_qsa_topk_native.py owns native build entirely inside plugin, source provenance preserved.

Installed wrapper passed96 changed-input graph checks acrossM1/3/4, BF16/FP8, positionsint32/int64, invalidrequest/pages/short/zerolength/mixedinputs. Evidence qsa-installed-hook-110106. Fresh baseline after startup: HE10/10,40samefixedreal8K/1K/BS1 requests244.835490437puredecodeTPS/TPOT4.084375179ms,rounds246.835990820 and242.867155768. No concurrent GPU experiment during formal rounds. Combination service now initializing; no candidate TPS/quality claim yet. A/B driver headpack-router-matched-ab-105940. Goal500unmet. vLLM HEADdiff invariant032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b verified before edits.

New distinct OFFLINE mechanism: move FP32 Q/K normalization into the QKV-conv producer (BN128), preserving its BF16 conv cut, with prepared gate consumer; no extra launch. This removes normalization repeated pervalue tile. gdn-qknorm-producer-111202 launched on idleGPU7 during candidate initialization, not during baseline formalmeasurement. Requires fullchain originaloutput/conv/SSM bitexactness before timings. No production hook.


## 2026-12-06 11:29 retained installed QSA/topk/router combination

Fresh matched40real8K/1K/BS1 baseline244.835490437TPS/4.084375179ms -> combination248.636399070TPS/4.021937270ms (+1.552434%). Candidate rounds248.582725505 and248.690095819TPS; all40requests retained, no concurrent GPU probe during either baseline/candidate formal rounds. HE10/10, full158/164. Actual captured M3 FP8 inputs after shortsmoke and dedicated8Kwarmup: visible/scores/expanded-IDmultiset exact. FullHE had overwritten metadata with shortrequests, so the first8K-length assertion failed; preserved posttrace-attempt1-status.json and reran with explicit8Krequest. This was diagnostic ordering, not a numerical failure. New prose/code traces and operator rankings in `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/w8a8-headpack-router-candidate-111125`;982kernels/step,code summed profiled10.250689375ms, not unprofiled step latency. Trace verifies41router_project_quant/finish_router perstep and new packed-score/native1024topk. Source-only and vLLM HEADdiff invariant preserved; no commit/push. Retained pointer updated; goal500NOTMET.

Two unhooked probes: GDN QK-normalization producer hit2.98e-8 FP32 state mismatch on first strictcheck (output/conv exact), so not qualified/no timing. HC originaltwoaxis norm launch alternatives1/2/8warps completed1512checks over84actualnormbanks but11/17/13 norm-output cases fail bitexactness respectively; no timing or serving hook. Do not call either a precision pass.

New distinct cache-scheduling candidate in gdn-output-prefetch-112813: read-only current output weight on side stream during GDN update/norm, then original GEMM; leaves every arithmetic operation untouched. Waits until all formalperf/HE/traces finish beforeGPU7 execution. Three bounded configurations, fulloutput/conv/SSM exactchecks and full GDN+output timing required. Not a retained service change.


## 2026-12-06 11:45 native router finish and prefetch closed

Retained248.636399070puredecodeTPS/full158/164 unchanged; target500unmet. GPU0 servicehealth200 at11:41, vLLM HEADdiff invariant verified. Prefetch gdn-output-prefetch-112813 completed288exactfulloutput/conv/SSM checks perconfiguration: threeconfigs55.8073/55.4681/55.6236 ->75.3228/74.3658/74.2177us. Rejected; no servinghook. No independentstreamtrace was collected, so the slowdown is not uniquely attributed to absentoverlap or bandwidthcontention.

Native wave top8 routerfinish router-finish-wave-114213: initialbuild typo exp2builtin fixed, then mathmatching corrected to originalDPP wave reduction, sequentialcrosswave summation, exp2subnormal expansion and trueFP32division. Finalmode3 passes144strict changedinputgraph syntheticcases acrossM1..4,padding,renorm,ties,largefinite/zero inputs, weights/IDs exact. Threeothermodes failweights. Correctmode singlefinish3.706250->10.350008us, so closed before actualbank/fullMoE timing or servingintegration. No relaxedprecisiongate, newHE or TPSclaim. Firstfailedcompile/math artifacts and source snapshots preserved.


## 2026-12-06 12:07 exact draft head and GDN grouping follow-up

Native uniform INT8 draft-head persistentCTA/vectorload (`draft-head-persistent-115301`)119 full248320-logit changed-graph checks pass over12real target-hidden row slices and5synthetic boundaries perconfig; these are NOT actual draft hidden captures. Quantizer,INT32dot/scales,BF16logits unchanged. Seven configurations all0/7wins; best ordinary31040CTA280.255667us versus251.445071us, persistent best298.591614us versus251.412996us. Rejected, no servinghook/HE.

GDN QK producer diagnosis (`gdn-qknorm-diagnosis-115532`) identifies different compiler reduction layouts: original1Dcontiguous128 uses twowave DPPsum, producer MMAC-slice reshape uses adifferent fourwave tree. Explicit volatile reload frompublishedBF16 (`gdn-qknorm-reload-115725`) corrects all288 original output/conv/SSM changed-graph checks across6banks,2stateprecisions/layouts,strided/null/acceptedmetadata; fullchain42.265137->54.616239us,0/7wins, rejected. Source gate unchanged; original failure retained.

New GDN pairedvalueheads (`gdn-paired-heads-120055`) groups two valueheads sharing oneQ/K, preserving original quant/BA/QKV/conv/norm. Fourwarps passes288exactchecks but42.266585->46.106573us,0/7wins. Eightwarps stops atlayer20/BF16state/strided/tiny1e-20input: output differs4.135903e-25, conv/SSM exact. No timing forfailedconfig. ExplicitoriginalBV32normtree follow-up pending in `gdn-paired-ordered-norm-120657`; not servingqualified.

Clockconditions read-only: GPU0..6manual1350MHz, GPU7auto/idle600MHz, allmclk875/fclk1300, toolmaxpackage800W. No clock/profile/power setting changed. FormalserviceGPU0 and offlineGPU7 results remain separate. Retained248.636399070TPS/full158/164,500NOTMET.


## 2026-12-06 12:28 cache control and current MoE counters

Retained248.636399070puredecodeTPS/full158 unchanged,500NOTMET. GDN explicit orderednorm gdn-paired-ordered-norm-120657 still fails outputexactness (layer4/BF16state/strided/tiny,2.64697796e-23);conv/SSMexact, no timing, rejected.

MoE splitgate/down grouping and weight-cache policy initial apparent61.207925->58.905267us32/32wins did NOT reproduce: independent192real+32boundaryexact follow-up58.210599->59.498600us0/32wins. Same-process768exact controls showed compilation-path noise. Matching idleGPU6 existingmanual1350MHz(no setting change): unchangedcontrol57.453901->57.665325us;down16 57.445638->57.450086us15/32wins;down16cg57.475487->58.163104us2/32wins;both32cg57.423425->58.421517us0/32wins. No reproducible gain, no servinghook/newHE/TPS.

New memory/compute/util/xprof passes complete in moe-current-down16-counters-122125. All4manifests and filteredformalrows4..7 checked. interpretation.json preserves per-pass metrics and physicalGPU6scope. RetainedgateHBM1407.437414GB/s52.863485%,retaineddown1023.055385GB/s38.426059% oftool2662.4GB/s. CUactivity68.2983/55.6294% is not useful arithmetic peak utilization; matching vectorINT8 denominator unavailable. Neither saturates toolHBMpeak. Independentcold actualinputreplay, NOT online counters or throughput.

New offline M4 Group32/routerfusion screen started: previous formalMTP3v3 predates these M3-only optimizations. Newmodule separately extends candidate toM4, original productiongates unchanged. Sixactualcheckpointbanks but syntheticM4inputs only; exact graphchecks and wholeMoEablation before deciding whether actualM4capture/servingtrial justified.


## 2026-12-06 12:43 M4 and QSA instruction-path screens

M4screen v2:192changedgraph fullMoE+64boundarychecks exact over6actualbanks/syntheticM4inputs,not captured realM4hidden. Original77.555984us;Group3277.970650us3/16wins;router+Group3278.829316us0/16wins. No reason to repeat formalMTP3 yet,nohook. Initial screen incorrectly nested graph replay inside parentcapture;emptygraph0.3us timings INVALID,original artifacts/decision preserved;v2 directly captures operatorcalls.

QSA conditional exactFP16QK:120changedgraphchecks exact acrossM1/3/4,FP8/BF16,strides,invalidmetadata,tiny/largequeries,all-invalid. BF16 queries useFP16 onlywhen exactlyrepresentable;fallback original otherwise. Full11bank sparse+merge53.039930->78.927192us0/9wins;outerbranch hoist53.139887->75.896214us0/9wins. StaticFP16 economic upperbound on restrictedrepresentablequeries also53.243577->73.488999us0/9wins,while unchangedsourcecopy53.125387us. Thus checking/branch overhead alone doesNOT explain regression. Allclosed,nohook/HE/TPS.

Matched actualM3/FP8/2051/page2176 resourceprobe qsa-fp16-qk-diagnosis-124058:original/copy234VGPR0spills16384BLDS2988staticinstructions;staticFP16236/0/4324;guarded256/30/4955;hoisted244/0/7127. Preserve fullTTIR/TTGIR/LLIR/ISAandconstants. Staticinstructioncounts are NOT dynamic hardwarecounters/utilization. NewdistinctlateVload candidate keeps original QK/PV math, aims to shorten K/V live ranges; pending qsa-late-value-job.json.


## 2026-12-06 12:56 final midday follow-up

Delayed V load passes120changedgraphcases exact;actualM3FP8 registers234->220,0spills,16KiBLDS. Complete11bank sparse+merge53.061772->53.687226us0/9wins,closed. Lower register count alone was insufficient.

Distinct explicit approximate dualFP8QK computes two scaledFP8queryparts against originalFP8K,originalsoftmax/PV/merge.120cases pass original existingQSAatol.004/rtol.008,maximumNRMSE recorded percase;not anexactqualification. Original53.050865->60.269036us0/9wins,closed. Sharedaccumulatorfollowup120checks passes samegate,maxNRMSE.0002252783,53.096305->60.150840us0/9wins. SingleFP8partfails originalgate(maxabs.046875,1729/4096elements in failingcase),no timing. No accuracygate loosened,allunhooked,noHE or servingTPS. InitiallaunchGPU6idle-memoryguardblockedstart;freshscanfreedthenretry,nootherprocessstopped.

SamephysicalGPU6 vectorinstruction calibration moe-gpu6-dot4-reference-125322:8configs allcheckexact outputs;best measured register-residentdot4 reference41.210635TOPS. Counterbefore/referencebefore/clocksbefore/after allagree1350/875/1300/1200MHz;existingmanualsettingunchanged. Originalretainedgate3.538944TOPS=8.587453%ofthisempiricalreference;down2.696338TOPS=6.542821%. This is NOT architecturalpeakutilization or onlinewholemodelcounters;architecturalfraction remainsunquantified. HBM52.863485/38.426059% uses tool2662.4GB/s denominator. See interpretation-with-measured-reference.json with per-pass timings,rawdispatchindices and scope.

No newproductionhook/service restart/formalTPS/fullHE duringthisfollowup. Retained248.636399070/4.021937270ms/full158 unchanged;goal500unmet. Nextbiggain requires a new mechanism that removes actual whole-chain work or launch/bubble overhead; do not repeat closed dtype/cache/warp sweeps or promote componenttimings toTPS.


## 2026-12-06 15:51:41 launch reduction and service recovery



Both retained prose/code traces contain 24 profiled worker steps and 982 kernels/step. Kernel plus GPU-copy union leaves 0.8815%/0.8883% idle within those worker windows. This is profiler-perturbed, excludes frontend path attribution, and is not clean CPU overhead. Three graph launches/step are distinct from 982 eager CPU launches; only 54 native/Triton eager launches/step are observed.

Each step has 24 aten::item calls, median 0.43/0.44 us; no same-thread CUDA runtime API is nested within those calls. Do not interpret every item as a GPU-to-CPU synchronization. Per-step GPU copies: H2D 7 calls/38 bytes/88.19 us, D2D 24/57466 bytes/128.52 us, D2H 4/44 bytes/14.69 us. These durations are profiled; do not add them to GPU idle as disjoint time.

hipEventSynchronize once/step waits on GPU work; its inclusive duration is not evidence of an idle GPU. The one hipDeviceSynchronize over the whole 24-step window is not a once-per-step cost.

## Ranked kernel work in the code trace

| Kernel | Calls/step | Profiled ms/step |
|---|---:|---:|
| `joint_gate_ordered` | 41 | 1.1293 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 12 | 0.7310 |
| `joint_down_ordered` | 41 | 0.6781 |
| `Cijk_Alik_Bljk_BBH_MT16x16x128_SE_AMAS3_BW_DTL0_BL1_DRB16_ALT_KME0_DRMT_NMZ0_ETSP_EPS0_FL0_G...` | 41 | 0.6633 |
| `hc_down_mfma` | 82 | 0.6216 |
| `qkv_conv` | 30 | 0.5750 |
| `hc_up_mix_tiled` | 84 | 0.5531 |
| `packed_dense` | 3 | 0.5119 |
| `_gdn_mtp_update_kernel` | 30 | 0.4795 |
| `_hc_combine_norm_kernel` | 83 | 0.4464 |
| `hc_down_finish` | 82 | 0.4425 |
| `screen` | 1 | 0.2862 |
| `finish_router` | 41 | 0.2532 |
| `router_project_quant` | 41 | 0.2301 |
| `moe_pair_silu_quant` | 42 | 0.2260 |
| `moe_sum_shared` | 41 | 0.2205 |
| `score_headpack` | 11 | 0.1784 |
| `qkv_int8_splitk` | 11 | 0.1735 |

## Priorities and observed outcomes

1. QSA output-clear deletion: exact 96 cases including FP8/BF16, strides, graph input changes, invalid metadata and padding. Full attention implementation preliminary 59.439917 -> 54.266582 us, 9/9 wins. Other allocations remain resident; require original-stride free-card repeat and real-serving A/B before enabling.
2. QSA split-K merge plus sigmoid gate: new offline candidate preserves the attention BF16 store/reload cut and FP32 sigmoid. Stand-alone gate oracle exactly matches torch.compile. BF16 original-stride fixture allocation (194 MiB) failed before candidate execution; compact FP8/BF16 cache fixture passes 96 exact cases. Original serving FP8 stride [25276416,1024,512,1] independently passes 48 exact cases. Whole sparse+merge+gate preliminary 56.559751 -> 55.079833 us, 9/9 wins. Combined clear/gate implementation is qualified and screened separately below. Removing a gate kernel is not by itself a service speed claim.
3. Top-k512 plus index expansion: v1 96 checks exact, 16.663008 -> 17.273917 us, 0/9 wins. v2 reuses each selected block across four expanded indices: 96 checks exact, 16.859380 -> 17.743015 us, 0/9 wins. Complete eleven-bank score+selection+expansion chain. Close both variants; no hook.
4. Native HIP int4-load/dot4 MoE projection: exact 768 real-input/config cases across six checkpoint layers and nine intermediate tensors using a 32-slot fixture containing every selected expert. Full 256-expert fixture blocked on 512MiB allocation. Four whole-chain substitutions all 0/42 wins; gate16 50.82994 -> 59.67000 us, gate32 50.82000 -> 63.56000 us, down16 50.80000 -> 66.97994 us, down32 51.07994 -> 91.52000 us. Fixture compaction is only test infrastructure. Close current implementation; do not deploy.
5. HC down/finish/up and router/project/quant/gate/down chains remain high-frequency fusion targets, but prior cooperative-grid and partial-output approaches failed whole-chain gates. Reopen only for a materially different mechanism. Existing MTP supports GPU decode-metadata update; do not count an existing capability as a new optimization.

## MoE weight-traffic lower bound

The original four hardware-counter manifests agree on the 24 expert IDs and 19 unique routed experts. Shared expert adds one more weight matrix. Gate payload is 41,943,040 bytes and down is 20,971,520 bytes, before scales/activations. Inferred memory-pass HBM traffic is about 42.22/21.48 MB, close to these unique weight payloads.

| Projection | Useful ops/weight byte | Weight-only ideal HBM time | Actual memory pass | Weight-only roof | Useful compute pass |
|---|---:|---:|---:|---:|---:|
| gate | 2.70 | 15.75 us | 30 us | 7.188 TOPS | 3.539 TOPS |
| down | 2.70 | 7.88 us | 21 us | 7.188 TOPS | 2.696 TOPS |

This optimistic cold-weight model uses the tool denominator of 2662.4 GB/s and perfect reuse of duplicate expert weights. It excludes scheduling and all other traffic; it is not an attainable service prediction. Low single-digit TOPS on this workload does not imply the gap to the 41.21-TOPS register-only dot4 reference can be recovered: even the weight-only roof is about 7.19 TOPS. Memory and compute rows are separate profiler passes; their durations must remain separate.

## Recovery automation

The existing watcher scans GPU0 every 120 seconds and restores the previously verified service only below its free-card threshold. A separate pipeline then validates that watcher-owned process, smoke10, two 20-request real 8192/1024 BS1 rounds excluding prefill/first chunk, and prose/code steady traces. No periodic speculation. Do not treat historical health=200 as current readiness. All implementation changes remain in the plugin repository; vLLM diff SHA256 unchanged.

## Combined implementation result

Original QSA implementation plus gate 61.226666 us; clear-only 55.893332 us; combined 54.293250 us. Exact 48 original-stride FP8 cases include padding, zero/invalid request metadata, NaN output sentinels and changing graph inputs. Wins against baseline: clear 9/9, combined 9/9. Combined beats clear-only 9/9. Scope: PRELIMINARY only. Original FP8 page strides, complete QSA implementation plus compiled-semantics gate. Other allocations resident on GPU6, one bank. No serving hook and no service TPS claim.

## Current service state at 2026-12-06 15:51:41

Health=None; watcher={"time": "2026-12-06 15:49:58", "state": "waiting-for-gpu0", "used_mib": 143288, "use_pct": 0.0, "scan_interval_s": 120}; validation pipeline={"time": "2026-12-06 15:51:12", "state": "waiting-for-owned-resume", "watcher_status": {"time": "2026-12-06 15:49:58", "state": "waiting-for-gpu0", "used_mib": 143288, "use_pct": 0.0, "scan_interval_s": 120}}. Historical 248.636399070 TPS is not a current online measurement. No new production hook installed. vLLM diff hash verified unchanged.


## 2026-12-06 15:59:56 retained Inductor gate source recheck

Baseline 61.786582 us; clear-only 56.440001 us; combined 54.466665 us. Combined reduces the complete tested chain by 11.847%. Each comparison wins9/9, including combined versus clear-only. This recheck uses the retained service generated gate kernel source and heuristic metadata, instead of the earlier same-semantics per-head reference gate. Kernel source hash 42cd8ac599fc1e52d346ac3fb2809408a5012c2a6c8cb720d44e1a63f81c9c16; exact gate oracle passed. Local launchers: ['XBLOCK: 1024, num_warps: 2, num_ctas: 1, num_stages: 1, maxnreg: None, ir_override: None']. The new location is freshly autotuned; identical retained service tuning is not claimed. Scope: PRELIMINARY only, original FP8 page stride, same retained generated Inductor gate source and heuristic metadata, fresh local autotuning. Co-resident allocations GPU6, one bank. Not a new serving TPS or proof of same retained autotune choice. No production hooks or service TPS/HE results added.

Artifacts: `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-combo-retained-inductor-gate-155748`. GPU0 restoration/validation still follows its existing watcher; consult live status, not historical health.


## 2026-12-06 21:17 QSA serving integration audit

Fresh40request baseline248.813903266TPS/4.019068014ms; clear246.665169425/4.054078662,12 kernels removed but no serving gain. Initial combo245.941026972 is excluded from fusion assessment: actual model uses fused prepare, initial owner hook excluded it, profiles empty and trace982kernels/step/0fused merges. This is a measured inactive-hook control, not a fusion latency regression. Artifacts preserved in /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-launch-fusion-serving-202531.

Plugin now covers actual fused prepare, preserves its complete indexer/cache transaction and registers both opaque op splitting boundaries on target/draft configs. Both owner fixtures pass256 exact changed-input graph checks; not full-model state evidence. Retry /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-launch-fusion-serving-202531/fused-prepare-retry-211100 requires actual active profiles before benchmark and fused merge kernels in trace, and restores baseline if no useful gain. Goal500 remains active/unmet.

New distinct offline draft-only W4A8 economic screen is prepared, with no production hook. It changes only hypothetical MTP proposal logits; target head is untouched. Deferred GPU launch waits for this serving comparison/restoration to complete. Exactness is against its own INT4 oracle, never against original target logits. Existing target INT4/INT6 interval and exact persistent INT8 draft-head failures remain closed.


## 2026-12-06 evening QSA80requests complete; draft-onlyW4A8 next

QSA actualfusedprepare combo confirmed250.570002838TPS/3.990900701ms over80fixed8K/1K/BS1requests,all1024outputtokens. Baseline248.813903266,+0.705788%observed. Fourrounds249.5064/251.3495/251.7450/249.6946. Bothtraces958kernels/step,12fusedmergecalls/step,0originalmerge,3graphs/step;24kernels removed. Clear-onlyslower; initialinactivecombocontrol excluded.256exactownerfixtures+smoke10/10; no full164repeat for thissmallgain. Earlier158scorebelongs topreviousconfiguration. Goal500unmet/active.

DistinctapproximateprivateMTPW4A8headBN8offline253.264755→201.294810us,7/7wins;group128slower.24full-own-oraclechecks+12private-isolation/fallbackfixturespass. Initialscalar-rdivoraclefailurepreserved; directdivision0differences. RealTARGEThiddenrowchecksare notdraftcapture. DefaultOFF; targetheadunchanged. Servingtrial /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-int4-serving-214302 pendingactualacceptance/smoke40requests/traces/changedinputrefs,automaticINT8restoreonnoend-to-endgain. Notperiodic/syntheticspeculation. NoW4A8servinggainclaimed.


## 2026-12-06 22:07 private W4A8 draft-head trial closed

Full40 fixed real8K/1K/BS1 requests:250.848173488 puredecodeTPS/3.986475110ms, versus preceding80-request250.570002838:only+0.111015%. Candidate smoke10/10; no full164 repeated for negligible gain. Raw MTP counters: prior80requests mean acceptance length2.420785056 (48068accepted/33832drafts), W4A8 2.385695148 (23791/17169). These are full bracketing metric-window deltas including workload warmup as implemented, not per-request clean decode-only acceptance. The lower observed acceptance offsets head savings; do not transfer component20.5% to serving.

Actual24-step traces confirm48W4A8project_packed calls and288QSAmerge_gate calls each. Profiled W4A8 head~388.5us/step plus unrelated packed_dense~15-16us, versus restoredINT8 packed_dense~533us/step(threecalls). These are profiler-perturbed durations, not unprofiled worker-step latency. Both958kernels and3graphs/step.

Actual draft-input provenance gate failed: first16 retained references were startup/dummy graph inputs, all hashes unchanged after real requests. This does not show stale inference data; the collector excluded later addresses. Those tensors are NOT qualified real draft inputs. Collector now retains128 recent addresses and refreshes recency;161-address CPU bookkeeping fixture passes, but no new real-input provenance pass is claimed. Original failed gate, snapshots, source and trials preserved.

INT8 private draft head restored with QSA combo retained. Fresh smoke10/10,40realrequests249.519722939TPS/4.007699224ms; separate new prose/code traces. Current active directory:`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-int4-serving-214302/int8-draft-restored`. Current249.52 versus earlier80-request250.57 is within observed run variation; no new gain claimed. Official latest-verified-experiment pointer kept separate from smoke-only working candidate.

New distinct offline MoE->HC candidate shares one eight-route BF16-rounded sum among2/4HC streams in a CTA, unlike prior repeated per-stream sum fusion. All retained router/Group32/MoE arithmetic unchanged. Strict residual/norm bitexactness before whole-chain timing. First synthetic fixture mistakenly expanded actual8192 norm to32768; corrected fixture uses one2048 stream then explicitly constructs shared/per-stream banks. No candidate arithmetic change for this fixture error. Initial failed artifacts retained. No serving hook.

500puredecodeTPS remains active and unmet. All implementation edits stay in plugin; vLLM diff SHA256 invariant remains032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b. No commit/push or unrelated workload stopped.


## 2026-12-06 22:30 distinct fusion and instruction-path screens

MoE->HC routed-sum reuse passes270bitexact residual/norm checks, including changed graphs/strides/shared-versus-per-stream norms and three real checkpoint banks with captured realM3MoEhidden. HC residual/injection are synthetic fixtures. Bestgroup2/warps8 completeMoE+HC:layer0 63.906585->63.426584us,layer16 62.546665->62.186584us,layer32 62.386582->61.986665us,7/7wins each. Otherfourconfigs regress. Best43registers/0spills/8192Bshared. Keep as a small composable offline candidate; median0.400us perlayer is not a servingTPS result. No owner integration, HE, or servingrestart for this tiny economic gain. Source and first norm-fixture failure retained in`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-reuse-220555/fixture-retry-221010`.

New exactINT8 instruction mechanism: convert INT8 operands to exactly representedBF16, accumulate atmost512integer products inFP32 (worst magnitude8388608), convert each chunk back toINT32 before summing fourchunks.40fullINT32checks against independentCPUinteger matmul pass, including random/extreme/mixed/odd-large sums.768actual-input and384boundary fullMoEchecks pass over six complete checkpoint banks. All24 bank/config timing rows0/7wins:original58.66–62.58us versus candidate100.70–151.30us. Closed, no servinghook. This differs from earlier nativeINT8MMAC and vectorHIP approaches. Compilation failures and fixes preserved. Tested on idle ownedGPU0 residualVRAM, peak813720064bytes; service request counters unchanged, no formalservingbenchmark overlap. Evidence`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-bf16-integer-221822/store-shape-retry-222358`.

Next distinct QSA candidate: QKV projection and indexerQK projection read the same hidden states and join before fusedprepare. Actual eleven QSA bank shapes:W8A8QKV9216x2048 and BF16indexer640x2048. Evaluate graph-captured fork/join of both stream assignments before any owner rewrite; fullprojectionpair timings must include streamjoin. Synthetic changedQSAhidden, not actualcapturedQSAhidden. No online claim while probe pending. Pointer`qsa-projection-overlap-job.json`.

Working service remains QSAcombo+INT8privateMTP2,smoke10/10,fresh40real8K/1K/BS1requests249.519722939puredecodeTPS. Earlier80-request250.570002838 retained as a distinct observation.500notmet. All implementation changes in plugin and vLLM diff invariant preserved.


## 2026-12-06 22:35 QSA parallel projections closed

Corrected graph-capture scaffold uses the actual current capture stream per call, prewarms/reuses an explicit capture stream, and joins sidework to that stream. Initial captureUnsupported was a wrong benchmark stream dependency, not evidence of an unsupported backend or regression.

264changedgraph comparisons pass bitexactQKV and indexeroutputs over eleven realcheckpointbanks,syntheticQSAhidden,M1/3/4,strided inputs and0/.01/1/3scales. All six wholeprojectionpair comparisons0/9wins. M1oneMTPbank27.13->39.08us(indexer-side),27.08->37.33us(QKV-side). M3elevenbanks29.7430->35.3345us and29.7394->34.3697us. M4elevenbanks31.1685->35.4812us and31.2654->34.5491us. Both stream assignments closed; no servinghook. These are independentprojectionpair timings, not fullQSA or servingTPOT. No independentstreamtrace was collected, so the loss is not uniquely attributed to join overhead or resourcecontention.

Idle ownedGPU0 scope,339003392peakbytes; service request counters unchanged. Artifacts:`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-projection-overlap-223013/capture-stream-retry-223421`. Next distinct mechanism to screen is horizontal inputquant+BF16indexerprojection fusion, retaining originalQKV/int8math and complete fusedprepare transaction; strict quant/indexer equivalence before timing. Not an existing optimization or online gain.


## 2026-12-06 input quant and indexer horizontal fusion screening

All six shape/config pairs failed strict BF16 indexer bitwise equivalence; quantized input, scale and QKV remained exact. No timings, HumanEval or serving hook. This does not establish model accuracy failure. Evidence: `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-indexer-quant-223954/ssa-retry-224233`.


## 2026-12-06 23:05 private native MTP vocabulary-prefix experiment

Distinct proposal-only mechanism, defaultOFF HCU_QWEN4_DRAFT_VOCAB_LIMIT=0. The existing learned MTP model computes its normal hidden states; only its private INT8 vocabulary head uses prefix65536/131072/196608. Full248320 output shape retained with excluded proposal logits -inf. Target BF16/certified head and target parameters/method stay independent. This changes proposal distribution and can lower acceptance; it is not periodic/synthetic speculation, and no precision equivalence to the original full proposal distribution is claimed. Prefix is a global experiment setting, not selected from benchmark answers.

Real checkpoint head/synthetic changed hidden:54 includedlogit/mask/argmax checks exact. Seven paired whole projection+fullmask rounds perconfig:full253.7865->77.7466us(V65536),253.6132->141.5733us(V131072),253.6798->205.2932us(V196608),7/7wins each. Idle ownedGPU0,requestcounterunchanged,peak1527719936bytes. This is not online TPS. Owner module fixture12cases x2changedgraph replays, dynamic fullgraph, M3fallback pass; targetmodule/buffers/method preserved. Evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-vocab-225803.

Actual serving trial pending: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-vocab-serving-230440. Same nativeMTP2+QSAcombo, V131072; smoke10 then40fixed8K/1K/BS1realrequests, excludingprefill, rawacceptancewindowdeltas andactualtraces, request-updateddraftreferencequalification. Full164 onlyafter>3pctgain; restorefullproposalvocab ifinvalid or<=.5pctgain. Previous249.519722939TPS remains a historical baseline while the service restarts; do not call it current online throughput during startup.

CPU-only lossless weight feasibility from eight experts each in layers0/16/32/39:entropy6.866..7.303bits/weight. Simple perblock signedrange bitpacking with32bitpointer costs8.03..8.48bits/weight for64..256 blocks; not useful versus8bitstorage. Close that simple representation, not all possible compression schemes. Raw: `moe-lossless-weight-feasibility-2255.json`.


## 2026-12-06 23:17 private native MTP V131072 first serving result

40fixedreal8K/1K/BS1requests,all1024outputs,prefill/firstSSEexcluded:252.922477519TPS/3.953780660ms; rounds251.351617/254.513096. Precedingfullvocab40request249.519722939,+1.363722%observed; earlierfullvocab80request250.570002838 remains an independent reference. Small provisional gain, no new full164 and no confirmed stable1.36%causal speedup claim. Smoke10/10. Greedy outputs differ from baseline (0/40exactresponses), so do not claim bitwise final-text equivalence from private target-weight isolation. Working pointer updated, official last-full-verified pointer preserved.

Raw metric-window acceptance length2.415035377->2.405649850;accepted23999/16960drafts versus23934/17027. Windows include benchmarkwarmup, not cleanper-requestdecodeacceptance. Actual prose/code traces:960kernels/step(2newmaskkernels),2draftmask/step,3packed_dense/step,12QSAmerge/step,3graphs/step. Request-updated privateMTPinput provenance passes for2references; original W4A8 failedstartuprefs remain unqualified and distinct. These2samples are not a population recall guarantee. Actualprivateaudit confirmslimit131072,targetmethodpreserved,sharedBF16parameter. Evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-vocab-serving-230440.

Next offline candidate is an approximate partial-feature screen of ALL vocabulary IDs, perblock selection, then original full-dimensionalINT8 refinement on selectedrows; otherproposal logits -inf. This differs from dropping a fixed half-vocabulary. Exact selectedlogits/mask/uniqueIDs and smallactualinputfullgreedycoverage plus wholechain timing before anyownerhook; no target precision change or periodic/synthetic speculation. Currentservingtrial has finished before componentGPU work starts.500puredecodeTPS remains active/unmet.


## 2026-12-06 23:34 V131072 independent repeat and cascade economics

Independent40real8K1KBS1 repeat254.325916924puredecodeTPS. Combinedall80requests253.622255725TPS/3.942871642ms,all1024outputs,slowrequestsretained,prefill/firstchunkexcluded. Fourrounds are recorded in original/reconfirmation summaries. WorkingQSAcombo/nativeMTP2/privateV131072 remainsprovisional,smoke10passed,no full164forcurrentconfig; officiallastfullverifiedpointer unchanged. Compared precedingfullvocab40request249.519722939,+1.644%observed; compared earlierfullvocab80request250.570002838,+1.218%observed. This is not an interleavedconfigA/B confidence interval. /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-vocab-serving-230440/reconfirmation.

New all-vocabulary proposal cascade firstversion passes32 selectedlogit/mask/uniqueIDs/CPUblock-topk checks plus fullselectioncontrol248320logits exact. Twoactualdraftinputs and6syntheticinputs eachconfig; allfullargmaxcovered in this small sample. FullINT8~252.7us vs cascade164.0/181.4/175.1/192.1us; no ownerhook.

Distinct exact implementation improvement replaces full512sort with partialtopk and matches screenCTA weightpayload to fullhead's baseline tile.40checks pass exactsameproposal logits as firstcascade;4qualifiedreal draft samples from post40/post80 plus6syntheticfixtures,allgreedycovered. Full252.7198->112.9066us(PK512,keep32),prefix141.5199us,oldcascade164.5332us. PK512/keep64=130.8133us;PK1024variants173.3865/191.2265us. All7/7wins versusfullhead; no end-to-endgainclaim. IdleownedGPU0 requestcounterunchanged,peak1527719936bytes. Compiler signed32literal firstfailure and correctedsource preserved. Do not infer broadrecall from4samples.

Next20real8K/128requests are diagnostic privateMTPinput capture ONLY, followed by offline proposalrecall against originalfullprivateINT8head andcurrentprefix control. They are not a newTPSbenchmark or HumanEval run. NoGPUcomponent overlaps formal80requests. TargetBF16/certifiedhead unchanged; nativelearnedMTP, no periodic/syntheticdrafts. Goal500active/unmet.


## 2026-12-06 23:47 cascade recall qualification and bounded serving trial

20diagnostic8K/128realrequests ->40known-privateMTPpointer snapshots changed after their respective requests. Offline originalfullprivateINT8head oracle: cascadekeep32/keep64 each39/40argmaxmatches, currentprefix39/40, differentmisses. Bothcascade variants miss codeinput35/fulltoken97893;prefixmatches thatinput butmisses another. Selectedlogits exact in all80cascadechecks. This is not HumanEval failure or a servingacceptance metric, and no broadrecall guarantee follows from40states. Rawrequesttimings were deliberately excluded from TPSreporting because outputlimit128 isdiagnostic. Noformal80requestGPUoverlap. Evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-cascade-calibration-233821.

Privatecascade ownerfixture12casesx2changedgraphreplays, dynamicfullgraph andexistingM3fallback pass; targetmodule/buffers/method remain independent and BF16weight parameter shared. DefaultOFF HCU_QWEN4_DRAFT_CASCADE=0;512x32 requires INT8draftmode, W4proposaldisabled and fixedprefixdisabled. Runtimeopaqueop only changes M1privateproposalhead; otherrowsretainexistingINT8fallback. No synthetic/periodicdrafts; learnedMTPnetwork still computes eachproposalhiddenstate.

Actualservingtrial pending: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-cascade-serving-234719. Baseline is completedprefix80requests253.622255725puredecodeTPS. Freshcandidate smoke10/40real8K1KBS1requests/actualheadpath/changedinputprovenance/trace/acceptancewindowdeltas. Full164 onlyif cumulativegainexceeds3pct overlastfullHEverified248.636399070; no fullHEclaim untilobserved. Restoreprefix ifinvalid or<=.5pctend-to-endgain. Whilecoldstarting,253.622 is the latestcompletedmeasurement, not a readinessclaim. Goal500active/unmet, vLLM diff invariant unchanged, no commit/push.


## 2026-12-07 00:05 cascade first serving result and GDN rank expansion

Private nativeMTP2 all-vocabulary partial512/keep32/refine2048 head completes40real8K1KBS1requests:255.128307174puredecodeTPS/3.919596422ms,all1024outputs;previousprefix80requests253.622255725,+0.593817%observed,notinterleavedA/Bconfidence. Smoke10/10, no newfull164 because cumulative gain<3pct overlastfullverified248.636399070. Finaltexts0/40exactversusprecedingconfiguration; targetweightisolation isnot text-equivalenceproof. Qualifiedchangedprivateinputs:2. Acceptancelengthwindow prefix2.406474926->cascade2.412381457,includeswarmup. Both24-steptraces actualcascade screen/select/refine2each/step,962kernels/step,QSAmerge12/step,3graphs/step;profiler durationsnotunprofiledstepcost. Retainedprovisionally; independent40repeatrunning afterallofflineGPUworkcompleted. Evidence:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-cascade-serving-234719.

DistinctofflineGDNshort-sequence rankexpansion compares sameinitialstate projections acrossallfourtimes,solvestriangularrankcoefficients,andmaterializesdestinationstates together. Unlikepriorunrolling/prefetch/tilework,it changesFP32association. 80independentCPUFP64algebrachecks and264changedinputallstates/gatedoutputtolerancechecks pass; no bitexactclaim. Actualmodeldimensions/syntheticinputs,notrealGDNcapture. All8wholeupdate+normcomparisonrows0/7wins: baselineM3~15.8-16.3us vs30.4-50.9us; M4~19.9-20.3us vs31.0-51.4us. Metadata110/126/162/101registers,0spills,2/4/8/4KiBshared. No unique rootcause inferred withoutinstruction/counteranalysis. Closedthisimplementation,noownerhook,noHE,noservingrestart. IdleownedGPU0,requestcounterunchanged,peak176414720bytes. Evidence:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/gdn-time-rank-000143.

500puredecodeTPS remainsactive/unmet; onlyplugincodechanged,vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b,nocommit/push.


## 2026-12-07 00:13 independent cascade rejection; scalar GDN closed

Cascadeindependent40requests251.691692639puredecodeTPS. Combinedall80requests253.398348512TPS/3.946355633ms,versusprefix80requests253.622255725(-0.08828%). First40provisional255.128307174(+0.5938%)didnotsurviverepeat. Allfourrounds1024outputs,prefill/firstchunkexcluded,slowrequestsretained. NoUsefulServingGain;rejectcascadeandrestorepreviousprefix131072. Newrestorationstartup/40requestvalidationrunning via cascade-reconfirmation-restore-job.json; do not call historicalTPS a restoredmeasurement untilcomplete. No newfull164. Keeporiginal40resultandaudits,markfinaldecision/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-cascade-serving-234719/final-reconfirmation-decision.json.

GDNscalar-tuple rankexpansionfollowupremoves3Dtimegatherlayouts andmaterializeseachstatesliceindividually. 80CPUFP64algebrachecks,198changedgraph/allstates/gatedoutputtolerancecheckspass. Notbitexact,notrealGDNcapture. All6wholeupdate+normcomparisonrows0/7wins: M3best16.011985->16.815491us;otherM318.759/17.416us. M4best20.003484->22.240484us. Metadata84/129/215registers,0spills,32/64/128BLDS. Original3Dversion2-8KiBLDSand30-51us. Resourcechangeandcostdifferenceareobservations,notuniquehardwarecounterattribution. ISA/TTGIRretained. Closedbothrankexpansionimplementations,noservinghook,smoke/HEunnecessarybecauseeconomicloss. IdleownedGPU0,176402432peakbytes,servicecountersunchanged. Evidence:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/gdn-rank-scalar-000749.

Goal500active/unmet. NextCPU-onlyQSAeconomics:measurecross-validation-positionselectedKVoverlapfromqualifiedreal8Kcapturessafelybeforeproposingcross-rowreuse;sourceinspectionorupperboundisnotakerneloptimization. Do not rerunpreviousclosedpartial-up,MMAC,cache/warp/tile,MTP3experimentswithoutdistinctmechanism.


## 2026-12-07 00:37 restored long tails; ideal cross-row QSA bound

Prefix131072restorationcompleted40real8K1KBS1requests247.408081228puredecodeTPS/4.041905159ms. Rounds240.583759145and254.630858856;smoke10/10;all1024outputs. SavedclientSSEchunksconfirmrequest9first-round154.127869TPScontains204.605/154.756/145.201mschunkgaps,normalmedianchunk~9.366ms. Keepallslowrequests. ClientSSEtimingcannotaloneidentifyCPUvsGPUvsIOcause. No causalregressionorimprovementclaimfromnoisymeans. Both24-steptraces960kernels/step,2prefixmask/step,QSAmerge12/step,3graphs/step. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/cascade-reconfirmation-restore-001006.

DistinctQSAcross-querypackingidealbound:two8headquerygroupsfill16MMACrows,thirdqueryhasusual8activeheads. RequiresidenticalORDEREDselectedindicesandsamerequestwithineachpair. Notgeneralarbitraryoverlap,notpreviousindexerheadpacking. 192changedgraphchecksbitexact,FP8/BF16,originalpage2176and25276416bytestride,stridedqueries,bad/empty/invalidrequest/pagecases. 11syntheticbankscompletesparse+merge+gate:retainedBN64/split16 53.259379936->40.574536179us9/9wins;matchedBN64/split3245.384233648->37.721196810;BN32/split3245.176953980->37.305438157. Nooverlaptest/unioncostincluded;notservingTPS. Metadata234/234/186registers,0spills,16KiBLDS. Peak1122319360bytes,idleownedGPU0,requestcounterunchanged. Keepresearchpendingactualcoverage,defaultunhooked. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-pairrows-002248.

NewRPCqwen4_qsa_indices_snapshotexportsper-layerPERSISTENTtopk_indices_buffer[:rows]onlyonexplicitidlecall;nodynamicactivationreferencecollector,nonewsteadykernel/hook. Target3rows/draft1explicitBS1MTP2scope;pointer/hashchangeacrossknownrealrequestsqualifiessnapshots. Allbuffersmustbeuniqueperlayer. Diagnosticservicecoldstartsameinferenceconfigviaqsa-overlap-diagnostic-serving-job.json. Freshsmoke/40formalrequestswith0.25sread-onlyCPUprocess/schedstats/pressure sampling,then20separate8K/128diagnosticrequestsandsnapshots;128timingsnotTPSreport. Newbenchmarkwall/perfstarttimestampsonlyaddmeasurementmetadata,streaminganddecodeformulaunchanged. Nofull164fornewreadonlyRPC. Noactualoverlapreportuntilbufferscollected.

CompletedphasearchiveD:/archive/qwen4/w8a8/nmz30_bs1_vocab_cascade_gdn_pairrows_20261207_003407,4577filesSHA/sizeverified,zeroomitted,zip27637304bytes,SHA2564b57ee855e386e48547d06ab292df26dbbaf7bbe923043cfac899bb0201642d4. Newdiagnosticfutureoutcomesandthislateauditnotinthatsnapshot; needsupplementaftercomplete. Goal500active/unmet. Onlypluginimplementationedits,vLLMdiffinvariantunchanged,nocommit/push.


## 2026-12-07 00:56 formal40 and real-selection coverage complete

Same QSAcombo/privateINT8prefix131072/learnedMTP2 cold service:40real8K1KBS1 requests, all1024outputs,253.897437586puredecodeTPS/3.938598237ms. Rounds253.974907641/253.820014777TPS. Prefill/firstSSE excluded,allslowrequestsretained,smoke10/10,no newfull164. This is another measurement of the same inference configuration,not new optimization gain. API112615/Engine113403. Fresh24step prose/code traces and kernel rankings saved in/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-overlap-diagnostic-serving-003142.

After formal40/trace,20real8K128 diagnosticrequests produced200qualified target-layer snapshots plus20draft; same per-layer persistent pointer, changed hashes, minimumvalidunique>=1024, all10targetlayers changed perrequest. Original controller incorrectly expected11targetlayers; actualconfig40layers/fullattentionevery4=>10target+1draft. Corrected controller and resumed ONLY20diagnostics without service restart; failure/source/config evidence retained.600target positionpairs:0ordered_equal,0set_equal,median overlap0.7407858063,min0.419921875,max0.92138671875,medianunion2581tokens. These are first3persistent rows after each request,not all active decode positions/steps; terminal partial verification can leave older rows. Identical-selection ideal kernel is unqualified for deployment. General membership/multiplicity-masked union remains separate research.

Read-only0.25s hostsampling900records,medianinterval0.250981s,max0.251471s. Formal40 has onlyone SSEgap>30ms:35.128720ms in first-roundrequest1 afterfirstchunk. Bracketingleader runqueuewait0ms,CPUpressureavg10=0.00. No evidence for a repeated CPU scheduling stall in this run; coarse process sampling cannot uniquely attribute CPU/GPU/network delays or exclude shorter bubbles. Earlier247.408 run's204ms gaps remain real and included.

Generic16384token-bin exacthistogram union:200actual per-layer membership+duplicate-count oracles and4changedgraph fixtures passed. Cost39.6133us(w8),59.0092us(w4),50.4512us(w16),64KiBLDS and spills; exceeds ideal~12.68us attention saving.32768bins requires128KiBLDS>64KiB hardware and aborted remainingprobe; keep partial timings/failure,do not call complete. Close generic fullhist implementation. Native four-token group union is a distinct metadata-only screen now running,not a serving optimization. Goal500active/unmet; vLLMdiff unchanged.


## 2026-12-07 01:23 cross-query union full-chain closure; new deferred-state screen

Native4token-group union confirms group layout and per-query duplicate multiplicity on200actual persistent last-request buffers.4K-bin monolithicmetadata best12.5893us,102regs/0spill/16KiBLDS. Parallel disjoint-range segmentation reducesmetadata to4.605329us (16segments,256bins,4warps),21regs/0spill/1KiBLDS;200actual membership/count oracles and24changedgraph fixtures exact. No GPU data-dependent comparison/copy offloaded toCPU. These are metadata costs,not attention or serving speedup.

Full union+pairedattention+merge+gate tested16configs across two probes,ten actualselected-index banks/synthetic QgateKV at original2176page25276416bytestride. Eachprobe192changedgraph checks passes tolerance (.002atol/.02rtol),72bitexact,12independentFP32 repeated-selection oracle comparisons,maxabs0.001953125. Not bitexact algorithm: sortedunion and log-multiplicity reassociate softmax. First8configs all0/9wins,best52.703976->67.959952us. Followup64/128splits all0/9wins,best52.373302->55.119952us. This reduces but does not remove the loss; do not uniquely attribute it without counters. Close both implementations;no owner integration,restart,HumanEval or servingTPS claim. Ideal identical-selection kernel remains unqualified by0/600actualsamplecoverage. Source,ISA,graphs,fixtures,metrics unchanged and original failures retained.

Distinct CPU losslessINT8 codec: low4/5/6bits plus exception-highbits,128weightblocks,16Bexceptionmask,4Bpointer,4Balignment and rawfallback all counted.96MiBactual weights (eight experts each in gate/up and down for layers0/16/32/39).81exact codec roundtrips including extreme/zero/boundary. Aggregate4bitcodec8.20548bits/weight;5bit8.09220;6bit7.98057,only0.242885%storage reduction. Close before implementing GPU decode. This differs from previous min/max block packing; no target quantization/precision change or bandwidth gain claim.

New offline GDN mechanism is deferred speculative-state materialization,not prior triangular rank expansion: preserve FP32 decays,normalizedkeys,and per-value update vectors; next invocation replays only accepted prefix in the original operation order, publishes base once, runs normal recurrence and saves new factors. Goal is fewer speculative fullstate writes,with replay arithmetic included. Requires distinct previous/new factor banks. No owner/cache/request lifecycle/prefill integration; these are mandatory before deployment, not achieved by a component test. Pluginprobe gdn-deferred-state-job.json now running strictbitwise allstates/output/base checks before complete update+norm30bank economics. Production retains same253.897437586puredecodeTPS/3.938598237ms40request configuration andsmoke10/10;no newfull164. Goal500active/unmet.


## 2026-12-07 01:32 deferred-state rounding repair and small component gain

First deferredGDN probe failed all six configs at secondcycle with~6e-8..1.2e-7FP32state errors,not a servingaccuracy result. Original recurrence consumes decayedstate in a key dot before rank-oneupdate,forcing a float32rounding. Replay lacked that intermediate consumer and allowed a different FMA contraction. Explicit nativev_mul_f32 rounding followed bytl.fma yields120/123bitexact checks;admittedBV16/M3,BV32/M3,andBV32/M4 pass bothcontiguous/strided16cycle allstate/gatedoutput/committedbase tests. Other configs remain rejected; do not say all123pass. Bothinitialsource/failure and explicitrounding retry retained.

Thirtysyntheticbanks actualGDNdimensions128x128x32,full accepted-prefix reconstruction/basepublication/newfactors/update+gatednorm,acceptedprefix2:BV32M3 18.607987960->17.656654119us,9/9wins;BV32M4 21.697320541->20.688652992us,9/9. BV16M3 18.620322148->19.091987610,0/9.0spills. Offline small composable result,not modelinput/servingTPS. DEBUGallstate stores enabled only forqualification;economic statecontract intentionallystoresbase+factors instead of every fullspeculativestate. Ownerintegration must implement lifecycle/prefill/fallback/cachepublication before anycoldservice;noneimplemented. Candidate defaultunhooked. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/gdn-deferred-state-012118/explicit-rounding-012458.

Distinct combination now screened:twofullstatebanks keep priorwindowbase andfinalstate. Onfullacceptance,load exactfinalcheckpoint directly with nofactorreplay;otherwise replayacceptedprefix andpublishbase. Storeonlycurrentfinalstate/newfactors. PerCTAbankflag avoids globalflagupdate race or extra launch; factorbanks remain distinct. Testallacceptedlengths1..T and fullstate/output/basebitwise gates. No owner/servingclaim whilegdn-selective-checkpoint-job.json runs. Production remains253.897437586puredecodeTPS/3.938598237ms over40real8K1KBS1;500unmet.


## 2026-12-07 01:39 selective GDN checkpoint candidate disposition

Selective two-fullstate-bank/factor-combination completes123qualificationchecks,120bitexact;only admittedBV16M3/BV32M3/BV32M4 configurations pass bothstrided/contiguous16changingcycles of allstates/gatedoutput/committedbase. Rejectedconfigs remain rejected. PerCTAstatebankflag has exclusive ownership,distinct factorbanks prevent cross-CTA previous/newkey races;no extra flag-update launch. No prefill/lifecycle/cachemanagement integration or full-model accuracy claim.

Thirtysyntheticbanks atactualmodeldimensions,fullupdate+norm including bankflags/finalcheckpoint/factors and conditional basepublication/replay. M3BV32 accepted1:18.599651->18.181654us9/9wins;accepted2:18.608322->18.669655us0/9;accepted3:18.625321->16.271654us9/9. M4BV32 accepted1/2/3/4 candidate21.468651/21.996651/22.479985/19.303654 versusbaseline~21.71-21.75;onlyaccepted1/full4win9/9. M3BV16 loses1/2,wins3. Allactualservice request counters unchanged;459656192peakbytes. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/gdn-selective-checkpoint-013009.

Saved MTP2 formal40 fullmetricwindows: draftwindows17073,position0accepted14692,position1accepted9184;implied acceptedcount1/2/3 probabilities{1: 0.13945996602823174, 2: 0.3226146547179757, 3: 0.5379253792537926}. Thiswindowincludeswarmup andisnot a clean per-requestdecode distribution. Heuristic weighting ofsyntheticM3BV32 component:baseline18.616256885->candidate17.311652627us;30layersabout39.138128us saved before anymandatoryowner/cache/prefill/fallbackoverhead. Keepas lowpriority composable research;do not perform a complex statecache rewrite for an unproven subpercent wholemodel gain. Productionunchanged253.897437586puredecodeTPS/3.938598237ms40realrequests,smoke10/10,no newfull164.500active/unmet.


## 2026-12-07 01:55:15 paired target-screen / native MTP evidence collection

Latest formal measurement remains253.897437586puredecodeTPS/3.938598237ms over40real8K1KBS1 requests,smoke10/10;no newfull164,no500claim. Previous selection/union/deferred phase capsule now verified locally:D:/archive/qwen4/w8a8/nmz30_bs1_selection_union_deferred_20261207_014008,1246files,zeroomitted,ZIP7834852bytes,SHA256ad62689d9ae3e09855ac17b680bbc0383c7dc4e63a0436af37a43639efac5fd5.

Distinct candidate mechanism:reuse target certified head INT8 screen centers to shortlist private learned-MTP vocabulary,then compute ordinary full-dimensional privateINT8 projections only on admitted IDs. No implementation or benefit claim yet. Existing final-request references do not establish paired same-proposal inputs,so a separate defaultOFF HCU_QWEN4_TARGET_DRAFT_PAIR_DIAGNOSTIC first collects genuine pairs. A singleCTA copies each of two actual private draft hidden states inside their captured graphs; following eager target projection exports the prior target center and draft banks only if exactlytwo interveningprivate head calls occurred. Other counts are explicitly rejected. Perrequest eight earlywindow samples,max80;ten existing real8K prompts,128output diagnostic only. Every accepted item has requestID/epoch and actualgraphcopied inputs;not allstep/populationcoverage. CPUcopies/synchronization and extraGPUkernels invalidate diagnostic timings. Existing targetweights/logits and learnedMTP computation remain independent;no periodic/synthetic proposals.

Service controller /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/target-reuse-pair-serving-014826 automatically restores diagnosticOFF prefix131072 configuration and runs smoke10. Offline recall job waits for this restoration before usingGPU;noGPUcomponent overlapwithformalbenchmarks. Analyze optimisticunionofall3targetrows across token/block shortlists,including staticprefix budget,against currentprivateINT8prefix top1. Strictlygreater rank treats ties optimistically,so it can reject insufficient recall but cannot prove exact shortlist coverage. Metadata/projection economics and actualservingacceptance are mandatory before anyenabled candidate.500active/unmet. Pluginonlyedits,nocommit/push,vLLMdiff invariant retained.


## 2026-12-07 02:42:31 real paired shortlist closure, expert pitch and GPU0 counters

Fresh restored diagnosticOFF serviceAPI161525/Engine162267:40realBS1/8Kinput/1Koutput requests,all1024outputs, puredecode254.339623616TPS / 3.931750727ms. Prefill/firstSSEexcluded,slowrequestsretained,noGPUcomponent overlap. Same-process smoke10reused rather thanrerun;no newfull164. Originalformal40was253.897437586;recent two identicalconfiguration40runs combined80=254.118338241TPS. This is a repeat,not a new optimization gain. Goal500active/unmet;lastfullverifiedpointerunchanged.

Paired diagnostic recovery collected80target-center/two-native-draft-input pairs across10real8K128requests,8earlywindows each,160privateinputs. Exactlytwo interveninggraph-recorded calls qualify eachpair. First32real same-input targetshadows pass interval/candidate-logit/argmaxexactness. Historicalcold-process outputtext equality0/10retained as evidence;it is not a same-input arithmetic comparison. Originalguard failure,8partialpairs andallsource retained separately. DiagnosticGPUcopies/CPUwait timingsexcluded. Pairraw tensors/privatequantizedweights stayin /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/target-reuse-pair-recovery-020212/paired-input-diagnostic/paired-target-draft.

Offline prefix131072private argmax matches fullprivateINT8head160/160inthisearly-step sample only. Optimisticunionof3targetrows has token-shortlistbest158/160below65536budget;block256/keep64/staticprefix16384=156/160. Theseare limitedsample recall bounds,not broadaccuracy or actualacceptancerate. Fullmetadata(topk/sort/dedup)+twooriginal-dimensionalINT8projections,deviceflag0full-prefixfallbackcapacity included:72exact selectedlogit/mask/unique/tie-awaremetadata/fallbackchecks. Two configurations regress279.175806->415.727758us and279.511857->403.343678us,each0/9wins. Close thisimplementation;noownerhook,servicecandidate,HEorTPSgain. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/target-reuse-analysis-020438.

New expert-address pitch changesonlybytesbetweenexpert payloads,allweightsand FP32/BF16arithmeticpreserved. Sixfullcheckpointbanks x32actualsavedrouteinputs x4configs=768wholeMoEgraphchecksbitexact. Baseline/variantus:pad0sourcecontrol58.638624->60.369300(0/8wins),pad25658.673300->58.754626(1/8),pad409658.646634->58.822625(1/8),pad6553658.779958->59.737299(0/8). No usefulgain;unhooked. Attempttoaddcontiguous-copycontrolwasblockedbyourpre-executionguardbecauseprobealreadyran;no source changedbythatattempt. Do notcallthis5configs/960checks. No improvementclaimrelativeonlytoslowerno-opcontrol. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-expert-pitch-021450.

Actualsavedprompt0/layer0/step64independent counters now on SAMEphysicalGPU0. Serialmemory/compute/util/xprof,6qualificationlaunchesthen6formaloriginal/noop/pad256gate/down,1GiBflushbeforeeachformal;12filteredrowsalignedacrosspasses. OriginalgateHBM1453.953591GB/s54.610637pct,down1063.926400GB/s39.961178pct,toolpeak2662.4GB/s. CU66.075205/58.661515pct,VALU25.224958/30.223153pct. EffectiveusefulvectorINT83.905042/2.831155TOPSfromseparatecompute29/20us;architecturalcomputepeakfractionunquantified. MMOPzeroisexpectedforvector dot4. NotonlinecachebehaviororTPS. Original/noopnormalizedISAidentical611gate/551downinstructionsinall4passes,VGPR72/48,spills0,LDS8/64B. Thusnoextra-instruction/spill explanationforthewholechainno-opdifference. Pad256bandwidth1438.21/1039.14GB/salsodoesnotbeatretained. Before/aftermanualclocks1350/875/1300/1200MHzunchanged;noonline successcounterchanged. Raw.perf,text,commands,ISAandinterpretation:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-pitch-counters-023336.

Two fresh24-stepactualtraces both23040kernels=960/step,72graphs=3/step,12QSAmerge/step,2privateprefixexpand/step;zero record_draft/sparse_packedcandidatekernelsconfirmsdiagnostic/candidateoff. Codeprofiletopus/step:orderedgate1131.69,QSA747.23,ordereddown689.77,BF16output651.45,HCdown619.76,QKVconv578.34,HCup566.96,GDNupdate458.58,HCcombine448.51,HCfinish442.35. Kernel-uniongap2.7264pctinfirst-to-lastprofiledkernelwindow;notcleandecodeCPUwalloverheadornotable2xCPUbubbleevidence. Rankingsandrawtraces:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/target-reuse-pair-recovery-020212/prefix131072-restored. No500claimfromprofileddurations.

NextPROPOSEDONLY:checkwhether moving sharedexpertprojectionintoexistingindependentquant/routerproducer groups can remove the M3shared branch from routedgate/down and lower register residency,whilepreserving everyquantization/BF16cut andincludingduplicatedquantization/producerresourcecost. This is not implemented/launched/qualified. Do not simplyrepeatclosedmulti-streamoverlap,cache/warp/minortileorMMACsweeps. DeferredGDNcheckpoint andMoE->HCsumreuse remain small offlinecomposablecandidates requiring lifecycle/ownerwork,notacceptedservinggains.

Onlypluginimplementationedited;vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b,nocommit/push. Currentonline head distribution unchangedfromretainedprefix131072/nativelearnedMTP2;periodic/syntheticspeculationforbidden.


## 2026-12-07 02:54:43 shared-expert producer and split-launch economics

Working configuration unchanged: BS1 real8K/1K native learnedMTP2, recent80 puredecode254.118338241TPS, latest40=254.339623616 /3.931750727ms,smoke10/10,no new full164. Prefill/firstSSEexcluded. Goal500 active/unmet.

Horizontal shared-expert projection into existing quant/router and pairedactivation producers implemented and closed. GateVGPR72->46,down48->30,all0spills. ProducerupVGPR101(BN16)/189(BN32),producerdown60(BN32)/75(BN64). Complete six-bank realcheckpoint chains with duplicatedquantization/packing/producercosts: moveup59.745291->63.106624us; movedown57.670633->60.739958us; both16/32 57.786633->64.713275us; both32/64 57.806616->71.683943us. All4admittedcandidates0/8pairedwins. Control59.711958->59.711951us.192bitexactchangedrealinputchecks perconfig,960total includingcontrol. First run stopped on TritonSSA q int8/uint32typecollision after384checks; originalsource/log/failurepreserved. Retry renamed onlynewpacktemporary,then576checks passed. Initialfailedcontroller has no postmetricsaudit; completedretry countersunchanged. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-shared-producer-024851; retry:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-shared-producer-024851/distinct-ssa-retry-025031.

Separate serialsharedprojection control removesduplicatequantizationandstill lowersroutedVGPR46/30,butcountsadditional1or2launches. Fullchains up57.785299->60.505291us,down57.822634->62.677301us,both57.810633->63.133282us,all0/8wins.576wholeMoEbitexactchangedinputchecks across6fullbanksx32realpositionsx3configs. Servicecounterunchanged. Closed,noownerhook,norestart/noHE/noTPSgain. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-split-shared-025233.

Nextdistinctresearch:retainoriginaljointgridandalllaunchesbutlimitsharedtokenloopstaticunrolling. This may avoidnewproducer/seriallaunchcostwhileloweringlivevalues. Fourconfigscontrol/gate/down/both now in moe-shared-loop-job.json; not qualified or serving gain until actual results.


## 2026-12-07 03:02:29 shared token loop independent recheck closes

Same256x25/64x25jointgridsandlaunchcount, onlyreplace sharedtokenstaticunrollingwithtl.range(loop_unroll_factor=1). First6fullbanksx32changedrealinputpositionsx4configs=768wholeMoEbitexactchecks:control58.438633->58.455967us;gateonly58.450633->58.005301us8/8wins;downonly58.515967->58.217300us8/8;both58.479966->58.807966us0/8. Independentnewprocesssame6banksand32realpositions/controlplusgate/down576bitexactchecks, all32positionsmeasuredalternatingeach:control57.074641->57.107983us16/32;gateonly57.169325->57.973325us0/32;downonly57.191992->57.646641us0/32. Initialtinybenefitdidnotrepeat;closed,noowner/noHE/noTPSgain. GateVGPR72->73(notlower),down48->46,0spills; compilerISA/LLIR/TTGIR/staticcountsretained,notdynamicutilizationevidence. Bothcontrollersservicecountersunchanged. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-shared-loop-025400; independent:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-shared-loop-025400/independent-recheck-025634.

DistinctHCup-output-to-nativeINT8quantfusionnowoffline hc-up-quant-drain-job.json. OriginalupMMAC/BF16mix preserved; lastcompletedCTAperformsoriginaldensequant, hierarchicalnonspinningacqrelarrivalsandmonotonicpersistentint64countersavoidresetlaunch. Includesallcounter/resourcecost. Requires exactoutput/INT8/scale repeatedchangedgraphproof, strided/M1/M3/M4,82fullHCweightbankrotatedchainbeforeanyownerconsideration. Notyetqualifiedorservinggain. Workingrecent80puredecode254.118338241TPS,latest40254.339623616,smoke10/10,no newfull164,500active/unmet. Allimplementationchangespluginonly.


## 2026-12-07 03:08:53 HC output-to-quant fusion closes after complete-chain checks

OriginalHCupmixMMACgrid256/BN8/two-warps preserved. Publishallwavesstores then acqrelarrival; finalCTA performs dense native dynamicINT8quant onBF16output. Tried16/64hierarchicalgroups and256singlecounter. M1/M3/M4 xcontiguous/strided x6scales x6actualHCcheckpointbanks=216checks/config,648total,eachthreechangedgraphreplays;output/INT8/scalesallbitexact. Inputs aresyntheticresidualswithactualcheckpoint-derivedlowrank,notcapturedmodelHCactivations. Complete82weightbankup+nativequantcost:group16 9.918042->10.578724us;group64 9.923505->10.591209us;group256 9.919210->10.066722us;all0/9wins.60VGPR/0spills/8192BLDS. Explicitpersistentint64monotoniccounters,notactivationcache;noresetlaunch. Artifact:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hc-up-quant-drain-030142.

Bounded32bit singlecounter256 variant reset byfinalCTA afterallarrivals,serialstreamreplayonly.216additionalbitexactchecks andzero-resetcounteroraclepassed. Same82bankcompletechain9.917651->10.369164us0/9wins,same60VGPR/0spills/8192BLDS. No hiddenresetkernel. Artifact:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hc-up-quant-drain-030142/bounded32-counter-030442. Both servicecounterauditsunchanged. Closeboth,noproductionhook,norestart,noHE/noTPSgain. Fewerlaunchesdoesnotalonejustifyretention.

NextdistinctQSAresearch runningqsa-multiplicity-weight-job.json: originalarbitraryselectionmembership preserved,move countweight fromscore+log2(count) toexp2(score-max)*count. Mathematicallysame repeatedselectionsoftmaxbutdifferentFP32/FP16rounding;mustpasssameindependentFP32oracleand.002/.02referencecriteria. Removesinnerlooplogarithms,not arepeatofoldbin/split tuning. Completeunionmetadata+attention+merge+gatetimingisrequired;noneclaimedbeforecompletion.

Workingconfiguration/latestformalresult unchanged:recent80puredecode254.118338241TPS,latest40254.339623616TPS/3.931750727ms,8K1KBS1,prefill/firstSSEexcluded,smoke10/10,currentconfig no newfull164. Goal500active/unmet. Onlypluginimplementationedits,no commit/push.


## 2026-12-07 03:15:23 count-weighted union attention closes; common/private partition screen

Move repeatedtokenmultiplicityfromscore+log2(count) toexp2(score-max)*count;originalselection/membershipand.002atol/.02rtolcriteria retained.192changedgraphchecks(72bitexact),12independentFP32oracles,maxabs.001953125. Complete10bankactualselection/syntheticQgateKV/originalFP8page/stride metadata+attention+merge+gate: BN64/32splits52.457309->78.502623us;BN64/12852.439960->66.574625us;BN32/3252.510635->94.123952us;BN32/12852.483976->63.318626us. All0/9wins,registers249(BN64)/188(BN32),0spills,16KiBLDS. Closed,noowner/noHE/noTPSgain. Rawkernel/TTGIR/numerics/metrics:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-multiplicity-weight-030748. No claim of causalrootbottleneckfromregisters alone.

Distinctcommon/privatefullgroup partition nowqsa-intersection-partition-job.json. Native512topk fullgroupsmustbeunique(aligned4tokenexpansion);negativepadding mayrepeat. Commonfullgroupscomputedwithpairedqueries;privategroupsperquery;threeoriginaltailtokenskept inprivatepath evenifduplicatedinfullgroups,so multisetcontributionspreserved. No countlogarithms orperquerymembershipmaskinsideattentionloops. Requires200real-sourceuniqueadmission+metadataCPUhistogrammultisetoracle,changedFP8/BF16/strided/invalidpage/nativeuniquefullgroupgraphs,independentFP32attentionoraclesandwholechaincostincludingtwoattentionlaunches. Duplicatepositivefullgroupselectionsareoutsideadmittedofflineprofile;nodeployedfallbackorownerclaim. Firstcontrollerfailedbeforeimportonduplicatedprivate_splitskeywordinbenchmarkresultdict;preservedandrepaired,py_compilepassedbefore retry. No servingrestartorprecisionresultfromthatfailure.

ProductionremainsnativeMTP2/privateINT8prefix131072/QSAcombo,recent80puredecode254.118338241TPS,latest40254.339623616;goal500active/unmet,currentconfigurationnofreshfull164. Onlypluginimplementationchanges.


## 2026-12-07 03:18:23 common/private QSA partition closes; six direction phase complete

All200actualsnapshot sources have uniquealignednonnegative native512fullgroups;200metadataoracles/600querymultiset histograms reconstruct original2051selectedtoken multiplicitiesexactly. Originalthree localtailsremaininprivatepath,includingduplicateswithcommongroups. Commonfullgroupsusepairedqueries;privategroupsseparatequeryprograms. Noinnerperquerycount/log/membershipcalculations.192changedgraphattentionchecks(72bitexact),12independentFP32oracles,maxabs.0001220703125,unchanged.002/.02criteria. Nativeuniquepositivefullgroupsonly;nodeployedfallbackfornon-nativefullduplicates,not a generalunqualifiedreplacement. Q/gate/KVremainexplicitlysynthetic;actualselectionbuffersandphysicalFP8cachegeometry.

Complete10bank metadata+commonattention+privateattention+merge+gate fourconfigs:BN64/bin256/common1/private1 52.327959->186.391846us;BN64/bin256/common2/private1 52.313292->157.117208us;BN64/bin512/common4/private2 52.326624->126.847895us;BN32/bin256/common4/private2 52.322626->114.178570us. All0/9wins. Metadata19/26regs,commonattention162..229,private164..229;all0spills,attention16KiBLDS. Firstpre-importduplicatedbenchmarkkeywordfailurepreserved;repairedsourcepy_compilepassedandallactualnumericscompleted. Closed,noowner/noHE/noTPSgain. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-intersection-partition-031213/probe-keyword-retry-031440.

Thisphase materially tested six source-level mechanisms: sharedexpertproducerfusion,serialsharedsplit,sharedloopunrolling(with independentrecheck),HCup-to-nativequantdrain(two countercontracts),QSAcountweightedexp2,andQSAcommon/privatepartition. No acceptedservingchange.3744strictbitexactMoE/HCcasechecks plus384QSAreferencechecks/24FP32oracles (not all384bitexact),600actualquerymultisetmetadataoracles. No components ran alongside formal8K1Kbenchmarks; completedcontrollerrequestauditsunchanged. Earlyfailedcontrollerlogsretainedwithoutpretendingcompletedpostaudits.

UnchangedworkingserviceAPI161525/Engine162267,privateINT8prefix131072/QSAcombo/nativelearnedMTP2,latest40puredecode254.339623616TPS/3.931750727ms,recenttwo80=254.118338241TPS,all1024outputs,prefill/firstSSEexcluded,smoke10/10,currentconfignofreshfull164. Freshhealth200requiredbyfinalizer. Goal500active/unmet. Currenttracepathsunchangedandremainlisted latest-candidate-traces.json. No diagnostic kernels enabled.

Remaining previouslyqualified small research: MoE-to-HC routed-sum reuse~.4us/layer andGDNselectivecheckpointweighted~39us/30layers requireowner/lifecycleintegrationandwholemodelmeasurements. None is a demonstrated500TPSpath; do not repeatclosedkernel/cache/tile/MMAC/loop/sharedstream/union experimentswithout anewmechanism. Prior fullmodelverifiedresult248.636399070 anditsqualitypointerremainseparate; do not transferhistoric158/164to currentprefixconfiguration.


## 2026-12-07 03:23:33 actual packed activation sparsity feasibility screen

Sixfullcheckpointbanks x32actualsavedM3hiddenpositions=192positions deriveexactretainedrouter/quant/orderedgate/pairedSiLUquant,saveqCPUrawtensorseachlayer. Routeddown4608rows/2359296INT8elements:248589zeros=10.5365753pctscalarzeros,butonly1266/589824fourbytepackedinputsallzero=0.2146403pct. CurrentNK128bytecachelinewholezero0/18432. Dense/routedinputpackedzeros14/294912=0.00474718pct. Sharedown302/73728packs=0.4096137pct;packssimultaneouslyzeroacrossall3sharedrowsmean0.00406901pct,importantbecausecurrentjointsharedprojectionreusesloadedweightsacross3rows. OriginalNK128bytewholezerolines0foralldatasets. Aggregatedup/downpayloadskippingboundisnotmeasuredHBMtraffic;duplicateexpert/L2reuse/unmodelledpointer/predicatecostsareexcluded. No TPSgainclaim.

Close existingdot4pack zero-skippingmechanismbeforeweightprepack/sparsekernelimplementation;too littleadmitted4bytepayloadtoskip. Thisdoesnotclaimthatthe10.54pctindividualzerosareunexploitableunderallpossiblebyte-sparselayouts. Changingtoindividualbyte-sparsewouldneedadifferentlayout/computepackingcontractandcompleteeconomicproof. No productionhook/noHE. Controllerrequestcounterunchanged. RawquantizedCPUtensors,192detailedrecords,commands/source/audits:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-zero-pack-audit-032110.

Currentservicehealth200requiredbyfinalizer,API161525/Engine162267. Same workingrecent80puredecode254.118338241TPS/latest40254.339623616TPS,BS1/8K1K,prefill/firstSSEexcluded,smoke10/10,nofreshcurrentconfigfull164. Goal500active/unmet;thisphasehasnoacceptednewservingoptimization. Onlypluginimplementation/sourceedits,vLLMdiffinvariantunchanged,nocommit/push.


## 2026-12-07 compact private learned-MTP vocabulary full-model rejection

New static interval head packs retained private INT8 vocabulary columns once after loading, then performs one original packed projection and one logits-expansion kernel; no extra projection/quantization launch. Target BF16 head remains independent and shared BF16 Parameter preserved. Ranges intentionally change proposal distribution; excluded logits are -inf. 495 complete changed-graph masked-logit/argmax checks over160 actual native private inputs from10 early request windows plus5synthetic boundaries perconfiguration. Prefix114688 matches160/160,141.332392->125.602391us; intervals[0,32768)+[65536,131072) match159/160,141.382389->109.709922us; [0,49152)+[65536,114688) match160/160,141.269885->109.757422us. All16/16 paired wins. Sample is used to screen configurations; not independent general-recall evidence. Initial multi-interval Triton compile failed on repeated constexpr annotation; original log/source retained, renamed to inferred loop constants and reran all495 checks in /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-compact-034158/constexpr-retry-034403.

Private-owner module fixture passed36 configurations, each3 changed graph replays, M1/M3/M4, contiguous/strided, six activation scales, original INT8 fallback and target-module isolation. This is fixture validation, not whole-model exact output or independent accuracy. Evidence:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-compact-034158/constexpr-retry-034403/owner-034551.

Cold full-model compact98304 smoke10/10 passed. Two clean20-request rounds, all1024 outputs, BS1/8192input, prefill/firstSSE excluded: 249.126877924TPS, TPOT4.014018914ms versus last clean40 254.339623616TPS, relative0.979504783. Close this tested configuration; component gain did not transfer. No independent80 or full164 was triggered for a failed performance gate. 0/40 cross-cold output equality retained, not a same-input arithmetic test or proof of target-head mutation. Full metric acceptance windows include warmup, saved separately in acceptance-comparison.json; do not infer a unique slowdown cause solely from the160 early top1 samples.

Restoration to prefix131072 is currently controlled by /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-compact-serving-034827/status.json. Do not claim health/smoke/formal results for the restoring process until observed. Goal500 active/unmet. Previous80 result254.118338241TPS and latest40=254.339623616 remain historical valid measurements while restoration proceeds. No new production optimization retained by this negative candidate.

New MoE-HC graph-fusion owner uses explicit call arguments, not activation/pointer caches, and targets sole direct custom-op MoE->HC combine/norm edges. CPU structural tests:1positive +7negative cases (multiple consumers, parallel, HCcount, kwargs, otherproducer, nonconstant key, intermediary view), unchanged negative graphs and contiguous fake metadata. First CPU test missed HC registration import; originalfailure retained, explicit import fixes fixture registration and retry passes. Actual model config has40layers, PLE only at1-based layer2; skip that nonmatching combine boundary. Current online service does not enable this fusion. A queued6fullbank/32actualM3positions/padding/custom-op-fixture GPU test waits for all serving timings/restoration to finish. Parameter-registry lookup and context in that fixture are explicitly mocked; it cannot prove full-model compiler matches or production owner compatibility. No new TPS gain from this pending work.

Only plugin implementation/source edited; vLLM diff SHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b; no commit/push. HIP_GRAPH_ACCUMULATE_DISPATCH=0, native learned MTP2, periodic/synthetic proposals forbidden.


## 2026-12-07 04:21 compact trial restoration, graph-fusion closure and learned-head precision screen

Prefix131072 restored in a new cold process at /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-compact-serving-034827/prefix131072-restored; freshsmoke10/10, two clean20 rounds253.663542992 and253.839251494TPS, combined40=253.751366826TPS /TPOT3.940865472ms, all1024 outputs, BS1/8192input, prefill/firstSSE excluded. Health200 verified. Currentconfiguration still has no newfull164; do not transfer prior158/164. Goal500 remainsactive/unmet. Compact98304 negative249.126877924TPS stands; no retainedoptimizationgain thisphase.

Actual compact-code trace confirms24steps/23040kernels/72graphs,48compact expansionkernels and0oldprefix expansion. Baseline is same960kernels/step,3graphs/step. Firstnative draft graph packedprojection138.758917->104.679000us, graphsum553.076->519.6365us; secondgraphsum440.681->406.201us. These are perturbed profiler durations, not cleanstep time/TPS; targetgraph sum8321.651->8340.2105us. Clear actualhead path/cost evidence, no unique causal attribution from profiles. Fullresults:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-compact-serving-034827/actual-compact-vs-prefix-phases.json.

Explicit-registry/custom-op MoE-HC fixture:6full checkpointbanks x32actualM3positions x2GPU paddingmasks=384changedgraph residual/norm bitexact checks, plus6unsupported-profile exactfallback checks. Parameter lookup/context are explicitly mocked, HC residual/injection synthetic; not production compatibility. Sixbankrotating completechain370.979706446->377.773046494us, 0/16wins. Close: previoussinglebank~.4us advantage did not survive thisdifferent sixbank completechain. CPU8structuraltests passed, but no ownerenablehook deployed, no actualmodelcompilermatches, no servingrestart/HEfor thisfusion. Source/lint/fake metadata evidence retained:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-graph-owner-040137.

Separate actual-private BF16rank screen:stage0 INT8/fullBF16 top1 matches79/80,stage1=78/80; fullBF16winners allwithin131072prefix. OfflineINT8top4/16/64 plusBF16scores recovers160/160inthisearly-window sample.12independentCPUFP64 selected-row checks pass; no fullFP64-head claim, no measuredacceptancechange. Evidence:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-bf16-rank-041514.

New learnedprivateproposal offlineprototype retainsfull131072INT8screen and refineslocaltop4ofeach512/1024vocabularyblock withoriginal BF16M1 GEMV arithmetic, then emits onlythebestlearned candidate. Remainingproposal logits -inf, so distributiondeliberatelychanges; not acertifiedfullBF16argmax. No periodic/synthetic tokens; targethead independent.330changedgraph/oracle cases:160actualinputs+5syntheticboundaries perconfig, stableCPUlocaltop4 oracle andselectedBF16logit exact;160/160actual fullBF16argmax matches perconfig,3changedfromoriginalINT8. Fullquant+INT8+top4/refinement+expansion included: block512147.529900->156.619906us,block1024147.489876->155.949906us, each0/16speedwins. The extra~8.46us/head may be considered only against measurednativeacceptance; no component speedup claim and no servingquality/TPS result. Candidate remainsunhooked pending private-owner/admission/wholemodel economics. Evidence:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-bf16-refine-041958.

No independentGPU component overlappedformalrequests, successfulcontrollers requestcountersunchanged; early failedTriton/CPUregistration logs retained separately. Onlyplugin implementationedited; vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b; no commit/push. Currentactualservice flags: HIP_GRAPH_ACCUMULATE_DISPATCH=0, nativelearnedMTP2, sharedmulti-streamoff, pairdiagnostic0, staticcompactrangesempty.


## 2026-12-07 04:55:36 learned private BF16 refinement full-model disposition

Owner fixture:36 profiles with3 changed graph replays each, M1/M3/M4, strided/contiguous,6 scales;3 unsupported proposal owner admissions preserve original INT8 prefix. Speculative config mocked in fixture. Target BF16 parameter/method/buffers preserved. New custom op opt-in HCU_QWEN4_DRAFT_BF16_REFINE=1024; greedy draft and no adaptive verification required. No synthetic/periodic proposal.

Clean result /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-compact-serving-034827/prefix131072-restored: 253.751366826 TPS, TPOT3.940865472ms, 40 requests, smoke10/10. Prefill/firstSSE excluded.

Clean result /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-bf16-refine-serving-043007/bf16-refine1024: 252.746268503 TPS, TPOT3.956537147ms, 40 requests, smoke10/10. Prefill/firstSSE excluded.

Acceptance window correction: this client performs both warmups BEFORE metrics-before.prom and samples metrics-after after formal20. Previous helper scope text includes warmup is inaccurate for this source; global published counters may lag boundary sampling. Combined saved windows baseline69.4387725pct/length2.38877545, candidate70.1267085pct/length2.40253417. Slight window improvement is not a serving gain or unique causal attribution. See acceptance-window-contract-correction.json, including client SHA/excerpt.

Retained: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-bf16-refine-serving-043007/prefix131072-restored; reason: BF16-refined proposal did not exceed 0.5pct end-to-end and independent repeat gate. Current measurement 256.914672120TPS. New full164: False; no prior quality score transferred. Goal500 remains active/unmet.

Actual kernel path/phase evidence and honest candidate/restoration result: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-bf16-refine-serving-043007/final-interpretation.json. Phase timings are profiler perturbed, not clean step/TPS predictions. CPU interval budget/ranking refreshed in docs/qwen4_bs1_launch_budget_20261207.md and JSON. No component GPU test overlapped these formal requests. Only plugin edited, no commit/push, vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b.


## 2026-12-07 04:58:04 fresh GPU0 sustained HBM reference

BW1100 / gfx938，64 CU，设备报告L2为8MiB。保持原服务在线但无推理请求，等待正式压测、独立trace和控制任务全部结束后，才运行本次独立采集。前后成功请求计数完全一致。

事件计时：1GiB/2GiB随机INT32输入，4/8 waves、4096/16384元素block；图中8个调用，4次replay、9轮事件计时。纯读最佳2074.565 GB/s；copy按读+写payload计算最佳1762.307 GB/s。纯读包含归约到小sink，sink写不计入有效字节分子。另有逐块读归约及完整copy相等检查。

硬件memory计数器为另外的独立进程，只测2GiB，每组2次编译/预热后3次正式调用。20条报告按kernel名、总work-item grid、workgroup和调用顺序严格核对，以下只汇总每组最后3次：

| 模式 | block/waves | HBM GB/s，中位数 | 工具峰值% | 推算工具分母GB/s |
|---|---:|---:|---:|---:|
| read | 4096/4 | 2064.464 | 77.541% | 2662.400 |
| copy | 4096/4 | 1764.635 | 66.280% | 2662.400 |
| read | 16384/8 | 2061.233 | 77.420% | 2662.400 |
| copy | 16384/8 | 1738.917 | 65.314% | 2662.400 |

有效payload、硬件HBM交易字节和工具理论峰值三个口径分别保留，不能替换分母。历史实际MoE gate约1453.95GB/s、down约1063.93GB/s，相对这次2074.56GB/s流式有效参照约70.1%/51.3%，仅作为不同独立采集的粗略参照，不能认定剩余29.9%/48.7%都可恢复，更不能直接推算TPS提升。原工具口径54.61%/39.96%仍保持原样。

数据说明当前流式读可稳定超过2TB/s，gate/down确实未达到这个流式参照。但源代码中的dot4、归约、路由和较小权重窗口，与纯流式读的指令和访存方式不同；下一步需要同路由、同地址映射的访存对照和ISA/资源证据来归因，不能以CU活跃度当有效算力百分比。

xprof文件：/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hbm-sustained-calibration-044645/xprof/231255_python3.12.perf，包含speed_of_light、memory_workload、occupancy。它有独立的多次replay，不当作无profiler的时延。原始memory报告、命令、每次事件时延和调用标签均在/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hbm-sustained-calibration-044645。采集结束后另存GPU0时钟/温度，只是采集后观测，不冒充逐kernel遥测。

当前保留服务最新40请求256.914672120TPS/TPOT3.892342900ms，smoke10/10，没有新增保留优化或新full164。BF16局部重算252.746268503TPS关闭。目标500仍active、未达成。只改插件，无commit/push，vLLMdiff不变。

Machine-readable counter selection: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hbm-sustained-calibration-044645/counter-interpretation.json.


## 2026-12-07 05:10:15 retained MoE same-address memory diagnostic

独立GPU0测试，服务在线空闲，前后请求计数不变；不与正式压测重叠。使用真实保存的一组M3路由（24条路由、19个不同专家），权重、量化输入和scale为合成数据，6套完整257专家权重轮换。保留group32调度、相同expert/token寻址、grid和waves。原投影函数直接从当前插件源AST复制，文件及函数哈希存source-provenance.json。不是新的线上优化。

108个检查涵盖选中地址/INT32归约以及独立INT64点积→FP32尺度→BF16存储的选中输出；未声称完整模型精度。无profiler图事件计时：

| 类别 | 原投影µs | 同地址只读µs | 下降% | 原/只读寄存器数 |
|---|---:|---:|---:|---:|
| gate | 27.967479 | 26.464984 | 5.372 | 72/34 |
| down | 17.185823 | 15.844156 | 7.807 | 47/19 |

只读路径保留INT32校验和归约，删除dot4、尺度/路由权重和输出处理，并同时改变寄存器占用，因此差值不是某条指令的独立因果开销。结果说明即使删掉这些计算，当前寻址/调度形态仍有较高耗时；不能因为纯流式参照超过2TB/s就假设投影一定能直接达到该数值。

独立memory/compute/util采集，每个配置2次预热后3次正式调用，正式调用前1GiB flush。三轮20条目标调用按名称和geometry严格对齐，以下只取各组最后3次中位数。HBM和硬件活跃度分别来自不同采集轮次：

| 类别 | 原/只读 | HBM GB/s | 工具HBM% | CU活跃% | VALU活跃% | MMOP I8 Giops |
|---|---|---:|---:|---:|---:|---:|
| gate | 原投影 | 1453.983 | 54.612 | 65.682 | 25.213 | 0.000 |
| gate | 只读 | 1592.804 | 59.826 | 66.101 | 14.367 | 0.000 |
| down | 原投影 | 1047.512 | 39.345 | 58.059 | 29.498 | 0.000 |
| down | 只读 | 1214.730 | 45.625 | 56.885 | 13.376 | 0.000 |

有效GEMM算力按实际24条路由+3条共享输入、2*M*N*K与无profiler原投影时长计算：gate 4.049 TOPS；down 3.295 TOPS；不是峰值利用率。dot4走向量指令，MMOP I8为0正常；CU活跃度不能当作有效算力百分比。寄存器纯dot4参考41.21TOPS不等于这些访存核可达到的峰值。

xprof包含speed_of_light、memory_workload、compute_workload、occupancy。产物也有初始化/flush/replay，必须按kernel名称和geometry选择目标；重放随机初始化可能改变合成值，不能声称各轮输入逐位相同。原始xprof文件：[{'path': '/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-memory-pattern-050324/counters-050657/xprof/232019_python3.12.perf', 'bytes': 249491}]。

结论：本次对照不支持靠减少dot4/尺度算术就把整机吞吐翻倍。下一项不同的诊断是对比相同20/40MiB有效权重窗口的顺序访存与现有路由寻址，区分小工作量固定成本、寻址布局及寄存器/occupancy影响；这项尚未实现/测量，不是优化收益。不要重复已关闭的tile/cache/MMAC/路由复用扫参。

完整事件样本、108项oracle、源哈希及逐pass字段：/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-memory-pattern-050324；机器可读正式调用选择：/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-memory-pattern-050324/counters-050657/formal-counter-interpretation.json。当前模型配置未改、无新HE/TPS，500目标仍active未达成。


## 2026-12-07 05:18:49 small-window memory diagnostic


Six independent synthetic full weight banks; saved actual M3 route IDs (19 routed experts + one shared). Each configuration has 12 alternating-order graph timing rounds and an all-address integer checksum. Formal serving request counters unchanged. No serving code/config changes or new TPS/quality claim.

| Projection | group32 read us | best grouped us | best duplicate read us | ideal unique read us |
|---|---:|---:|---:|---:|
| gate | 26.455823 | 26.455823 | 25.101657 | 23.183328 |
| down | 15.936656 | 14.699157 | 14.484995 | 13.296662 |

Grouped variants retain the same 25 groups and row checksum mapping; only CTA order changes. Flat variants retain duplicate expert accesses but change reduction granularity. Ideal unique variants precompute the unique-expert list, omit metadata/scatter costs and remove repeated reads. None is a projection kernel. Registers, timing samples and logical/unique payload bytes are preserved separately. Logical payload GB/s is not hardware HBM transaction bandwidth.

The 20/40 MiB unique-window result is below the 2 GiB streaming reference even without arithmetic. This prevents attributing the entire original gap to dot4 arithmetic or assuming the large-stream rate directly applies to each projection. Deployment requires a new mechanism with complete-chain economics; do not simply repeat previously closed group/tile/cache sweeps.

Raw directory: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-window-schedule-051725
vLLM diff SHA256: 032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b


## 2026-12-07 05:30:21 native MTP3/prefix/QSA combination started


This is a new configuration combination, not an isolated kernel speedup. The previous formal MTP3 rejection (228.983539 TPS) used neither prefix131072 nor QSA launch combo; these later changes alter draft work and therefore warrant one bounded whole-model comparison. The old M4 group32/router tile experiments remain closed and are not redeployed.

Candidate: native learned MTP depth3, index sharing enabled, private INT8 draft prefix131072, QSA combo, existing qualified M4 convolution/certified-head admission. Target BF16 head remains separate; no periodic/synthetic proposal. Existing M3-only kernel owners retain their shape fallback. This does not establish M4 eligibility for every M3 optimization.

Preceding configuration: native learned MTP2, same prefix/QSA combination, latest clean40 256.914672120 TPS, TPOT3.892342900ms, smoke10/10. No current-configuration full164 score; historical158 is not transferred.

Run contract: a new cold process; smoke10; two20-request rounds using the saved real8K/1K BS1 client commands, all1024 outputs, prefill/firstSSE excluded, slow requests retained. Trace capture is separate from formal request timing. Only if >0.5pct initial gain, independent clean40 confirmation; retaining also requires independent repeat >0.5pct and full164 >=158. Failed performance/quality/integration gates restore nativeMTP2, smoke10 and clean40/trace. No GPU component test may overlap this controller.

Trace follow-up: correlate all72 graph launches and every kernel, verify prefix-head counts, rank actual M4 hotspots, and report profiler durations separately from clean TPOT/TPS. No prediction of500TPS or gain from a component-only result.

Selective GDN checkpoints remain research: ~39us/30layers in the old synthetic weighted component estimate, before lifecycle/prefill/fallback costs. Current GDN metadata has accepted counts and physical slot IDs but no explicit request-generation tag; reusable slots alone cannot identify a new request. Native GDN ReplaySSM explicitly rejects speculative decoding. A production implementation must establish invalidation and native-state publication across prefill, partial acceptance, padding, batch/shape fallback and request reuse; no private state cache is deployed from the offline fixture.

Trial directory: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/native-mtp3-prefix-serving-052512
Recorded: 2026-12-07 05:30:21


## 2026-12-07 05:50:30 MTP3/prefix combination disposition


Same saved real BS1 8192-input/1024-output client requests; prefill/firstSSE excluded and all slow requests retained. Candidate cold smoke10 passed. Configuration combination, not an isolated kernel gain.

Baseline nativeMTP2: 256.914672120 TPS, TPOT 3.892342900ms, 40 requests.
Candidate nativeMTP3: 239.913649082 TPS, TPOT 4.168166354ms, 40 requests; relative 0.933826189.
Retained fresh process: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/native-mtp3-prefix-serving-052512/prefix131072-restored; 254.363910712 TPS, TPOT 3.931375317ms. Native MTP depth 2.

Formal global counter-window mean acceptance lengths: baseline 2.408208867, candidate 2.597868832. This source performs both warmups before metrics-before; global counter publication can lag window boundaries. These are not exact per-request decode-only acceptance rates and cannot uniquely explain the throughput difference.

Full164 for retained configuration: False. Historical158/164 is not transferred. Goal500 reached: False. No periodic/synthetic proposals. All implementation/tool changes in plugin, no commit/push, vLLMdiffSHA256 032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b.

Actual separate trace graph correlations and all kernels are audited in actual-mtp3-prefix-vs-mtp2-traces.json. Profile durations remain separate from clean TPOT/TPS. Static AST graph quantization calls are in static-graph-quant-audit.json and are not dynamic kernel counts. Original traces are preserved.


## 2026-12-07 06:07:19 indexer closure and greedy rejection fusion

Only change versus the qualified horizontal input-quant/indexer candidate was `acc += tl.dot(x,w)` to `acc = tl.dot(x,w,acc)`, at unchanged BN32/stage1. No broad tile retuning.

Fifteen intermediate checks stopped each M profile at its first strict BF16 indexer mismatch: M1/layer7/std3 maxabs0.0078125; M3/layer3/std1e-20 maxabs1.6543612251060553e-24; M4/layer3/std.01 maxabs6.103515625e-5. Input quantization, scales and QKV remained exact in these cases. This fails the candidate's strict equivalence contract; it is not a whole-model accuracy measurement or proof that each difference harms quality. The gate was not loosened.

Closed before timing, serving hook, HumanEval or model restart. Successful request counters unchanged. Evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-indexer-accumulator-053431. Only plugin source edited; no vLLM changes, commit or push.

One tiled vocabulary argmax kernel plus one sequential prefix/bonus selection kernel replaces the complete native greedy rejection chain (local stats, rejection, resampling, insertion). Original temperature0 acceptance and tie rules retained for finite/-inf logits; only valid sampled prefixes and counts are defined, matching the native uninitialized padding contract. Native learned drafts remain the input. No synthetic/periodic proposal or stochastic-distribution claim.

108 native GPU plus independent CPU comparisons pass across MTP1/2/3, FP32/BF16/FP16, strided buffers, multiple requests, random/ties/all-inf/mixed-inf logits, and every acceptance length; changed graph inputs are checked. Six rotating buffers and twelve alternating graph-event timing rounds per acceptance length:

| MTP depth | accepted | native us | candidate us | wins/12 |
|---:|---:|---:|---:|---:|
| 2 | 0 | 15.037060 | 8.418320 | 12 |
| 2 | 1 | 15.852471 | 9.370401 | 12 |
| 2 | 2 | 19.329552 | 10.107898 | 12 |
| 3 | 0 | 15.587060 | 8.686235 | 12 |
| 3 | 1 | 16.488307 | 9.647901 | 12 |
| 3 | 2 | 17.305808 | 10.643735 | 12 |
| 3 | 3 | 20.565797 | 11.337062 | 12 |

Local argmax64 registers/0 spills/32B LDS; finish11 registers/0 spills/0 LDS. These are offline synthetic component measurements, not end-to-end TPS, model quality or proof of arbitrary-NaN equivalence.

Owner integration fixture:19 negative admission cases,12 native GPU valid-prefix/count checks, non-greedy exact fallback, trace-replay preservation, default-off and idempotent enable pass. The native `_verify` AST is preserved except its sole rejection function call; the native source SHA256 is3441c8576efe208ed69c03101d3c7bc0cc0e945fef7951c284abfea9d2461bef. Existing sampling-parameter processing stays before rejection. Bound serving admission: BS1/MTP2/FP32 3x248320, CPU current-request temperature0, no adaptive verification/cache/block/FLY/watermark/replay/mask. Unsupported owners fall back. No GPU synchronization for admission.

Component evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/greedy-rejection-054329
Owner evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/greedy-rejection-owner-055754
Actual serving trial: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/greedy-rejection-serving-060025

The serving trial was launched, not yet accepted at this snapshot. Its own smoke, clean40/conditional80 and separate actual trace decide retention; no new TPS/full164 claim here. GPU component jobs do not overlap formal requests. Only plugin edited; no commit/push. Goal500 remains active/unmet.


# Launch reduction owner correction and serving combination, 2026-12-07 06:39:02

The first greedy serving attempt admitted only FP32 logits, while the actual model emits BF16. Its smoke10 passed but the new path selected zero calls, so it is an integration failure and not candidate quality/performance validation. The automatically restored configuration completed smoke10 and clean40 at253.782203713puredecodeTPS/TPOT3.940386620ms. Native learnedMTP2, prefix131072 INT8 draft, QSA combo; no new retained-configuration full164 result and no transferred historical158 score.

Bounded greedy admission now allows actual BF16(3,248320) as well as FP32. Actual-size BF16 owner fixture passes12native valid-prefix/count comparisons,19negative guards, unsupported-owner fallback, default-off/idempotent enable and preserved native verifier AST with only one rejection call replaced. This fixture is not whole-model path validation. Original greedy timing table atV248320 usedFP32; do not relabel those timings asBF16.

Drafted/verified metric component passes240native/independentCPU oracle checks. BS1/MTP2 full native event chain21.378664921->2.782878932us,12/12alternating wins; synthetic metadata, not servingTPS. The original owner fixture passed60actual native comparisons but failed a structural proof that expected6native kernels. Trace External id plus CPU scope proves8native kernels: index dtypecopy, gather, compare, bool-to-int64copy, sum, diff subtraction, bonus subtraction, minimum. The failed source/status/raw trace are preserved. Corrected full owner rerun passes60numerical comparisons,8admission negatives, nativefallback, default-off/idempotent enable, two dtypecopy provenance checks and unchanged request counters. Evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/launch-reduction-owner-061318/draft_counts-retry-063049.

The owner parent now completes using the previously successful BF16greedy result plus the corrected count fixture. No numerical tolerance or quality gate was relaxed. Owner directory:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/launch-reduction-owner-061318.

Combination serving test is running under launch-reduction-combo-serving-job.json, after confirming all component processes exited and formal requests were idle. Two default-off plugin hooks enable greedy4to2 and counts8to1. Expected total960->951kernels/step must be confirmed by actual trace. Coldsmoke10, clean40real8K/1KBS1, separate trace and conditional independent40 decide retention. Components do not establish a serving gain. Failure automatically restores both flags off and revalidates.

Next sequential experiment native-mtp-index-refresh-serving-job.json disables cross-draft index sharing at unchanged learnedMTP2, inherits the completed combination's retained recipe, and measures actual indexing cost versus acceptance and puredecodeTPS. It cannot overlap any preceding formal timing or profile.

Only plugin source/implementation edited, no commit/push. HIP_GRAPH_ACCUMULATE_DISPATCH=0, shared multi-stream off, no periodic/synthetic proposals. Goal500 remainsactive/unmet. vLLMdiff SHA256 invariant032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b.


# Actual serving metadata kernel proof, 2026-12-07 06:54:12

This supersedes the expected951total in the earlier owner correction note. The offline owner fixture intentionally used INT32 idx_mapping; native gather therefore needed an INT32-to-INT64 copy, plus the bool-to-INT64 sum copy, yielding8native kernels. Actual GPUModelRunner creates idx_mapping via async_tensor_h2d(...,dtype=torch.int64), so that first copy is absent. Actual native metric chain is7kernels, fused1; greedy rejection is4to2. Actual total960->952kernels/step, 54->46outside graph,3graphs/step unchanged. No extra unknown model kernel was found.

Both real-code and real-prose raw traces prove the same exact name-count differences: add24greedy_local_argmax,24greedy_reject_finish,24draft_verified_counts; remove24each of four native rejection kernels and seven native metric kernels. All other kernel name counts remain unchanged. Each profile72graphs and24steps;23040->22848kernels. Full name differences:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/launch-reduction-combo-serving-061530/kernel-count-assumption-review.json. This is profile structure, not clean timing or hardware utilization.

The first actual combination passed coldsmoke10/10 and two formal20request rounds:258.22522578212454 and256.3014772845601puredecodeTPS, combined40=257.259755210489TPS /TPOT3.887121789344ms. Every request generated1024tokens;8192input,BS1,prefill/firstSSE excluded. A mistaken total951assertion triggered automatic restoration before independent40; it is a statistical validation assumption error, not a numerical or model path failure. Original code/status/error retained; no full164 or accepted new serving gain claimed for that first process.

The queued native-index experiment was explicitly held. Only the exact owned restoration controller and its API tree were stopped before readiness, avoiding unnecessary baseline remeasurement. Fresh retry /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/launch-reduction-combo-retry-064705 reuses the original saved formal commands and historical253.782203713baseline, with coldsmoke10,clean40,two separate profiles and independent40. Structural gate compares all kernel name-count differences against the reviewed actual baseline and also requires952total. This correction does not relax any numerical/quality gate. Native-index experiment now waits for this retry's final result and inherits its retained flags.

Immutable first-stage evidence was archived locally as D:/archive/qwen4/w8a8/nmz30_bs1_greedy_counts_first_serving_20261207_064946,510files hash/size verified. ZIPsha256ca51edd6b1d21b1ed68d36fe6cd3083eb355ce8f9658d8d4684653619de75f17.

Additional unhooked candidate greedy-metadata-job.json is queued AFTER all native-index serving/trace work. It merges sampled/rejected and drafted/verified integer metadata into the already-qualified greedy finish, retaining the tiled vocabulary argmax. Current qualified complete component has2+1+1kernels; prototype has2. It must pass actual BF16/int64 dimensions, native and independentCPU checks, changed graphs, prefill-boundary semantics, placeholder/strided metadata, then paired complete-chain timing. No production owner/cache/state lifecycle modifications; no benefit or quality claim exists yet. This is lower-priority small launch work, not a path expected to double TPS.

Goal500 remains active/unmet. All source changes belong to plugin; vLLMdiff unchanged, no commit/push, HIP_GRAPH_ACCUMULATE_DISPATCH=0, nativelearnedMTP2, no synthetic/periodic proposals. Full164 is configuration-specific and has not been rerun for the current prefix recipe.


# Retained launch reduction combination, 2026-12-07 07:03:10

NativelearnedMTP2, privateINT8prefix131072, QSAcombo, BS1/8192input/1024output. Coldsmoke10/10 and80formal requests, all slow requests retained, prefill/firstSSE excluded. No periodic/synthetic proposals; shared multi-streamoff, HIP_GRAPH_ACCUMULATE_DISPATCH=0.

Previous retained clean40:253.782203712608puredecodeTPS /TPOT3.940386620381ms.

New retained configuration:257.984127896081puredecodeTPS /TPOT3.876207455688ms over80requests, relative1.016557206 (1.655721pct gain). Additional independent40:258.397646778913TPS; clears the same>0.5pct performance gate. Fresh first40 rounds257.95297065055445 and257.1920142579612TPS. The separate first candidate process's257.259755210489TPS/40 is preserved as earlier unconfirmed evidence and is not included in the retained80.

Retained stage:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/launch-reduction-combo-retry-064705/launch-reduction-combo. New hooks are defaultoff and enabled in this service through HCU_QWEN4_GREEDY_REJECTION=1 and HCU_QWEN4_DRAFT_COUNTS=1. Actual audit selected>0; both separate real-code/prose traces have24steps,72graphs,22848kernels (952/step). Greedy4->2, actual INT64-index metric7->1; graph-external54->46, exact name-count difference audited and all remaining name counts unchanged. Offline INT32-index fixture's8native metric kernels must not be substituted for the actual7. Original mistaken951assertion and stopped restoration are preserved, not relabeled successful runs.

This is a small confirmed complete-model gain, not evidence that launch fusion alone can achieve500. Goal500 remainsactive/unmet. No new retained-configuration full164 score exists; historical158 is not transferred. Source/semantics fixtures cover the changed paths, and coldsmoke10 passed; do not claim cross-cold full output equality from these observations. No target model/head precision change in this combination.

Native-index refresh experiment is sequenced after this result and inherits both retained flags. Its extra actual learned-query indexer cost and acceptance improvement are still unmeasured. Unhooked greedy-metadata component waits until that serving/trace experiment ends; no concurrent GPU component timings.

Only plugin source edited; no commit/push. vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b. Original raw profiles remain at the retained trace directory. Profile durations must not replace the80request clean timing above.


# Whole-expert single CTA offline plan, 2026-12-07 07:19:16

New mechanism: one ordinary CTA owns each of24routed and3shared rows, computes full gate/up projection using chunked exactINT32 sums, explicitly retains originalBF16 gate/up/SiLU cuts and shared/routed distinct INT8 quantization, packs its512quantized activation bytes into128register words, then computes the full down projection with its nativeBF16/routeweight/sharedgate boundaries. Only final per-route outputs go to global memory on the normal path. No global activation intermediate, grid barrier, cooperative launch, spin, counter reset or private state cache. This differs from prior scoped per-route teams, which used multiple cooperating CTAs, global intermediates and two scoped barriers.

Expected risk: only27CTAs can underfill64CUs, loop latency may dominate, and shared weights are loaded separately pertoken instead of reusing a single3token weighttile. Removing2launches and intermediates is not sufficient evidence of a gain. Two bounded configurations test the whole new mechanism; no existingtile/cache sweep is repeated. The original exact BF16/INT8 gate remains.

Baseline is current retained low_latency_router_project_quant_candidate.moe with Group32, pairedquant and sequentialBF16output sum, not an obsolete slower MoE. Fullcheckpoint banks at layers0/8/16/24/32/39,32savedactualM3inputs perbank, changed normal and diagnostic graphs, exact intermediate quant/scale/output checks, selected independentCPUINT64 dot-product checks, and zero/tiny/padding boundaries precede any timing. Timing rotates all6banks and12changing actual input pairs, covers complete router/inputquant/expert/output-sum chain, records normal versus diagnostic resources separately. No serving owner is installed.

Queue:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-single-cta-071550. It runs only after the native-index serving/trace/restoration and greedy-metadata component fully end, with no activeGPUtrial and no formal requests. GPU0 only, request counters must remain unchanged. Candidate/probe source is deployed only after the queue prerequisite completes. No numerical/performance/quality outcome exists at plan creation. Goal500 active/unmet, retained prior recipe80puredecode257.984127896TPS. Only plugin modified; vLLMdiff invariant preserved, no commit/push, HIP_GRAPH_ACCUMULATE_DISPATCH=0, no synthetic/periodic proposals.


# BS1 launch reductions and native MTP index refresh, 2026-12-07 07:30:20

Current retained puredecode 256.374779122TPS / TPOT3.900539684ms, 40real requests. Goal500 reached:False. No periodic/synthetic proposals. Fresh quality is configuration-specific; do not transfer historical full164 scores.

## launch-reduction-combo-serving

Candidate /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/launch-reduction-combo-retry-064705/launch-reduction-combo: 257.984127896TPS / TPOT3.876207456ms, 80requests, smoke10.

Retained: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/launch-reduction-combo-retry-064705/launch-reduction-combo. Reason: Cold smoke10, actual path and independent clean80 performance gate passed.

## native-mtp-index-refresh-serving

Candidate /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/native-mtp-index-refresh-serving-063304/mtp2-fresh-index: 256.915744902TPS / TPOT3.892326647ms, 40requests, smoke10.

Retained: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/native-mtp-index-refresh-serving-063304/prefix131072-restored. Reason: Recomputing native MTP index at each draft step did not clear0.5pct plus independent-repeat end-to-end gate.

## Separate actual trace audit

| Directory | Workload | kernels/step | graph-external kernels/step | GPU interval idle % | indexer calls/step |
|---|---|---:|---:|---:|---:|
| greedy-rejection-serving-060025/prefix131072-restored | code | 960.0 | 54.0 | 2.790 | 11.0 |
| greedy-rejection-serving-060025/prefix131072-restored | prose | 960.0 | 54.0 | 2.773 | 11.0 |
| launch-reduction-combo-retry-064705/launch-reduction-combo | code | 952.0 | 46.0 | 2.763 | 11.0 |
| launch-reduction-combo-retry-064705/launch-reduction-combo | prose | 952.0 | 46.0 | 2.768 | 11.0 |
| launch-reduction-combo-serving-061530/launch-reduction-combo | code | 952.0 | 46.0 | 2.761 | 11.0 |
| launch-reduction-combo-serving-061530/launch-reduction-combo | prose | 952.0 | 46.0 | 2.768 | 11.0 |
| native-mtp-index-refresh-serving-063304/mtp2-fresh-index | code | 954.0 | 45.0 | 2.700 | 12.0 |
| native-mtp-index-refresh-serving-063304/mtp2-fresh-index | prose | 954.0 | 45.0 | 2.704 | 12.0 |
| native-mtp-index-refresh-serving-063304/prefix131072-restored | code | 952.0 | 46.0 | 2.767 | 11.0 |
| native-mtp-index-refresh-serving-063304/prefix131072-restored | prose | 952.0 | 46.0 | 2.775 | 11.0 |

Profile durations below are not unprofiled timings, and GPU interval idle is not proven CPU attribution.

| Kernel | calls/step | profile us/step | kernel time % |
|---|---:|---:|---:|
| joint_gate_ordered | 41.0 | 1130.212 | 11.507 |
| _qsa_sparse_paged_gqa_splitk_kernel | 12.0 | 722.588 | 7.357 |
| joint_down_ordered | 41.0 | 675.819 | 6.880 |
| Cijk_Alik_Bljk_BBH_MT16x16x128_SE_AMAS3_BW_DTL0_BL1_DRB16_ALT_KME0_DRMT_NMZ0_ETSP_EPS0_FL0_GRVW2_GSU1_ISA938_IU1_KME_GRCMn2_K1_KLA_LDL1_LRVW2_MAC_MMAC_BW1_MMAC_KM0_MMAC_KME1_NBWB1_NLCA1_NLCB1_OLDSR0_PGR2_PLR1_RK1_SU0_SUM0_SUS256_SVW4_TT2_2_TLM0_ULDSWM0_USFGRO0_USSB0_VAW1_VSn1_VW2_WG8_8_1_WGM1 | 41.0 | 666.772 | 6.788 |
| hc_down_mfma | 82.0 | 620.645 | 6.319 |
| qkv_conv | 30.0 | 571.930 | 5.823 |
| hc_up_mix_tiled | 84.0 | 558.429 | 5.685 |
| _gdn_mtp_update_kernel | 30.0 | 461.196 | 4.695 |
| _hc_combine_norm_kernel | 83.0 | 446.210 | 4.543 |
| hc_down_finish | 82.0 | 443.918 | 4.519 |
| screen | 1.0 | 286.772 | 2.920 |
| packed_dense | 3.0 | 280.724 | 2.858 |
| finish_router | 41.0 | 257.499 | 2.622 |
| router_project_quant | 41.0 | 239.039 | 2.434 |
| moe_pair_silu_quant | 42.0 | 226.078 | 2.302 |
| moe_sum_shared | 41.0 | 220.519 | 2.245 |
| score_headpack | 11.0 | 179.616 | 1.829 |
| qkv_int8_splitk | 11.0 | 174.616 | 1.778 |
| quant_ba | 30.0 | 162.077 | 1.650 |
| _gdn_mtp_gated_rmsnorm_kernel | 30.0 | 161.390 | 1.643 |

Full paths, structural audit, experiment decisions and complete top40 per trace: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/native-mtp-index-refresh-serving-063304/launch-reduction-index-final-analysis.json. Only plugin edited; no commit/push. vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b.


# Exact input metadata and full-MoE fusion disposition, 2026-12-07 07:41:12

Current restored nativeMTP2/prefix131072/QSAcombo/greedy1/counts1 service: 256.374779122 puredecode TPS, TPOT3.900539684ms, 40 actual BS1/8192input/1024output requests, prefill/firstSSE excluded, all slow requests retained. Freshsmoke10/10; no new current-configuration full164, historical158 not transferred. Earlier same-recipe independent80=257.984127896TPS remains historical evidence, not the latest process measurement. Goal500 active/unmet. No source-level optimization from this phase is enabled in serving.

Native MTP index refresh candidate completed40 at256.915744902TPS versus preceding257.984127896TPS, then restored40 at256.374779122TPS. Extra score/index-expand pair is proven by actual trace (952to954kernels/step, score11to12); no repeatable qualifying gain established, not a numerical/path failure. Do not infer a unique slowdown cause, especially given adjacent baseline variation. Native shared indices retained. Full separate trace audit: native-mtp-index-refresh-serving-063304/launch-reduction-index-final-analysis.json.

## Greedy integer metadata composition candidate

288 native/independentCPU changed-graph checks pass. BF16 actual-size vocab248320/int64 indices, other supported dtypes, strided logits/state, prefill thresholds, placeholders, ties/all-inf and all acceptance prefixes tested. Current complete greedy2+sampled/rejected1+draftcounts1 versus fusedgreedy2. Resources finish11registers/0spills. Offline only; explicit output tensors, no owner/private-state cache. Park for composition: the saved~2.8us/step is too small to establish a service gain by itself; no model restart or full164 for it.

| accepted drafts | baseline us | candidate us | wins/12 |
|---:|---:|---:|---:|
| 0 | 11.692487 | 8.790412 | 12 |
| 1 | 12.681656 | 9.813742 | 12 |
| 2 | 13.417070 | 10.592489 | 12 |

## Whole-expert CTA and recomputed output partitions

Both mechanisms pass432 exact whole-output/diagnostic checks each across6actual checkpoint banks,32real M3 positions/bank pluszero/tiny/padding. Each has96selected independentCPU INT64 gate/down dot-product checks, preserving native BF16 cuts, routed/shared quantization and weighted-output boundaries. No native tolerance was loosened. All normal paths0spills. CompleteMoE includes unchanged router/inputquant/outputsum;12alternating timing rounds perconfiguration.

| mechanism | config | CTAs | baseline us | candidate us | wins/12 |
|---|---|---:|---:|---:|---:|
| moe-single-cta | {'kg': 32, 'dn': 128, 'warps': 4} | 27 | 58.026628 | 145.548251 | 0 |
| moe-single-cta | {'kg': 32, 'dn': 256, 'warps': 8} | 27 | 58.067739 | 109.383818 | 0 |
| moe-recompute-partition | {'kg': 32, 'dn': 256, 'warps': 8, 'parts': 2} | 54 | 58.094409 | 92.228830 | 0 |
| moe-recompute-partition | {'kg': 32, 'dn': 256, 'warps': 8, 'parts': 4} | 108 | 58.121079 | 121.607701 | 0 |

Close both tested fusion mechanisms. Whole-expert CTA avoids global intermediates and synchronization but only27CTAs underfill64CUs. Recomputing gate/up+quant perdownpartition raises this to54/108CTAs;the best92.23us still loses to58.09us. Extra duplication, sequential work and resource scheduling prevent launch reduction alone from paying off; these measurements do not isolate one unique hardware cause. No serving owner, extraHumanEval or TPS gain claimed.

## Target input metadata3to1 component

128 changed-graph comparisons against the native expansion->position/seq->sampled/draft token assembly chain and independentCPU oracle. Includes int32/int64 state mapping, multiple requests/nontrivialslots, new-token0/1, partial/zero draft counts, prefill/prompt-tail boundaries, querylength>1024 and full seqpadding/sentinel tails. Sixbuffers,12alternating completechain timings: 6.992495->3.540417us, 12/12 wins. Resources:{'registers': 9, 'spills': 0, 'shared': 0}. Synthetic metadata fixture, not actual full-model performance; no owner or input-preparer branch selected in service. Explicit tensors only, no cache.

The similarly named native MTP draft prepare_prefill_inputs kernel was reviewed and is required even for decode: it shifts tokens/positions, selects accepted last-token indices and resets draft metadata. It must not be skipped merely because its name contains prefill. Identity-logits gather remains only a source-level idea: CPUquery/logit cumulative arrays can establish identity for bounded cases, but inputaliasing, adaptive/PCP/sharded/fastprefill fallback require an owner contract; no serving optimization claimed.

All component controllers waited for formal requests and separate profiles to end, ran sequentially onGPU0, and kept formal success counters unchanged. Only plugin source edited, no commit/push; vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b. HIP_GRAPH_ACCUMULATE_DISPATCH=0, nativelearnedMTP2, sharedmultistreamoff, no periodic/synthetic proposals.

Artifacts:

- greedy-metadata: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/greedy-metadata-065301
- moe-single-cta: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-single-cta-071550
- moe-recompute-partition: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-recompute-partition-073040
- input-prep-fusion: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/input-prep-fusion-073859


# Exact metadata composition and HC operand diagnostic, 2026-12-07 08:10:52

Goal500 active/unmet. The prior retained process measured256.374779122 puredecode TPS over40 realBS1/8192input/1024output requests. Historical same-recipe confirmed80=257.984127896 TPS. Current candidate startup is not a new measured result. No fresh full164 score is transferred from historical configurations.

Default-off plugin owners HCU_QWEN4_INPUT_PREP_FUSION and HCU_QWEN4_STEP_METADATA_FUSION are now wired after existing greedy/count owners. Input preparation preserves native allocation/state management and changes only three admitted GPU helpers into one. Greedy metadata returns per-call tensors through a SamplerOutput subclass; no activation or pointer cache. Counts require matching batch and draft-state objects. Native source SHA contracts are checked before patching, unsupported requests retain native fallbacks. The runner changes only its counts call; no model mathematics change.

Owner fixture:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-owner-retry-075505. 49 native-owner cases and13 guards passed, including changed graphs, input-buffer comparison, stochastic/prefill fallback and stale-batch/state fallback. Request/config/sampling-policy/logprob objects are explicit mocks. Native preparation, InputBatch construction, gather, chunking and rejection execute. This is not full-model numerical quality or TPS proof. The initial missing decode_query_len fixture attribute failure remains preserved in metadata-combination-owner-075259; retry fixes fixture configuration only.

Serving job:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135. Coldsmoke10, clean20+20, separate code/prosetraces, positive owner/handoff audits, actual-name-count delta versus its own baseline. Expected launch savings4/step are a hypothesis until actualtrace comparison passes. Independent40 required for initial>0.5pct result; repeat gate required for retention. >3pct combined gain triggers full164. Failure restores the prior recipe and revalidates. HIP_GRAPH_ACCUMULATE_DISPATCH=0, original native learnedMTP2, indexsharingTrue, prefix131072, existing QSAcombo/greedy/count flags retained; shared streams off, periodic proposals off.

New bounded offline HC hypothesis: swap matrix-multiply operands so the original contiguous weight tensor is the left operand; transpose the result back before the existing BF16/SiLU/gated mixing boundaries. Original storage/tiles/splitK/FP32 sequential partialsum/launchcount stay unchanged. This differs from weight prepacking, grid barriers, quantized approximations and tile sweeps. Only three ablations: down/up/both. Six checkpoint banks, M3/M4, contiguous/strided and four changing scales are checked against the existing entire down/output buffers. Only bitexact-qualified modes receive rotating all82-bank completeprojection timing. Synthetic hiddenstates are explicit; no serving gain or hardware utilization is inferred from component timing. Queue waits for all serving/trace/restoration to end. Current online source hook does not enable this HC candidate.

No commit/push. vLLMdiffSHA256 remains032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b. Only plugin implementation/source changed.


# Exact metadata and HC operand-order phase, 2026-12-07 08:34:29

Goal500 active/unmet. Current retained service:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135/prefix131072-restored; health200. Current formal measurement:257.249903314 puredecode TPS /TPOT3.887270654ms, 40 realBS1/8192input/1024output requests. Excludesprefill/firstSSE; slow requests retained. Quality is configuration-specificsmoke10; no historical full164 transferred.

## Exact metadata whole-model trial

Owner fixture passed49cases/13guards with explicit mocked configuration/policy objects and actual native input/sampler paths. Two default-off owners preserve native fallback and explicit per-call metadata. Serving command and all source retained at/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135. Decision:Exact metadata combination did not clear0.5pct plus independent-repeat end-to-end gate.

Formal results:

- /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135/metadata-combination: 258.255423900TPS /3.872135520ms, 80requests, smoke10/10.
- /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135/prefix131072-restored: 257.249903314TPS /3.887270654ms, 40requests, smoke10/10.

Separate actual trace comparisons contain before/after kernel name-counts and graph counts; profiler durations are not clean TPS. A component saving is not automatically a service gain. Independent40 is required before any retained speed claim.

## HC original-storage operand reversal

Actual82checkpointbanks, synthetic changed M3/M4 hiddenstates; original tiled/splitK projection and all BF16/SiLU/mix cuts are comparison references. Changes only MMAC operand orientation. Tests require full down and full output bitwise equality before timing. No tolerance loosened. Component does not change online service.

Qualification checks:288; numerical failure records:0; qualified ablations:[{'swap_down': True, 'swap_up': False}, {'swap_down': False, 'swap_up': True}, {'swap_down': True, 'swap_up': True}].

| Ablation | M | baseline us | candidate us | wins/12 |
|---|---:|---:|---:|---:|
| down | 3 | 15.750234 | 16.163079 | 0 |
| down | 4 | 15.624866 | 15.891045 | 0 |
| up | 3 | 15.752998 | 16.116087 | 0 |
| up | 4 | 15.624703 | 16.195923 | 0 |
| downup | 3 | 15.754135 | 16.221615 | 0 |
| downup | 4 | 15.630558 | 16.306655 | 0 |

Resources and full paired samples retained at/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hc-operand-order-080835. Timing covers down+finish+up+mix across82rotatedbanks. No actual-model numerical quality, serving TPS, peak-compute fraction or HBM saturation is inferred from these timings. Counter collection is a distinct process and requires explicit kernel/geometry/replay selection.

## Separate M3 hardware counters

# Independent M3 HC operand-order counters

Independent actualcheckpoint layer0 weights/synthetic stridedM3 hidden.2warmups/3formal calls perablation alignedby entire filtered kernel-name/grid/workgroup sequence across3passes. xprofseparate. Onlyfinal3permode retained.

| ablation | kernel | HBM GB/s | tool HBM % | CU active % | BF16 MMOP GFLOP/s |
|---|---|---:|---:|---:|---:|
| retained | hc_down_mfma | 483.078 | 18.144 | 37.397 | 15470.793 |
| retained | hc_down_finish | 14.358 | 0.539 | 1.635 | 0.000 |
| retained | hc_up_mix_tiled | 502.445 | 18.872 | 40.537 | 8065.969 |
| qualified-up | hc_down_mfma | 483.078 | 18.144 | 38.776 | 15728.640 |
| qualified-up | hc_down_finish | 14.983 | 0.563 | 1.544 | 0.000 |
| qualified-up | up_weight_left | 484.189 | 18.186 | 40.366 | 7358.428 |

- Probe manifest down_useful_ops field counts272 outputs and includes12 padding rows; model-useful projection count uses260. Original manifest preserved.
- MMOP BF16 includes M16 instructionpadding, unlike actual M3 model projection count; neither has a verified same-device peak fraction.
- Projection GFLOP/s here uses separate compute-pass profiler time, not an unprofiled kernel event. It is not cleanTPS or a compute-peak utilization fraction.
- HBM GB/s and toolpercent use memorypass; CU/VALU use utilpass; do not combine their times or infer unique hardwarecause.
- 1GiBflush precedes formalhostcalls, but profilerreplay can warmcache. Actual live-model utilization is not measured.


Raw memory/compute/util reports and xprof are under/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hc-operand-counters-081639. Measurements are independent actual-checkpoint/synthetic-activation probes, not live-serving counters. CU activity is not useful arithmetic peak utilization. No verified same-device useful compute denominator is available.

Only plugin implementation/source edited; no commit/push. vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b. Native learnedMTP2; no periodic/synthetic proposals; HIP_GRAPH_ACCUMULATE_DISPATCH=0; sharedstreamsoff. All formal/component GPU work sequenced and successful component request counters unchanged.


# HC norm reload, payload audit and direct register MMAC, 2026-12-07 08:51:37

Goal500 active/unmet. Current retained formal40:257.249903314 puredecodeTPS /3.887270654ms. BS1/8192input/1024output realrequests, prefill and firstSSEchunk excluded; slow requests retained. Currentcoldsmoke10/10. No new full164; historical158 is not currentconfiguration evidence. Health200; no servingrestart for any experiment here.

## Exact RMS scalar/reloaded tile fusion

96 changedgraph checks across6actualHCbanks, contiguous/strided, shared/perstreamnorms, scales0/.01/1/3. Fullresidual/normalized/full-down/mixed/injection bitexact. 82VGPR,0spills,8192BLDS. The implementation ends full2048vector lifetime after RMSstatistics and recomputes128column normalized tiles, avoiding prior tl.gather. This is different from the closed old full-vector normfusions.

82actualHCbanks rotated, complete norm/down/finish/up chain,12alternatingpairs: 20.027466->32.238027us, wins0/12. Closed; removing a launch/reducing spills alone did not produce a win. Zero spills do not prove absence of another bottleneck. Rawsource/TTIR/TTGIR/LLIR/ISA/checks:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hc-norm-reload-083543.

## CPU-only payload and latest trace audit

# Decode weight-payload reference, 2026-12-07 08:41:25

Current retained formal40: 257.249903 puredecodeTPS /3.887271ms. Goal500 requires48.550% less decode time at the same output definition. No new speedup in this audit.

192 earlier actualM3 route positions across6layers: mean16.192708 distinct experts/24 route references; each expert gate+up+down INT8 payload3145728bytes. This is substantially less than24 disjoint experts; cache reuse should not be counted as already avoidable duplicate HBM traffic.

| Selected weight family | main bytes | MTP bytes/call | logical bytes/step |
|---|---:|---:|---:|
| MoE shared projection | 126320640 | 3158016 | 132636672 |
| Attention input projection | 953425920 | 18911232 | 991248384 |
| Other selected 2D projection | 41943040 | 8388608 | 58720256 |
| HC projection | 676331520 | 16908288 | 710148096 |
| MoE routing/gate | 42106880 | 1052672 | 44212224 |
| QSA indexer projection | 26214400 | 2621440 | 31457280 |
| Attention BF16 output projection | 671088640 | 16777216 | 704643072 |

Including extrapolated unique routed weights and two INT8 head payloads:5.806342GB/step. Streaming reference2074.565GB/s.

- Assumed acceptance2.0: reference payload time2.798824ms/step, quotient714.586tokens/s. Not achievableTPS or a proven upper bound.
- Assumed acceptance2.4: reference payload time2.798824ms/step, quotient857.503tokens/s. Not achievableTPS or a proven upper bound.
- Assumed acceptance3.0: reference payload time2.798824ms/step, quotient1071.879tokens/s. Not achievableTPS or a proven upper bound.

Trace/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135/prefix131072-restored/trace/real-code_dp0_pp0_tp0_pcp0_dcp0_ep0_rank0.1796603316287154101.pt.trace.json.gz: 952.0kernels/step,3.0graphs/step; HC21.095% of profile kernel-time sum.

Trace/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135/prefix131072-restored/trace/real-prose_dp0_pp0_tp0_pcp0_dcp0_ep0_rank0.1796603310759828073.pt.trace.json.gz: 952.0kernels/step,3.0graphs/step; HC21.112% of profile kernel-time sum.

- CPU only; no new GPU timing, HBM counter or model request. Existing realroute/counter/trace evidence is reused with attribution.
- Selected tensor payloads are logical weight bytes, not measured memorytransactions. L1/L2 reuse, cacheline overfetch and repeated CTAs change HBM traffic.
- Main40layer uniqueexpertbytes extrapolate only6layers/192savedpositions from an earlier realM3capture; not current40layer online route coverage.
- Shared/fullmatrix weights counted once per invocation; target verifyM3 plus two nativeMTPcalls assumed. Exact dynamic draftshape/cache residency not proven by this accounting.
- KV/gated-state/activation traffic, scale vectors, BF16 target candidate-refinement reads, embeddings/PLE accesses and all arithmetic/launch costs omitted. Some model2D records may have different call frequency. This is a reference payload scenario, not a rigorous hardware lower bound or achievableTPS prediction.
- Reference2074GB/s is separately measured streaming effective payload rate, not tool2662GB/s theoretical denominator.
- Acceptance2/2.4/3 is explicitly assumed for sensitivity, not newly measured per-request decode-only acceptance.
- Trace summedkernel durations are profiler perturbed, can include overlap and are not unprofiled step latency. HC fractions can prioritize research but cannot prove a clean Amdahlbound.


## Direct gfx938 INT8 register MMAC

Local D:/codes/ref/deepgemm-das and tilelang-das supplied the native builtin contract, hashes retained in local-source-references.json. This does not assert installeddependency binary identity. All new native code compiled solely inside plugin/native. Original checkpointNK layout, original INT8weights, no repacking/additional quantization; perexpert leader covers actualmatchingtokens; direct8byte register operands remove LDSstaging/transpose/barriers. Exactly the original INT32 and BF16/SiLU/weighting boundaries are used. Native topk entries must be unique within eachtoken; arbitrary duplicatepositiveids are outside this offline profile.

RawINT32 changedgraphs:18groups including disjoint/full-overlap/padded routes and random/-128/127 operands, independentCPUINT64oracle. Then216changedgraph wholeMoE cases across6actualcheckpointbanks/192savedactualM3positions pluszero/tiny/padding, plus48selectedindependentCPU dot-product checks. Both original and prefetch4 variants passed all these gates.

| design | complete baseline us | candidate us | wins/12 |
|---|---:|---:|---:|
| register MMAC,32column load/use loop | 59.518847 | 166.477124 | 0 |
| four independent loads before four MMAC uses | 57.249953 | 161.148773 | 0 |

Timing rotates6fullactualbanks/12realinputpairs and covers unchanged inputquant/router/pairedSiLUquant/outputsum too. GPU0idleownedservice, no concurrentformalbenchmark/counters; requestsuccesscountersunchanged. Source,commands,compiledbinarySHA and originalfailed/successfulsamples retained:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-register-mmac-084730;/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-register-mmac-prefetch4-084938. No profiler compute/BW fraction inferred from component timing. Source serialload/use dependence is a hypothesis behind prefetching, not hardwarestall proof.

Only plugin implementation modified; no commit/push; vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b. HIP_GRAPH_ACCUMULATE_DISPATCH=0, nativelearnedMTP2, sharedstreamsoff, no periodic/synthetic proposals.

Close both directregisterMMAC mechanisms; no owner or extraHE for this loss. Ordinary tile/warp/prefetch sweeps are not justified by these samples. Continue with a distinct whole-submodule mechanism rather than interpreting low hardwareactivity as a guaranteed gain.


# BF16 register split and MoE to HC statistics, 2026-12-07 09:22:46

Goal500 remains active and unmet. Retained process measurement: 257.249903314 pure decode token/s, TPOT 3.887270654 ms,40 actual BS1 requests,8192 input/1024 output. Prefill and first SSE chunk excluded, slow requests retained. Current configuration smoke10/10; no fresh full164 and no historical full score transferred. Health200. No serving restart or implementation hook from this phase.

## Direct BF16 register split

Native checkpoint NK operands, four-block register prefetch, original128K accumulation association, split4 output/split16 HCdown. Twelve integer-input raw MMAC oracle cases passed. Output plus following native HC combine/norm passed48 original .003 NRMSE boundary cases. This tolerance was unchanged and does not mean bitexact output. Across41 rotated actual output banks and12 alternating rounds, complete output+following HCnorm cost 16.013971674 -> 41.239974945 us, wins0/12. Close this output profile.

HCdown strict bitexact qualification failed in the11th HC case, layer14 mlp HC,scale1. Full down maxabs0.000244140625,mixed0.00390625,injection exact. No HC timing performed. Close this profile too. Whole job has59 stage cases plus12 raw MMAC groups.

Original controller/probe status remains failed because final metrics auditing used a function-shadowed variable. Numeric/timing work had already completed. Separate CPU-only post-execution recovery validated before/after/current success counters, preserved original failure/source/binary/timings, and corrected only canonical probe variable naming. Recovery did not run GPU tests or convert the original status to success. Native compiler warning and original tested binary/build hashes are preserved, no silent rebuild.

Evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/bf16-register-split-085910; recovery /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/bf16-register-split-085910/post-audit-recovery.

## MoE terminal sum and HC tile statistics

The producer computes exact sequential8-route MoEsum, BF16 sum cut, shared add BF16 cut,4stream combined residual and512element tile square sums. The consumer loads four statistics per row/stream, normalizes128column BF16 tiles and uses native HCdown MMAC/split16 finish and unchanged up/mix. It materializes all6 original stage outputs for qualification. This removes a launch but moves normalization work into the down CTAs.

Original and reduction-axis variants both stopped after30 boundary cases: next-layer9 checkpoint perstream weights from MoE layer8,contiguous,scale100. MoEblock/combined residual/injection were exact, one normalized BF16 value differed by0.00390625. No timing or serving integration for either failing variant. Failed input fixture saved by the axis run.

Diagnostic reconstructed the failed fixture using the native two-axis normalization layout: all512element tile statistics were exact, full reconstructed normalization was bitexact. The four-statistic reduction differed: saved CPU FP32 arithmetic matched all12 native row/stream totals with left-to-right ((s0+s1)+s2)+s3, whereas the consumer tree matched (s0+s2)+(s1+s3). Tested FMA on/off and explicit FMA choices did not repair that reduction mismatch. This is a fixed-fixture arithmetic diagnosis, not a general claim about Triton reduction semantics or GPU speed.

The ordered retry first failed compilation because the introduced statistic pointer variable reused a later normalized activation variable name; original failure/source preserved at /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-stats-ordered-091851. Fixed variant explicitly loads four FP32 statistics and folds left-to-right. Full qualification passed360 cases, all6 stage outputs bitexact:144 synthetic boundary cases,192 real saved M3 input positions across6 actual full-MoE weight banks,24 zero/tiny/padding cases. Synthetic residual/injection and next-layer checkpoint HC weights are explicit offline fixtures; layer39 wraps to0 only for this test, not a production owner proof.

Producer37VGPR/0spills/1024B LDS,consumer54VGPR/0spills/8192B LDS. Complete MoE->HCdown/finish/up timing covers all allocations and launches,6 actual full weight banks,12 alternating pairs. Baseline 78.776535061 -> candidate 88.527073463 us, wins0/12, 12.377% slower. Close this statistics-to-normalized-down design; no owner, serving restart, extra HumanEval or model TPS gain claimed. Fewer launches and zero spills did not establish faster complete execution.

Evidence: original /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-stats-090733; axis /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-stats-axis-091219; diagnostic /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-stats-diagnostic-091501; final /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-stats-ordered-fix-092016.

## Read-only clocks

Failed unsupported CLI attempts retained in gpu0-clock-readonly-090038; corrected idle query in gpu0-clock-readonly-090219. hy-smi reports manual,sclk1350MHz at level8,max1350,mclk875,fclk1300,soc1200MHz,power limit800W,idle package154W,edge27/junction32/memory37C. Current reasonIDLE,historyPPT15/thermal0. These idle samples cannot establish under-load throttling or usable1600MHz (supported list has an unnumbered marker but no selected1600level). No clocks,power limits or other system settings modified. No useful compute utilization inferred from CU activity.

Only plugin implementation changed,branch dev/qwen4-35ba3b-bs1-tpot,no commit/push. vLLM diff SHA256 032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b. HIP_GRAPH_ACCUMULATE_DISPATCH=0,native learned MTP2,shared-expert multistream off,no periodic/synthetic speculation. Tests ran sequentially with no formal serving requests and success counters unchanged. Existing retained trace remains the latest formal process trace; this phase produced isolated qualification and timing artifacts only.


# Official vLLM random benchmark, 2026-12-07 09:37:10

User requested a native vllm bench serve rerun. Existing retained W8A8/native learned MTP2 server unchanged; no optimization or library modifications. FormalBS1,40requests,8192input/1024output,randomdataset,range0.0,temperature0,ignoreEOS,seed42. Exact CLI command and parsed Namespace preserved in /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/official-random-bench-093159. Native module entrypoint is equivalent to vllm bench serve. Server served-model-name Qwen4-35B-A3B on127.0.0.1:8000; modelpath is W8A8slimquant,tokenizer is original Qwen4-35B-A3B directory used by current server/client family. Two explicit warmups plus initial client connectivity request are outside the formal40.

| native metric | value |
|---|---:|
| successful formal requests | 40 |
| official output_throughput token/s | 187.297963805 |
| official total_token_throughput token/s | 1685.681674246 |
| official meanTPOT ms | 3.968026917 |
| 1000/official meanTPOT token/s | 252.014419460 |
| official meanTTFT ms | 1407.559198322 |
| official duration s | 218.688976473 |

Official output throughput divides output tokens by whole benchmark wall time, so prefill remains in that duration. Total token throughput additionally counts inputs and is not decode output throughput. Reciprocal meanTPOT excludes TTFT using the native client denominator output_len-1; it is not exactly the prior custom-client first-chunk-token-count convention. Raw perrequest outputs,errors,lengths,TTFT,ITL andlatencies are retained, all40 outputcounts1024 and client inputcounts8192, no omitted slowrows. The official client warns that /tokenize alignment was skipped for the modelpath alias; that warning is retained, not removed. RandomDataset's own local decode/reencode length accounting is used by the official client.

## Earlier workload provenance clarification

Previous257.249903314TPS is measured with a custom streaming client, using20fixed tasks repeated twice:10explanatory tasks and10code tasks, with actual repository source text as long context. It is a constructed workload from real text, not production user traffic or an independent public real-request dataset. Chat template is applied first and tokens are truncated as first4096+last4096; there is no random padding. Temperature0,seed42,ignoreEOSfalse. Its requestprompt hashes were fixed/reused across trials. Calling this only real data was imprecise; the exact provenance and tokenizer/client metric definition must accompany it.

The new native random workload also changes ignoreEOS and the input distribution. Its score must not be presented as an implementation optimization over257.25, and cannot by itself establish the goal of stable500TPS on real requests. All hardware/profiler/otherGPUtests were paused during formal requests. No HumanEval repeated because no inference implementation changed. Postbenchmark runtime confirms learned MTP and no periodic runtime modules; vLLM diffSHA256 032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b; plugin diffcheck passes; health200. Full raw stdout and JSON are preserved for the user.


<!-- hardware-driven-candidates-20261207-v1 -->
## 2026-12-07 硬件驱动备选与官方思路核对

本节只登记候选，不表示实施或新性能收益。主验收：官方 vLLM random、BS1、8192输入/1024输出、temperature0；最近已核验256.349404024 decode TPS（1000/meanTPOT），500未达成。用户已重新授权GPU；正式测试仍与组件/计数分离。

| 优先级 | 备选 | 状态 |
|---|---|---|
| P0-A | QSA精确FP8转换指令特化 | 新假设；保持BF16 QK、FP16 PV及softmax顺序 |
| P0-B | 在现有索引生产者提前解析物理KV槽 | 新假设；无额外launch，先证明最终页表及发布时序 |
| P1-C | BF16输出GEMM的LDS/wait定向调度 | 待ISA分析；不重跑失败的向量/dot2/旧融合 |
| P1-D | 在router finish共享专家地址准备 | 新小收益假设；保留路由/量化/dot4边界 |
| P1-E | input-prep3→1和greedy/计数4→2组合接入 | 组件已通过、owner未接；约6.3us/步仅组件估算 |
| P2-F | GDN选择性状态物化 | 已有低优先级研究；请求代际与状态发布未解决 |

另保留：P1-G的BS1 target logits恒等gather消除（仅源码想法）；P1-H的剩余图外launch/CPU间隙逐项审查（历史profile gap不能当CPU开销）；随机top-k/top-p掩码作为独立temperature1场景；HCU等价依赖启动须先查明能力，不能把HIP cooperative同步视作CUDA PDL。

同图MTP已有原生融合源码，历史MTP3组合256.914672→239.913649TPS已回退；3次graph launch/step本身不证明图内容。HC/GDN多个融合/重叠方案已测失败，没有新资源/指令机制不重开。

详细准入、验证和关停条件：[硬件驱动六项备选](qwen4_hardware_driven_backlog_20261207.md)。用户提供的官方五类思路逐项状态与完整待优化队列：[官方思路核对](qwen4_official_ideas_pending_20261207.md)。

本次仅追加插件文档；不修改vLLM、不commit/push，不借用历史full164作为新配置成绩。后续实现和正式吞吐结果必须另行记录。


## 2026-12-07 pending candidate closure and restored baseline

Current bounded candidate decisions and raw evidence: [qwen4_pending_candidates_results_20261207.md](qwen4_pending_candidates_results_20261207.md). Native033 full-vocabulary metadata/identity combination n40 rounds 277.549548/265.473586 decodeTPS; restored n40 baseline 276.415076. All120 requests successful, smoke10 passed for both cold services; no full164 rerun. No stable throughput gain demonstrated, default metadata flags remainoff and new identity owner removed. Source-qualified native033 metadata compatibility retained. Address alignment restores vector loads and 0.807pct component improvement only, no serving claim. GDN slot reuse without private-cache reset fails native-state comparison; no production owner admitted. Stochastic partitioned mask fails2BF16-rounded mask elements atM3; current PDL attribute/device APIs fail capability gate. Profiler correlation shows already-issued next kernels; copy activity explains most union gaps. 500NOTMET. No vLLM source edits, periodic speculation or vocabulary pruning.
