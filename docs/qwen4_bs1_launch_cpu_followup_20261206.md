# 2026-12-06 BS1 launch and CPU audit

Historical verified serving result: 248.636399070 pure decode token/s, TPOT 4.021937270 ms, full HumanEval 158/164. No fresh serving result after the container stop. Goal 500 remains unmet.

## Scope and worker CPU gaps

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
