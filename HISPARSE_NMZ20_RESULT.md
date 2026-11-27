# nmz20 HiSparse continuation — 2026-11-26

Shared evidence: `/pod/workspace/kimi31pro/hisparse_handoff`.
Only `feat/kimik31-hisparse` in the deployment tree is used; no wheel edits,
extra branches/worktrees or pushes. Pre-existing user changes are excluded.

## First request failure

`Y_nmz20_multi_01` reached READY on `dba48aa`, but 8k completed **0/64**.
The API metrics path asserted because MultiConnector received HiSparse stats
without a registered Prometheus child. Returning an upstream connector from
the facade's `__new__` did not replace its class-level metrics factories.

`c5b1fad` forwards the facade's stats reconstruction and Prometheus factory
to the aligned connector; legacy factories retain their behavior. Three CPU
tests exercise real wheel direct/MultiConnector metric registration,
serialized stats reconstruction, observations and isolation between engines.
Required CPU filter: **936 passed, 19 skipped, 3757 deselected**.
Log: `logs/nmz20_metrics_facade_cpu.log`.

## Quantified regression and candidate optimization

`Y_nmz20_multi_02` on loaded code `c5b1fad` completed its first 64-client
requests in about 184/191 seconds. The user explicitly stopped that client;
partial metrics/logs were preserved, the server retained, and its queue drained.
The new comparison uses **8 prompts/concurrency8/output128** on both N/Y.
Old 64-client N results remain historical references, not matching controls.

The user separately authorized an early single-request hotspot trace:
8k input, **18 output tokens**, profiler enabled. It is excluded from the
official 8-request TPOT comparison. Active DP0/TP0 measured:

| Kernel | Calls | Cumulative time | Share of rank kernel time |
| --- | ---: | ---: | ---: |
| `_resolve` | 18 | 16.115 s | 93.89% |
| `_gather` | 18 | 0.953 ms | 0.0056% |
| `_invalidate` | 5 | 0.036 ms | 0.0002% |

Evidence: `perf_fakeprefill/Y_nmz20_multi_02/active_rank0_hotspot.json`,
`hotspot.md` and `L8192_hotspot_partial/trace_files.json`.
The latter lists eight worker traces and one frontend trace under
`/pod/workspace/vllm_prof/`. CPU item waits overlap GPU work; idle DP's
DeepEP dispatch waits for the active DP and is not the first cause.

The candidate Triton fast path vectorizes translation for a request union
whose selected rows are all resident or invalid. It writes indices/counts
without searching hot tags; hot tags, LRU and counters stay unchanged.
LRU validity checks remain. Any selected host-only row uses the original
reference-order hot-cache algorithm. Budgets, top-k and speculation stay fixed.

CPU verification: actual Triton body in the CPU interpreter versus the torch
twin for resident/padding/host-hole/missing-state, plus explicit output/LRU
contracts. Required filter: **939 passed, 23 skipped, 3757 deselected**.
The four added device differential cases are opt-in and were not run in this
CPU count. Log: `logs/nmz20_fastpath_full_cpu.log`.

**The running Y8 server still uses `c5b1fad`; it has not loaded this candidate.
Device compilation, device differential, optimized model TPOT, baseline X,
pressured restore and ON/OFF token comparison remain pending.**
The complete host-transfer profiler task stays after the original milestones.

## c20 device/model A/B and A call-elimination step

Actual device differential: 4 passed; production 7x2048 / 16384-slot
resident geometry matches the CPU twin, 0.413 ms/launch in the microbenchmark.
Official same-node N8 = 17.378988 ms; Y8 on c20 = **29.117511 ms**, P50
27.704335 ms, 8/8 complete, duration 16.637 s. Ratio **1.675x**. The original
Y8 loaded c5 measured 673.454295 ms. Same partial 8k/output18 profiler:
active DP0/TP0 `_resolve` **18 calls / 1.598381 ms**, previously 16.115 s.

The next A step uses the scheduler/connector's persistent resident page map
for fully resident decode, removing hot resolution and gather entirely.
A grid over rows/top-k tiles uses four warps, re-reads updated page mappings,
masks padded queries and preserves per-index-group leader/follower events.
Independent index groups retain their own physical addresses. Host-only
batches still use the paging path. This avoids unsafe address memoization
across page reuse while eliminating resolver calls for resident steps.
CPU: **943 passed / 29 skipped / 3757 deselected**. Six actual device lookup
cases passed (padding, strided page addressing, counts present/absent).
Logs: `nmz20_direct_lookup_{full_cpu,device}.log`. A-step model A/B pending.

## 1571483 measured length matrix

GPU KV stayed 4294967296 bytes/rank, host pool 2 GiB/rank, MML200000, DP2/TP4, 12L, DSpark ON, max_num_seqs=1. Fake-prefill only; output128, temperature0, ignore-eos, range-ratio0. All official benchmark results completed without failure.

|Input target|Prompts/concurrency|TPOT mean/P50 ms|Duration s|
|---:|---:|---:|---:|
|8192|8/8|29.856685/29.294642|17.414|
|32768|8/8|27.971458/28.101822|16.242|
|131072|4/4|25.247807/25.299470|8.397|
|160000|2/2|25.311921/25.311921|4.762|

Same-node N8 8k control is 17.378988 ms. Latest Y8 is 1.718x / +12.478 ms: below the earlier 2x goal, above the newer 1.3x preference. The newer instruction explicitly prioritized recording this value and continuing the matrix. No claim that the A direct route improved TPOT: c20 Y8 was 29.117511 ms, and direct-route trace counts have not yet been measured.

PERF_FAKEPREFILL.md is updated per length. Official JSON paths: `perf_fakeprefill/Y_nmz20_multi_04/L{8192,32768,131072,160000}_data/benchmark.json`. N160k and exact-token X search now run in N_nmz20_multi_02. Earlier N launch retries were blocked while old GPU contexts released; N is now launched.

Remaining sequence: N160k, baseline X, pressured restore/token comparison, handoff status, concurrency 4k/1k with its separate 2 GiB GPU + 2 GiB host budget (16 -> 32 clients), final transfer trace. New host-miss parallel/cached resolver work is not implemented or claimed; it was paused by the instruction to produce data first.

## N160k and baseline boundary

N160k: 2 clients/concurrency2, running=0 and capacity-wait for 60 seconds,
0/2 complete, no TPOT. Evidence `N_nmz20_multi_02/L160000_data`.
`BASELINE_X.md` in the handoff directory records exact-token probes:
**149504 prompt +128 output succeeds**, grid B=1024. At X+B=150528,
128-output requests ran but produced no first token within 60/120 seconds;
150528+1 succeeded in 0.425 seconds. 152576/160768 produce explicit
capacity-wait. This is a finite-time, fixed-output empirical boundary,
not proof of an absolute maximum. Native draft-group/Mamba lookahead
classification and allocator progress near capacity remain a blocker.

Two OFF references (4000+128, exact input IDs and seed0) each completed, but
already differ at output token 7. The pressure/token comparison must show
this OFF/OFF control as well; an ON/OFF mismatch alone cannot identify a
HiSparse defect or support a losslessness claim in this synthetic DSpark setup.

Pressure `restore_1GiB_01` is starting: GPU1GiB/rank, host2GiB/rank,
max_num_seqs32, fixed MML200000, 32-client 4000/128 repeated waves.
Counters are pending, not zero or passed. This separate pressure budget
changes none of the completed 4GiB length-matrix measurements.

## Pressure waves and token control

Separate pressure case GPU1GiB/rank + host2GiB/rank, seqs32/DP.
4000/128 two repeated 32-client waves both complete32/32; TPOT means
26.916 and266.832ms (P50 second24.07ms). Scheduler returned129/128,
restored129/129, host-only peak3/DP; each rank D2H~78.4MB and
restore H2D259964928bytes. Actual KV backing1073111040bytes<=1GiB.
**Hot misses=0 and hot H2D=0: full pressured top-k restore is not passed.**
Boundary4609-token pressure is now running. `RESTORE_VERIFY.md` and
`pressure_nmz20/restore_1GiB_01/restore_evidence.json` preserve evidence.

Exact4000+128 token comparison: first mismatch N1/N2 token7, Y1/Y2 token10,
N1/Y1 token5 (1-based). All four responses contain128 output IDs.
OFF/OFF is already nondeterministic in the synthetic DSpark setup, and
N4GiB/Y1GiB budgets differ. This is not a losslessness pass and cannot
by itself isolate a HiSparse corruption. Same-budget deterministic real
prefill control remains unverified. Concurrent2GiB16->32 comparison next;
full transfer trace remains last.

Pressure final synchronized audit corrects the live0 snapshot:4609/128
32-client partial2/32 produced real hot misses. Per-rank hot H2D48.5-49.3MB,
D2H82.7MB, resident restore272056320bytes; scheduler returned129/129,
restored135/135, host-only peak12/DP. Pending DMA0 at shutdown.
`RESTORE_VERIFY.md` lists all ranks and the exact counters. This establishes
one transfer trigger, not a completed32-request run or stable two repeats.
Final trace will reuse this geometry with18 outputs to bound runtime.
Current CPU filter943passed/28skipped/3786deselected,61.69s.
Concurrency N starts with2GiB/rank,host2GiB,max_num_seqs8/DP,16clients.

## Concurrency4000/1024 N control

Special budget2GiB/rank,host2GiB configured;DP2TP4,12L,DSpark ON,
MML200000,seqs8/DP in both envs,16prompts/concurrency16,output1024,
range0,temp0,ignore-eos. N complete16/16,TTFTmean/P50
826.506/832.438ms,TPOT19.107655/19.107285ms,output803.696tok/s,
duration20.385825s. Officialmax_concurrent_requests16; sampled running
peaksDP0=8,DP1=8,total16,KV99.010%. Real16parallelism established
for N. Host actual occupation is unavailable in the OFF/noop connector.
Evidence `pressure_nmz20/conc16_N_2GiB_02/L4000_conc16_4k1k`.
Y same budget/seqs is loading; no Y concurrency result is claimed yet.

Y16 fails strict concurrency:seqs8/DP in both envs verified, but running
peaks7/DP,total14,withcapacitywait. Initialpool659/710; full sampled
KVpeak96.051%,auditpoolHWM709/710. SIGINT after~3min preservedpartial
withoutcomplete1024-outputrequests. No officialbenchmarkJSON/TPOT orY/N
is fabricated. Output/budget stay unchanged. Required32-client staircase
is starting withseqs16/DP,2GiB+2GiB; seePERF andmeasurement_summary.json.

N32 staircase completes32/32,TPOT17.616647ms,duration37.359673s,officialclientmax32; server running peaks{'0': 8.0, '1': 8.0},total16.0,KVpeak0.9966996699669967. Actual32GPUconcurrency is not established; capacity waits remain. Y32 same2GiB/seq16 loading.

Concurrency staircase complete with failures honestly recorded: Y32
seqs16/DP still7running+9capacitywait/DP,pool659/710. BothYcases
fail strictconcurrency; preservedpartial,noofficialTPOT/Y-Nratio.
N16realrunning16,N32client32butrealrunning16. Fulltables and4case
evidence inPERF_FAKEPREFILL.md andconcurrency_final_summary.json.
No budgets/output relaxed,no furtherconcurrency increase. Lasttask
now starts1GiB4609/18,32clients,two profiledtransferwaves.

Trace B1 completes32/32 withGPU1GiB/host2GiB,input32768/output18,
32clients,fill_std0.005. All8workers D2H/restoreH2D/hotH2D>0,
pendingDMA0,backing1073111040<=1GiB; bothschedulers returned/restored108,
hostOnlyHWM62,residentHWM4. VerificationJSONpasses. FirstDP1/TP0
_resolve147calls/301.100s (~86.85%kerneltime),gather171calls/34.343ms.
Generalhost-missserialLRU remains a major regression, not optimized or
claimed aligned-for-performance. Identical independentrepeat2 nowloading.
