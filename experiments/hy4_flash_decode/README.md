# HY4 Flash W4A8 D-only parallelism sweep

Experimental screening on 96 GiB gfx938 with Core 0.33, the HCU adapter, and DFly5.
Use an isolated source tree per variant. This does not change the production P path.
The 16-rank historical control uses synthetic acceptance (4.5 tokens per step).
It is a diagnostic reference only. Compare standard rejection sampling against
standard rejection sampling at matched client concurrency and context lengths.

## Source and server

Run inside the same DTK 26.10, Torch 2.13, Python 3.12 image as the baseline.
The HCU adapter must be installed. Supply absolute paths for the local model
(`MODEL`), public tokenizer (`TOKENIZER`), a new shared directory (`WORK`), and
a local copy of the plugin repository (`REPO`). Run from this script directory.

```bash
set -euo pipefail
REV=f53d3587b96a296a6bfa3694c003f28a65d22c8e
mkdir "$WORK"
git -C "$REPO" archive "$REV" adapter_extension/src | tar -x -C "$WORK"
SRC="$WORK/adapter_extension/src"
python3 -B -m unittest test_decode
python3 -B tp_apc.py "$SRC" "$WORK/tp_base"
python3 -B stage_moe.py "$WORK/tp_base" "$WORK/tp_src"
python3 -B stage_moe.py "$SRC" "$WORK/mixed_src"
python3 -B stage_ep8.py "$SRC" "$WORK/ep8_src"
common=(--model "$MODEL" --tokenizer "$TOKENIZER")
python3 -B candidate.py "${common[@]}" --run "$WORK/check" --src "$WORK/tp_src" \
  --tp 4 --dp 1 --devices 4,5,6,7 --port 31840 --budget 2048
python3 -Bu candidate.py "${common[@]}" --run "$WORK/tp4" --src "$WORK/tp_src" \
  --tp 4 --dp 1 --devices 4,5,6,7 --port 31840 --budget 2048 --start \
  >"$WORK/tp4.log" 2>&1
```

The first command validates the model configuration only. The second launches
the API. TP-only text APC is an opt-in trial on a hash-pinned copy of the plugin.
It needs on-device accuracy and graph validation before deployment. The source
commit above is from HYGON-AI/vllm-plugin-das, branch proj_033_hy4_flash_w4a8.
For TP2 DP2 pass `--src "$WORK/mixed_src"`. For EP8 pass `--src "$WORK/ep8_src"`.
Both directories must be generated from the original SRC independently.

| Candidate | Devices | Flags |
|---|---|---|
| TP2 DP2 | 0,1,2,3 | `--tp 2 --dp 2 --offload --budget 2048 --port 31810` |
| TP4 DP2 EP8 | 8,9,10,11,12,13,14,15 | `--tp 4 --dp 2 --ep --budget 384 --port 31870` |

Use different run, source copy, log, devices and port ranges for concurrent trials.
EP spans TP × DP. The EP transfer capacity limits the scheduled token budget.
Offload means frozen Engram host storage, not expert weight offload. Each trial
records source hashes, command, cache paths and device selection in trial.json.
Use a fresh directory and `--profile` for a separate torch profiler run.

## Scope of the trial copies

* The HCU adapter and Core must agree on CPU storage for frozen Engram tables.
  For TP2 DP2, compare shared host tables with independent pinned copies using
  `--offload --private-engram`. Check the host pinning limit first. For EP8 the local LL
  buffer is 1024 MiB alongside a separately computed RDMA buffer.
* The AITER package on this host lacks the exact N=384 configuration needed by
  the 4-card non-EP trials. stage_moe.py installs a process-local lookup for
  gfx938/64CU, E512, N384, K1536, top-k 16, BF16 activations with W4A8 only.
  It checks the AITER module and table hashes and leaves other lookups unchanged.
  The CSV records the shortest observed time among four candidate pairs at each
  sampled M. The candidates ran on different devices. Treat small differences
  as noise until repeated in isolation. Run verify_moe.py on a free card to check
  the combined table against the repository's torch_reference before reuse.
* The source EP owner admits gfx936 only. stage_ep8.py creates a separate
  gfx938/64CU owner for TP4 DP2 EP8 or TP2 DP2 EP4. Each EP rank owns 64 or 128
  experts respectively. Both require one RDMA domain and LL capacity 384 or 64. It retains weight and shape checks.
  Porting a device guard alone provides no evidence of numerical correctness.

## Measurement

Use the pinned customer pdbench and its vLLM 0.24.0 CPU client in a separate
environment. Supply the matching profile's audited YAML manifest, kit and dataset
directory. The template must describe the actual model, platform and image.
After server readiness, run the following on the same host with the same paths.

```bash
python3 -Bu replay.py --trial "$WORK/tp4/trial.json" --log "$WORK/tp4.log" \
  --kit "$KIT" --datasets "$DATASETS" --manifest "$MANIFEST" --revision "$REV + tp_apc.py" \
  --out "$WORK/tp4-256k" --bucket 256k --tiers 1 4 8 16 20
```

Repeat with the independent 1m template, datasets and output directory.
Only pass `--exclusive` and `--cold` if exclusivity and fresh compile caches
have actually been verified. Screening with concurrent services can fail the
kit's attestation check. Retain all checks and repeat finalists in isolation.
The script warms the replay set, re-touches prompts, checks full-length decode
stability, runs the unchanged kit twice per tier, and saves per-DP counter deltas.
Record mean TTFT, mean and P99 TPOT in ms, prefix hit rate, accepted draft fraction,
preemptions and output TPM divided by all physical devices. The two D targets
are 110,000 and 45,000 output TPM/card at mean TPOT ≤ 6.67 ms. These local KV
replays do not measure full PD transfer or accuracy. The client's standard tiers
cap at 20 concurrent requests across the entire service.

## Controlled follow-ups

Use a fresh run directory and record the command and trial.json for each variant.
Keep the target sampler and temperature unchanged. The baseline explicitly sets
`--drafts 5 --draft-sample greedy`. Change only the second option to
`--draft-sample probabilistic` for a first comparison using the checkpoint's
recommended draft distribution. Check the resolved Core config in the server log.
Then compare `--drafts 2` and `--drafts 3` at fixed draft sampling. Each option
generates its own list of capture sizes including the bonus token. Compare the
time per iteration alongside accepted tokens per iteration and the client's TPOT.

For a separate cold-start experiment run the following **inside the server image**
before launching the isolated plugin. Run it on a new copy without an existing
adapter. The overlay links the local wheel and must be regenerated in each image.

```bash
python3 -B stage_index.py ../hy4_flash_share_20261212/prepare_dynamic_indexpool.py "$WORK/mixed_src"
```

This uses the same source-hash checks and runtime scalars as the existing
prefill experiment. Measure first-touch compilation separately from steady decode.

For an independent idle-DP experiment use
`python3 -B stage_idle.py "$WORK/ep8_src" "$WORK/idle_src"` and run with
`--src "$WORK/idle_src"`. Only a named V2 worker idle batch with discarded
dense draft results may return early, after target execution. Real requests,
profiling, graph capture, PD transfers and other Core revisions keep their
existing path. Keep TP peers in the same experiment. Verify inactive ranks
with a separate trace and compare mixed busy/idle DP utilization against an
all-busy control. These switches are experiments and require device validation.

## DP8 Engram trial on the company supernode sources

Use the 07c55824913787ae9ac3dbf8a60444fb60763e8e supernode plugin source for
this experiment. The other TP sweep uses a different plugin revision. Run the
following from the experiment directory inside the server container.

```bash
mkdir "$WORK/super"
git -C "$REPO" archive 07c55824913787ae9ac3dbf8a60444fb60763e8e:adapter_extension/src | tar -xf - -C "$WORK/super"
python3 -B stage_dp8.py "$WORK/super" "$WORK/dp8_src"
python3 -B stage_index.py ../hy4_flash_share_20261212/prepare_dynamic_indexpool.py "$WORK/dp8_src"
HIP_VISIBLE_DEVICES="" GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 python3 -B verify_dp8.py "$WORK/dp8_src"
setup=(--tp 1 --dp 8 --ep --dp8-engram --budget 128 --seqs 16 --devices 8,9,10,11,12,13,14,15 --port 31880)
python3 -B candidate.py "${common[@]}" "${setup[@]}" --run "$WORK/check_dp8" --src "$WORK/dp8_src"
python3 -Bu candidate.py "${common[@]}" "${setup[@]}" --run "$WORK/dp8" --src "$WORK/dp8_src" --start >"$WORK/dp8.log" 2>&1
```

Each rank owns two of 16 Engram heads. The exchange uses the entire local
scheduler budget, so an idle worker and a busy worker have identical wire sizes.
The CPU check uses synthetic BF16 tables with eight real Gloo ranks, rotated
input lengths including zero, and both 64 and 128 slots. It compares every
returned value against an unsharded reference. Validate the actual device
lookup, graph replay, draft tokens and model outputs separately.

## Replay affinity

Check the per-engine prompt counts as well as cache hit rates. A slow initial
compilation on one engine can give the faster engine most of the new prefixes.
That ownership persists after the compilation ends. To test this effect on a
fresh service with the equal-length local replay dataset, add `--stripe-new`.
It distributes previously unseen full prompts cyclically among engines with
capacity. A cached prompt keeps its worker through transient waiting if total
waiting plus running requests and client inflight counts are below the sequence
limit and KV pressure is under 95%. Client-specified ranks, streaming inputs, admission
checks, pressure fallback and Core request accounting retain their original
rules. The default uses Core for first placement. Keep replays in separate
output directories, including failed runs. The reported server metric deltas
include the client's two warmup requests, which are excluded from client timing.

The DP8 stage also checks the VL constructor. It accepts an EP8 decoder outside
the PCP-only NUMA pinning path only after validating its full Engram geometry,
draft policy and standalone role. A producer N1 flag fails closed.

For variable acceptance across small warmups, use a fresh output path and
`replay.py --warm-samples 16 --warm-rounds 5` with the normal replay arguments.
The sample size is capped at the fill count. The same consecutive 5% TPOT
stability gate and all cache and completion checks apply. Retain earlier
unstable warmups and never combine them with the timed repeats.

For a supernode DP8 or DP16 test, stage the idle variant from the corresponding
validated plugin tree. The source digest selects a TP1-specific guard. The draft
has no KV connector or expert communication. The target can be a standalone
decoder or a native Mooncake consumer. Check the first skip per idle worker in
the server log (`HY4 discarded local dummy draft skipped DP`). An all-active
trace must still show draft evaluation on every busy rank. Reject any differences
in deterministic replay. This change is only applied in the staged copy.

## Output smoke test after timing

Run only once both clients have exited, with a separate output directory on
the local benchmark host. The test uses the first three long replay prompts,
with two greedy requests per endpoint per prompt. It compares server-reported
prompt token IDs by digest and returns the first differing output position
(zero-based). Store the generated IDs and results locally. A matching prefix
of 32 generated tokens does not establish model accuracy or replace the
temperature 0.9 customer runs.

```bash
python3 -B compare_tokens.py --ports 31840 31810 --data "$REPLAY_256K" --out "$WORK/smoke_1"
```

Use `python3 -B analyze_d_trace.py "$PROFILE_DIR" --dp 16 > report.json` for a
single TP1 capture. Kernel duration sums are diagnostic and may overlap across
streams. The script merges device intervals and CPU Gloo receive intervals
independently before measuring intersections with gaps longer than 2 ms.
Temporal overlap alone does not establish causality. Compare matching windows
and check target and draft invocation counts before attributing a change.

With a single port the test compares two identical requests at that endpoint.
Add `--scores` for a separate diagnostic request series with the top three
token log probabilities. Compare only up to and including the first difference,
where preceding tokens still match. A positive chosen gap means the selected
token was below the highest reported score. Raw logits and sampling-time
scores may have different semantics. Never include this in a speed test.

## Standard rejection on the 16-card reference role

On the original benchmark host, use the existing role bundle from
`experiments/hy4_flash_trace_20261216/pdbench127` and its checked project
dependencies. The staging script verifies source digests. It converts the
historical fixed acceptance configuration to standard rejection in both
the expected launch command and the service configuration, and enables
striping for previously unseen prompts. Keep fresh output and cache paths.

```bash
python3 -B stage_d16.py "$WORK/graph_standard29"
python3 -B stage_d16.py "$WORK/graph_probability29" --probabilistic
```

Inside the benchmark container with the project and model mounts, select
one staged directory at a time and verify the effective settings before
starting. The original project paths in the reference role are required.

```bash
export OMP_NUM_THREADS=1 HY4_D_ROUTE=1 HY4_D_BUDGET=128 HY4_D_GRAPH_TRIAL=1
python3 -Bu "$WORK/graph_standard29/d.py" --run-dir "$OUT/verify_std" --check-only
python3 -Bu "$WORK/graph_standard29/d.py" --run-dir "$OUT/dp16std"
```

Use the second directory and separate run paths to change only the draft
sampler. Verify the effective engine configuration, not just the model
checkpoint default. Neither variant requests a simulated acceptance rate.

## Fixed-width DFly yield diagnostic

Run after both measured repeats, in a separate process. For example, for TP4
with a single DP engine, a 5-token draft and 8 concurrent requests, run

```bash
python3 -B draft_yield.py "$OUT/d_only/server_metrics" --dp 1 --width 5 --tier 8
```

The script checks the counter deltas per DP engine before pooling actual draft
attempts. It rejects inconsistent snapshots, counter resets and variable draft
width. Each position's count is divided by all draft attempts. The nominal
yield counts one target token plus accepted draft tokens per attempt. It can
differ from client output due to warmup and sequence ends. For a shorter K, the
reported break-even fraction equals accepted tokens past K divided by nominal
total yield. This approximation assumes unchanged prefix acceptance and ignores
queueing and request boundaries. Validate with a full shorter-draft run using
the same sampling policy. No synthetic acceptance is permitted for this comparison.

## Align asynchronous EP captures

For a single local TP1 DP16 EP16 capture with 41 routed layers, use
`python3 -B align_ep.py "$PROFILES" --dp 16`. All ranks must use the same
host time base and start on graph boundaries. The script pairs step starts
by the first recorded DeepEP dispatch, rejects ambiguous or missing interior
steps, and compares dispatch-to-dispatch intervals. Five matched starts give
four intervals. It excludes unmatched leading and trailing graphs, including
extra dummy iterations on idle ranks. Times are GPU activity timestamps.
Start spread is the range of device kernel starts, not a CPU launch latency.

The rank-local union covers all recorded kernel and memory activity. The
global idle calculation is restricted to the time intersection and interior
holes longer than 2 ms with no recorded GPU work on any rank. Gloo overlap
does not establish causality. Neither local nor global holes directly predict
removable latency. Keep the full capture and its separate timing logs.

## Greedy checks outside timing

Run compare_tokens.py with a single port twice on the same service and prompts.
Use a separate output directory for each run. Pass --scores only on the second
run. Each invocation generates two repetitions per prompt. For example, after
obtaining a repeatable scored reference on the control service, run
`python3 -B audit_greedy.py "$REFERENCE_SCORED" "$PLAIN" "$SCORED"`.
The tool rejects different input digests and incomplete score data. It reports
repeatability and agreement with the control separately. The top-two margin is
only comparable until the first differing token. A nonzero exit requires
investigation. A zero exit does not prove model accuracy or equivalence of
stochastic distributions.

## DFly shape replay for the TP4 and TP2 DP2 MoE owner

From this directory in the original image, with the repository's reference
checker available, run this on one reserved and otherwise idle gfx938 card.

```bash
HIP_VISIBLE_DEVICES="$DEVICE" OMP_NUM_THREADS=1 python3 -Bu replay_moe.py "$OUTPUT"
```

Use a fresh OUTPUT directory. The process stages private CSV files and
instruments the runtime lookup because AITER selects the W4A8 mode again
during execution. A mismatched mode or nearest row invalidates the trial.
The same packed weights and two alternating BF16 input batches exercise graph
replay. The first input is also checked against the independent reference for
every row. The output includes repeat drift, an eager timing and the median of
nine shuffled rounds of 32 graph replays per mode. The service table is unchanged.
The row counts are hypotheses for full batches with no padding or DP imbalance.
Verify the actual lookup and stage shapes in a service profile before promoting
a mode. Synthetic timings cannot establish customer throughput or accuracy.

## Test stable expert routing on gfx938

Only stage this experiment from the pinned four-card D source prepared above.
The original architecture check excludes gfx938. The trial reuses the original
sigmoid and Top-16 code for 64-CU gfx938 TP4 or TP2 DP2, AITER, no EP, no EPLB,
DFly and local replay. The environment switches still apply. It leaves the
original plugin tree unchanged. Use one isolated device for the probe.

```bash
python3 -B stage_gate.py "$WORK/tp_src" "$WORK/tp_gate"
HIP_VISIBLE_DEVICES="$DEVICE" PYTHONPATH="$WORK/tp_gate" VLLM_PLUGINS=hcu_adapter \
 HCU_ADAPTER_HOST=vllm VLLM_USE_V2_MODEL_RUNNER=1 OMP_NUM_THREADS=1 \
 TRITON_CACHE_DIR="$WORK/gate_triton" TORCHINDUCTOR_CACHE_DIR="$WORK/gate_inductor" \
 python3 -Bu verify_gate.py
```

The probe measures isolated graph latency and reports differences in expert
sets and slot order. It requires the stable reference and the staged gate to
agree on expert IDs and checks the new weights at rtol 2e-6 and atol 2e-7.
Repeated inputs must return identical results after intervening updates.
Check the loaded module path, capture and real dispatch on the service before
attributing any change to this gate. A successful probe alone does not
establish model accuracy or explain differences between generated sequences.

## Check the MLA query buffer

With the same environment as the routing probe, point PYTHONPATH at the
unmodified baseline and run `python3 -Bu verify_concat.py`. The probe checks
the installed Core concat operator against exact BF16 concatenation at 8,
16, 32 and 64 local heads. It covers changed inputs, contiguous and transposed
NoPE, RoPE slices and adjacent buffer guards. Each pair in the log counts
remaining NaNs and elements differing from the reference. This check does
not exercise the whole attention implementation.

## Adaptive verification trial

Use a fresh run directory for each variant. Add `--adaptive` to candidate.py
for a separate configuration check before launch, keeping the same draft
sampling method, maximum width and standard rejection. Check the resolved
configuration, startup and actual graph route. After the timed run, pass
`--adaptive` to draft_yield.py with the original maximum width. Reports give
the observed number of submitted and omitted positions. Zero omitted positions
provide no evidence of runtime savings. The position fractions are per attempt,
because this Core build does not export per-position submission counts.
Do not apply the fixed-width break-even formula to these measurements.

For follow-up profile runs with a dedicated service, analyze all captured
workers together using `python3 -B analyze_d_trace.py "$FOLDER" --dp 2 --tp 2 --top 25`.
Supply the actual TP and DP degrees. The script checks the DP and TP indices
in each filename and rejects missing, duplicate and out-of-range ranks.
The numeric key is DP index times TP size plus TP index. Stream durations and
kernel totals can overlap. Only the busy union merges concurrent work on the
same worker. This basic report does not align forward windows across ranks.

Run `python3 -B compare_moe.py "$FIRST/data" "$SECOND/data"` after two independent
successful replays of the same shapes. It checks the records and reports a
candidate only when alternating inputs replay exactly and the median time
decreases on both devices. The minimum relative reduction is a screen, not
a significance test. The lookup key can cover several actual sizes. Do not
replace an entire bucket based on a single measured size.

## TP4 follow-up with device Engram

Start from the isolated TP4 source with APC, stage_moe and the same runtime
IndexPool overlay used by the control. Use separate output directories.

```bash
python3 -B stage_gate.py "$TP4" "$WORK/stable"
python3 -B stage_n384_graph.py "$WORK/stable" "$WORK/stable_lookup"
python3 -Bu candidate.py --src "$WORK/stable_lookup" --run "$WORK/new5" \
 --model "$MODEL" --tokenizer "$TOKENIZER" --tp 4 --dp 1 --devices 8,9,10,11 \
 --port 32050 --budget 512 --fraction 0.84 --draft-sample probabilistic --drafts 5 --start
```

Repeat with an independent output path, port and devices and --drafts 3.
Run the same topology with the unchanged source and with just the gate for
attribution. Require the plugin source, table hash and actual routing path to
match the requested variant. The trial changes the original 48-row nearest
lookup, which also covers other sizes. Check all relevant widths separately.
Keep failures, memory settings and scores. Host Engram and device Engram
runs have different memory budgets for prefix caching.

## Diagnose the fixed-width TP4 candidate

Start an independent TP4 service with the same arguments as the measured
candidate, a new run directory and port, and add `--profile`. Never use this
service for throughput or latency scores. With the original benchmark client
environment active, run the following after the service becomes ready.

```bash
python3 -Bu trace_trial.py --trial "$TRIAL/trial.json" --out "$TRIAL/diagnostics" \
  --kit "$KIT" --datasets "$DATASETS" --bucket 256k --concurrency 8
```

Use the matching dataset directory for each bucket. This repeats the pinned
kit's fill, touch and full-length warmups. The diagnostic uses a fresh client
with the same load and starts capture after the first tokens of the full
concurrent wave arrive. Check the exit status before using ranks.json. The
checks require five live decode annotations per rank at the requested batch,
fixed DFly width, all requests completed, prefix hits of at least 99.9%,
no preemption and active speculative decoding. Failed traces stay on disk.
Keep raw profiles separate from timed benchmark output.

## Optional TP4 latent reduction control

The pinned plugin implements late reduction for the unquantized, bias-free
latent output projection. With ordinary TP4 and resident Engram, run three
separate candidate processes using `--latent native` (default), `--latent control`
and `--latent late`. Keep the model, source tree, devices, cache settings, graph
sizes and draft settings fixed. The last two set
`VLLM_DISABLE_SHARED_EXPERTS_STREAM=1`. They differ only in
`hy4_flash_latent_reduce`. Check the installed Core MoE runner supports
`reduce_commutative` and confirm the collective count on the critical stream
in a new profile. This reorders BF16 addition and projection. Require output
and accuracy comparisons, including separate joint and per-option results,
before accepting it. Unsupported versions must be requalified.

After a successful fixed-width stable-router diagnostic, run
`python3 -B align_tp.py "$TRIAL/profiles" > "$TRIAL/cycles.json"`. It aligns
41 routed layers per step across TP ranks using the first stable gate and
discards partial cycles. Check the cycle count. The family labels are kernel
name heuristics. Simultaneous work across families is counted once in overlap.
An exclusive duration measures device activity, not the time a proposed
optimization would save.

## Screen independent TP1 and TP2 workers

Use the private stable_lookup tree prepared above. These experiments reuse
earlier gfx938 64-CU BF16 activation / W4A8 channel tables for the appropriate
intermediate widths. Their stored timings came from a different workload.
Validate on one free card in the service container before starting each trial.

```bash
python3 -B stage_small.py "$WORK/stable_lookup" "$WORK/solo2" --tp 2
HIP_VISIBLE_DEVICES="$DEVICE" OMP_NUM_THREADS=1 python3 -Bu verify_moe.py \
  --inter 768 --src "$WORK/solo2"
python3 -B stage_small.py "$WORK/stable_lookup" "$WORK/solo1" --tp 1
HIP_VISIBLE_DEVICES="$DEVICE" OMP_NUM_THREADS=1 python3 -Bu verify_moe.py \
  --inter 1536 --src "$WORK/solo1"
```

The verifier exercises the two projections, sampling up to eight rows per
shape against a dequantized reference. This checks the operator only.
For a successful check use the staged source with candidate.py, matching
`--tp`, `--dp 1 --offload --draft-sample probabilistic --drafts 3 --budget 512`
and exactly TP devices. Compare accuracy separately on the live service.

If the profiler omits the stable gate, keep that failed check. An independent
cycle estimate is available with `align_tp.py "$TRIAL/profiles" --projection`
only after validating five complete fixed-width steps and finding exactly
205 matching INT8 launches on each rank. Inspect the marker and the
unattributed time before using the result. In particular, gaps can include
device work omitted by tracing. They cannot be counted as recoverable time.

## Separate cache sensitivity check

Only after all timed work on a single-engine service has ended, use
`python3 -Bu check_reuse.py --port "$PORT" --data "$REPLAY_JSONL" --out "$FRESH_DIR"`.
Run on a dedicated server without concurrent traffic. The same three long
prompts each get two unique cache salts. For each salt the first request
requires zero hits and two replays require at least 99.9%. This never resets
other requests' caches, but changes residency and must remain outside all
benchmarks. The 32-token greedy diagnostic compares first fills, repeated hits
and independent fills. A mismatch is retained. Matching outputs alone do not
qualify an accuracy run.

## Low memory startup trial

For TP2 on 96 GiB, try `--defer-autotune` in a new run directory if the
allocator reports repeated failures in Inductor's compile-time tuning block.
This records `TORCHINDUCTOR_AUTOTUNE_AT_COMPILE_TIME=0` in trial.json.
The first two pilots set only this variable through docker exec. It was
overridden inside torch 2.13 standalone_compile. The updated switch also
sets VLLM_USE_STANDALONE_COMPILE, VLLM_USE_AOT_COMPILE and
VLLM_USE_MEGA_AOT_ARTIFACT to zero, keeping the ordinary Inductor backend.
The trial additionally sets VLLM_DISABLE_COMPILE_CACHE=1 to avoid reuse
of incompatible target and draft graphs under the same backbone cache
prefix. KV prefix caching and device graph capture stay enabled.
Check the installed torch build honors the override before testing.
Keep full graph capture, normal rejection sampling and the same cache policy.
Warm up all tested tiers and inspect logs for compilation during timing.
Treat allocation failures or a lack of cache space as failed trials.

## Experimental Engram communication

Use `python3 -B stage_engram_tp.py "$SRC" "$NEW_SRC"` on the pinned D
source only. The isolated tree concatenates four key projections and one
value projection along the row dimension for a single TP all-reduce.
The local linear layers, rank-zero bias and subsequent normalizations are
unchanged. Compare with the original source in a separate run. This is
experimental and must stay out of the default path.

Run `python3 -m torch.distributed.run --standalone --nproc-per-node=2 verify_engram_tp.py "$SRC"`
and repeat with 4 processes. These tests use synthetic inputs, including
masked positions, and the original and staged forward methods on CPU.
The fixed-order collective distinguishes layout errors from reduction
order sensitivity. The Gloo comparison also requires bitwise parity.
TP2 passed both checks in the pilot, TP4 failed Gloo parity despite passing
the fixed-order check. Retain failures. Neither CPU result qualifies the
RCCL path. Validate on device before using this variant for benchmarks.

For the corresponding HCU diagnostic set HIP_VISIBLE_DEVICES to an idle
group of exactly 2 or 4 cards and append `--rccl` after the source path in
the torch.distributed.run command. Run separately from benchmark clients.
This uses the torch process group directly. Recheck the actual vLLM backend
and compiled graph on a separate service even if direct RCCL passes.

## Isolated TP collective probe

On two or four dedicated gfx938 64 CU devices in one node, with an
appropriate HIP_VISIBLE_DEVICES mask, run
`python3 -m torch.distributed.run --standalone --nproc-per-node=2 bench_ar.py --chain 16`.
Set the process count to the number of visible devices. Set
`AITER_AR_TRANSPORT=ipc` to reproduce the two-card comparison. This
invokes the installed PyNcclCommunicator and AiterCustomAllreduce
directly. It does not change communicator selection in any running server.

Use `--chain 1` to examine replay overhead separately. With 16 operations
per graph, a single launch replays 16 reductions of the same input on
one stream. Each measurement contains 64 replays, summarized by the
median of the slowest rank over 9 alternating rounds. A constant-input
check is followed by 9 different random inputs, with exact comparison
of the last output of each graph. Unsupported connectivity, missing
communicators, non-finite or different outputs fail the trial.
Microbenchmark results exclude model interactions and cannot be
reported as client throughput.

For the **isolated** two-card trial run
`python3 -B stage_tp_ar.py "$TP2_SRC" "$NEW_TP2" "$CHAIN_LOG"` with the
16-operation graph log from the same HCU pair. This requires successful
exact comparisons for the full size grid and retains only shapes where
AITER has the lower median. Run the candidate with the same devices,
Engram placement, precision, draft settings and budget as its baseline.
Only BF16 TP graph captures at the selected sizes can use the AITER IPC
communicator. Other shapes retain their previous implementation. The
platform's default stays unchanged outside this tree. The original
communicator initialization log alone cannot verify the trial. Require
`HY4 TP2 captured AITER AR` on each rank and check the actual graph shapes.
This needs independent accuracy checks and a steady-state comparison
before use. The trial does not enable AITER on EP or DP groups.

## gfx938 TP4 DFly3 residual chain trial

Use the isolated stable routing and N384 graph table tree from the TP4 trial.
Keep the installed Core untouched. Run the following in the qualified vLLM
container, with the current directory set to this experiment directory.
Choose an unused output directory and a GPU with no benchmark traffic.

```bash
python3 -B stage_ihc.py "$TP4_ROUTED_SRC" "$TRIAL_SRC"
HIP_VISIBLE_DEVICES="$ONE_GPU" HCU_ADAPTER_HOST=vllm VLLM_PLUGINS=hcu_adapter \
VLLM_USE_V2_MODEL_RUNNER=1 PYTHONPATH="$TRIAL_SRC" OMP_NUM_THREADS=1 \
TRITON_CACHE_DIR="$RUN/triton" TORCHINDUCTOR_CACHE_DIR="$RUN/inductor" \
python3 -Bu verify_ihc.py --src "$TRIAL_SRC" --model "$MODEL" --out "$RUN/ihc.json"
```

The overlay selects ROCm iHC pre/post and uses the Core fused post, pre and
RMSNorm chain between attention and MoE on the target backbone. The generated
second stage restores native RMSNorm rounding to BF16 before affine scaling.
The draft uses its existing implementation. The stage checks Core and plugin
source hashes. The comparison service uses the unmodified TP4 trial tree.
Keep graph modes, DFly3 probabilistic proposals, standard rejection sampling,
Engram location, scheduling budget, cache state and dataset fixed.

The probe uses layer 1, 8 and 41 checkpoint parameters and seeded synthetic
activations. It times separate ROCm operations and the fused chain in graphs.
The separate path uses PyTorch operations for RMSNorm. These timings cannot
establish speedup over the compiled service. Require exact residuals and
graph replay consistency, gate scores within 1e-4 relative and 1e-5 absolute
tolerance, and output relative L2 at most 0.0002. Model correctness still
needs independent verification. Check for hcu_hy4_d_ihc_chain in generated
Inductor calls on all four devices. Retain all failed requests and checks.

## Graph intervals and replay sensitivity

Run `python3 -B graph_intervals.py "$TRIAL/profiles" > "$TRIAL/gaps.json"`
on the fixed TP4 projection diagnostic described above. The coverage check
uses the union of recorded device intervals across streams. It counts a
gap inside one graph only when the two boundary events share a verified
hipGraphLaunch correlation. The neighboring operation names describe
boundaries. The missing time may include device work and dependencies.
Do not attribute that time to an operator or to host dispatch from these
counters alone.

Use a quiet TP4 service after check_reuse.py. Keep the same prompts and cold
controls. Run the following outside benchmark and profiler windows.

```bash
python3 -B check_prefix_path.py --data "$REPLAY" --port "$PORT" \
    --cold "$SALT_RUN" --out "$FRESH_DIR"
```

The test uses two independent salts and visits the first three cases in
forward then reverse order. Each case is immediately repeated. The process
returns failure on a missing partial hit, a differing greedy result, or
a selected token below the reported maximum. It logs the observed state
even if the expected partial reuse did not happen. Shared prompt text
alone does not establish a cache hit. Counter inconsistencies and active
requests abort the test.

## Check whether W4A8 graph kernels are missing in the profiler

Use a reserved idle gfx938 64-CU card, the pinned AITER package and the
reference checker used by replay_moe.py. Run in separate fresh directories.
Pair index 1 selects 11201102+21201102 for the instrumented call.
The probes use a synthetic 32-row BF16 batch, E512, N384, H1536 and Top-16.
They also run the other candidates for numerical checks. The externally
profiled CSV therefore covers several modes and all warmups.

```bash
export HIP_VISIBLE_DEVICES="$DEVICE" OMP_NUM_THREADS=1
python3 -Bu probe_moe_trace.py "$WORK/torch32" --index 1
hipprof --hip-trace --output-type 0 -o "$WORK/external" -d "$WORK" \
    python3 -Bu probe_moe_trace.py "$WORK/hip32" --index 1 --external
python3 -Bu probe_moe_events.py "$WORK/event32"
```

Compare kernel counts for the ten eager and ten graph invocations in
coverage.json. A small sum of reported device durations combined with
a much larger event window can include missing device records. Inspect
whether both Marlin projections actually appear. The events probe embeds
six external timing events in a separate replay graph around the two
Marlin calls, checks the output against the reference and uninstrumented
graph, then reports medians over 30 iterations after four warmups in events.json.
The boundaries include event overhead and operations dispatched by the
wrapper. Report these separately from the uninstrumented m32.json medians.
These probes cannot determine the time of an individual layer in a service.

## Cross-check Marlin pairs and the N192 shard for TP8

Use the same reference and environment as the TP4 MoE probe. Choose a
fresh directory for each run. Every cross run retains the original four
TP4 candidates. The N192 run uses a separate fixed list, the first pair
is only a synthetic control. The TP8 table contains no timing claims.

```bash
export HIP_VISIBLE_DEVICES="$DEVICE" OMP_NUM_THREADS=1
python3 -Bu replay_moe.py "$RUN/cross_a" --rows 32 4 16 48 64 8 --cross \
  11001104+21201101 11001104+21201102 11201102+21201101 11201101+21201102 11001104+21001101
python3 -Bu replay_moe.py "$RUN/cross_b" --rows 32 4 16 48 64 8 --cross \
  11201101+21001101 11001104+21101201 11201101+21101201 11001104+21201104 11201101+21201104
python3 -Bu replay_moe.py "$RUN/wide" --rows 32 4 16 48 64 8 --tp8
python3 -B stage_small.py "$TP4_ROUTED_SRC" "$TP8_SRC" --tp 8
python3 -Bu verify_moe.py --inter 192 --src "$TP8_SRC"
```

The service TP4 lookup uses the updated 48-row entry. Compare the actual
selected modes instead of using the old 48-row entry in the original CSV.
For a service check supply the staged TP8 source to candidate.py with the
same tokenizer and model, 8 assigned devices, a free port, TP8, DP1,
DFly3 probabilistic drafts, standard rejection, budget 512, device Engram
and memory fraction 0.84. Omit --start for configuration validation.
Use a separate run directory with --start for real measurements. Do not
use single-device timings as an estimate of all-reduce or model latency.

## Fused logical SWA window for TP4 decode

Use the private TP4 rounded iHC tree above, with the pinned Flash window
indexer. On an idle test device run the probe before staging a new tree.

```bash
HIP_VISIBLE_DEVICES=12 OMP_NUM_THREADS=1 python3 -Bu verify_window.py "$WORK/tp_ihc30b" > "$WORK/window.jsonl"
python3 -B stage_window.py "$WORK/tp_ihc30b" "$WORK/tp_window30"
python3 -B graph_phases.py "$TRIAL/profiles" > "$WORK/graph_phases.json"
```

The first command checks the pinned eager implementation, graph replay,
variable sequence lengths, padded rows, empty intervals, and untouched
padding in a strided buffer. Require exact matches before serving. The
kernel fuses request lookup, logical token positions and causal masking
into one launch for up to 128 rows and 512 or 2048 output columns. It
keeps the full tail at -1. Unsupported layouts retain the original path.
It does not replace physical page remapping, the side-stream event or DSA.

Use a new TP4 DFly3 run with the staged source, budget 512, device Engram,
0.84 memory fraction and probabilistic drafts with standard rejection.
Check for "Fused HY4 SWA window" with capture=True on all workers and
compare against the rounded iHC tree with the same request mix and APC.
A microbenchmark alone cannot establish which path ran in the service.
Keep deterministic comparisons and profiling separate from timed runs.

The third command accepts a four-rank profile of the baseline TP4 DFly3
service. It verifies the alternating 41/0 projection markers and matches
GPU events to HIP graph launches by correlation ID within each rank.
These are visible first-to-last spans. Gaps can include unrecorded kernels.
Do not use the spans as exact graph times or sum across ranks.

## IndexPool rotary embedding and BF16 input projection probes

Keep the following checks separate from client timing. Bind each probe to
one available local device. The weight probe loads eight layers of the
local checkpoint. Do not ship the combined Q/KV projection on the strength
of a single shape. Several small batches show different BF16 values.

```bash
python3 -B remap_intervals.py "$TRIAL/profiles" > "$WORK/remap.json"
HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 python3 -Bu verify_qkv_a.py "$MODEL"
HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 python3 -Bu verify_rope.py \
  "$WORK/tp_window30/hcu_vllm_das/models/hy_v4_flash/indexpool_ops.py"
python3 -B stage_rope.py "$WORK/tp_window30" "$WORK/tp_rope30"
```

The interval report checks all 42 remap markers per graph and the expected
DSA expansion sequence. Every interval includes work on both sides of the
layer boundary. It cannot isolate just the indexer or attention kernel.

The rotary trial fuses interleaved position selection with frequency
scaling, then rotates and rearranges adjacent BF16 pairs. It retains
Torch sin/cos, two distinct FP32 multiplies and a separate add. It uses
the existing path for unsupported dimensions and multi-axis layouts.
Check every bit_diff for zero over the 16 probe cases before launching.
Compare the staged source with the SWA trial on TP4 DFly3, keeping all
other flags identical. Check "HY4 IndexPool fused MRoPE" graph capture
lines for both pooled keys and queries. Cold and warm generation checks
still apply even when all microbenchmarks match.

## Optional iHC chain across decoder layer boundaries

This independent variant uses the SWA trial as its parent. Keep it
separate from the rotary trial to isolate effects.

```bash
PYTHONPATH="$WORK/tp_window30" HCU_ADAPTER_HOST=vllm VLLM_PLUGINS=hcu_adapter \
  VLLM_USE_V2_MODEL_RUNNER=1 HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 \
  python3 -Bu verify_ihc.py --entry attn --model "$MODEL" \
  --src "$WORK/tp_window30" --out "$WORK/attention_entry.json"
python3 -B stage_cross_ihc.py "$WORK/tp_window30" "$WORK/tp_crossihc30"
```

Use the same TP4 DFly3 admission, new cache directories and BF16 checks
as the MLP-entry probe. This variant must keep all four Engram inputs
and the output of the last layer in the original residual representation.
The expected graph has 42 MLP-entry chains plus 37 attention-entry chains.
Inspect all four ranks and compare warm and cold generations separately.
Numerical tolerance in the probe does not establish model accuracy.

### Matched TP8 iHC and window probe

Start with the isolated TP8 tree from stage_small.py and its pinned N192
selector table. The default iHC build remains TP4 only. The alternate
build enforces TP8 at runtime and checks the selector, quantization, routing,
expert implementation and table before writing an independent tree.

```bash
python3 -B stage_ihc.py "$WORK/tp8stage30" "$WORK/tp8ihc30" --tp 8
python3 -B stage_window.py "$WORK/tp8ihc30" "$WORK/tp8window30"
python3 -B candidate.py --src "$WORK/tp8window30" --run "$WORK/check8" \
  --model "$MODEL" --tokenizer "$TOKENIZER" --tp 8 --dp 1 \
  --devices 0,1,2,3,4,5,6,7 --port 32750 --budget 512 --fraction .84 \
  --draft-sample probabilistic --drafts 3
```

This checks configuration without starting a server. For a timed run choose
a fresh run path, reserve eight devices and append --start. Confirm the iHC
and SWA capture messages for all eight workers and repeat model-level
checks. Compare the TP8 baseline at the same client concurrency before
comparing per-device TPM to TP4.

### Bound IndexPool scoring by the complete request budget

The scorer normally uses the model limit during FULL graph replay. This
isolated TP4 DFly3 trial keeps APC and the 327680-token upper limit.
It adds a middle scoring width for text requests whose largest prompt plus
generation limit and draft lookahead fit 131072 tokens. Unknown budgets,
larger requests and dummy batches use the wide bank. Core still controls
graph dispatch. Independent memory pools can reduce available KV capacity.

```bash
python3 -B verify_score_bank.py "$WORK/tp_window30/hcu_vllm_das/models/hy_v4_flash"
python3 -B stage_score_bank.py "$WORK/tp_window30" "$WORK/tp_score30"
```

Use the TP4 window recipe with a fresh run path and tp_score30 as source.
Check each rank for HY4 decode IndexPool bank=middle during 256K decode
and bank=wide during 1M decode. Inspect actual request_limit in the logs.
Repeat both cached and cold greedy probes. The CPU test uses synthetic
graph managers and checks boundary selection only.

### Four-rank communication and graph timing

Use a separate diagnostic service for event timing. Start it with the
TP4 window recipe, DFly3, a 512-token budget, 16 sequences and a 0.84
memory fraction. Use the staged tp_marks30 directory for the plugin
source and a fresh cache. Keep the torch profiler off in this run.

```bash
python3 -B stage_marks.py "$WORK/tp_window30" "$WORK/tp_marks30"
# Start the diagnostic server before the following command.
python3 -Bu run_marks.py --kit "$KIT" --datasets "$DATASETS" \
  --trial "$WORK/run/trial.json" --log "$WORK/server.log" --out "$WORK/diag"
```

The C8 client warms full requests before arming the graph events. Keep
diagnostic timings separate from benchmark scores. To align the original
TP4 DFly3 C8 torch traces, run the following on their common directory.

```bash
python3 -B communication_tp.py "$TRACE_DIR" > tp4_collectives.json
```

The alignment checks the dispatch signature and overlapping timestamps.
A label identifies the next visible kernel on that stream. Intervals
before the last rank enters can include useful work. Use the graph and
layer timing to investigate attribution before estimating any savings.

### Shared expert overlap with two ordered TP reductions

```bash
python3 -B stage_overlap.py "$WORK/tp_window30" "$WORK/tp_overlap30"
```

Use the TP4 window setup in a fresh directory. Keep latent reduction off
and enable Core's shared expert stream, threshold at least 64 rows.
This trial moves the local shared MLP to the auxiliary stream. The Core
runner waits for that output, reduces the routed latent rows and shared
rows separately, then projects the routed result and adds. The shared
down projection must have reduce_results=False. Check each of four ranks
for HY4 shared expert aux captured at 32 rows with distinct stream IDs.
The probe confirms dispatch during graph capture. Actual concurrency and
speedup require measurement. Recheck the pinned Core runner before porting
this trial as it inspects private shared-expert state.

The TP4 iHC staging script also accepts an explicit --drafts 2 or
--drafts 5 for separate DFly experiments. The default remains 3. Use
the same draft count for staging and candidate.py. Keep probabilistic
draft sampling and standard rejection. Use separate cache paths for
each variant. The generated guard accepts just the chosen width.

```bash
k=2
python3 -B stage_ihc.py "$WORK/tp_route30" "$WORK/ihc_k$k" --drafts "$k"
python3 -B stage_window.py "$WORK/ihc_k$k" "$WORK/window_k$k"
python3 -B stage_rope.py "$WORK/window_k$k" "$WORK/rope_k$k"
```

Compare at fixed client concurrency. At concurrency 8 a complete
verification batch has 24, 32 or 48 rows for K=2, 3 or 5 before padding.
Use the measured count of accepted tokens per attempt, the client
TPOT and the effective graph shape. A shorter draft reduces verified
rows and can also lower accepted tokens per step.

### IndexPool packed writes

Start from the TP4 DFly3 MRoPE trial. The source page contains 64
entries, with 8,192 quantized bytes followed by 256 scale bytes. Physical
page stride can exceed this payload. Keep the original path for other
layouts and for more than 64 slots.

```bash
ops="$WORK/tp_rope30/hcu_vllm_das/models/hy_v4_flash/indexpool_ops.py"
TRITON_INTERPRET=1 HIP_VISIBLE_DEVICES="" python3 -B verify_pool_write.py "$ops" --cpu
HIP_VISIBLE_DEVICES="$TEST_CARD" python3 -B verify_pool_write.py "$ops"
python3 -B stage_pool_write.py "$WORK/tp_rope30" "$WORK/tp_poolwrite30"
```

Use a dedicated card for the second command. Compare graph and eager
writes to the pinned path over the entire destination including guards.
The CPU interpreter checks addressing only. Confirm HY4 IndexPool packed
write and capture=True on every rank before attributing benchmark changes.

### Cold greedy length comparison

After benchmarks use a separate diagnostic directory for each server.
This sweep uses synthetic histories, independent cache salts, 12 greedy
tokens and two repetitions. It tests repeatability and can help locate
the first prefix with a difference. It does not replace either long-input
replay or customer accuracy tests.

```bash
python3 -B probe_length.py --port "$PORT_A" --out "$WORK/length_a"
python3 -B probe_length.py --port "$PORT_B" --out "$WORK/length_b"
python3 -B probe_length.py --compare "$WORK/length_a" "$WORK/length_b" --out "$WORK/length_diff.json"
```

To inspect a staged cross-layer iHC run, pass the service directory and
the artifact manifest's files mapping to audit_cross_ihc.check. Each rank's
backbone graph must contain precisely the 42 MLP and 37 eligible attention
calls. Inspect the Inductor partitions for matching device IDs separately.
Repeated graph fragments can share a compiled module. Counting unique
fragment files alone does not give the number of layer calls. This checks
graph construction only. Use profile data for runtime costs.

### H16 IndexPool scoring inputs

Use the isolated TP4 MRoPE snapshot as input. In the dense paged scorer
path for up to 128 decode rows with one logits chunk, this trial packs
the padded FP8 queries and the scaled FP32 weights, gathers the per-token
block table and clamps the scoring lengths. It preserves the original
bounds for group selection. The helper requires the clamped owners from
the pinned query metadata producer. Other paths retain the original
padding and indexing operations.

```bash
python3 -B stage_score_pack.py "$ROPE_SRC" "$WORK/tp_scorepack"
HIP_VISIBLE_DEVICES="" TRITON_INTERPRET=1 python3 -B verify_score_pack.py --cpu
HIP_VISIBLE_DEVICES="$TEST_HCU" python3 -B verify_score_pack.py >"$WORK/score_pack.jsonl"
```

Use an idle HCU for the last command. Check all 22 cases, including
non-contiguous tables and changed owner IDs on graph replay. Compare
median times in reference and trial order, then confirm four workers log
`HY4 IndexPool score pack` during graph capture at the intended row
count. Rerun the unprofiled service for both request lengths before
drawing any throughput conclusions. This trial does not install a patch
in the serving package.

### Projection pair checks on the local HY4 checkpoint

Use a dedicated device. The HCU experiment loads the two unquantized
FP32 projections and the two BF16 projections in each of the 12 compressed
indexers. Activations are synthetic. It tests the separate and concatenated
weight layouts over the same inputs. Graph timing uses layer 5. The FP32
measurement includes the reduction and norm. The BF16 measurement includes
the head weight conversion. Changing the GEMM shape can change rounding.

```bash
HIP_VISIBLE_DEVICES="" python3 -B verify_index_pairs.py "$MODEL" --cpu
HIP_VISIBLE_DEVICES="$TEST_HCU" python3 -B verify_index_pairs.py "$MODEL" >"$WORK/index_pairs.jsonl"
```

Inspect all three mismatch counts per shape (each projection and the
downstream check). Retain mismatches and avoid selecting a new service
path from latency alone. The alternatives were motivated by the
[merged value and gate projection in vLLM](https://github.com/vllm-project/vllm/blob/36735366b89758f294b650bb263e6812f3c41a6b/vllm/models/hy_v4_flash/nvidia/compressed_indexer.py#L70-L80)
and the [key and head projection in SGLang](https://github.com/sgl-project/sglang/blob/493fe054b13d73c28676514464d13b9da01ffef5/python/sglang/srt/models/hunyuan_v4_flash.py#L512-L524).

### Local gate overlap during TP4 decode graph capture

[Ascend's graph decode implementation](https://github.com/vllm-project/vllm-ascend/blob/3f890258a62f558a234ab4d8b8c9bd4c1223eb41/vllm_ascend/models/hy_v4_flash/attention.py#L1305-L1330)
schedules its output gate independently of paged attention. This experiment
uses a per-device HIP stream for the existing local W4A8 model's linear
gate. It joins before sigmoid and projection. The gate buffer adds a copy.
Concurrent execution and contention must be checked on the target HCU.

```bash
python3 -B stage_attention_gate.py "$ROPE_SRC" "$WORK/tp_attngate"
```

Keep the generated plugin in its own process as this changes a private
operator schema. Use the TP4 DFly3 rotation recipe and fresh compiler
caches. Verify graph capture messages for 32 rows at local widths 2048
and 4096 on all four ranks. Check parity and the unprofiled client
against the rotation control. Eager calls run the original projection
on the main stream and copy the result to the new output buffer.

### TP4 diagnostics and isolated staging

Use the same pinned rotation tree as the score-pack trial. For the
combined tree, retain both standalone HCU probe logs and verify both
capture messages on all ranks. The original source directory stays intact.

```bash
python3 -B stage_index_combo.py "$ROPE_SRC" "$WORK/tp_combo"
python3 -B group_marks.py "$MARKS_OUT/summary.json" "$WORK/phases.csv"
```

The second command reads the summary from run_marks.py on the
instrumented window tree. Each number is a median over 12 samples per
layer, then over sampled layers of the same kind, then over ranks.
The CSV also preserves each rank separately. Intervals crossing streams
are excluded. Probe costs, overlapping work and unsampled layers limit
extrapolation. Time the uninstrumented service independently.

For short-row expert input preparation, use a dedicated idle device.
The negative tests inspect the fused bounds predicate directly. Valid
graph replays include the original asynchronous assertion. Compare all
four output tensors, including partial padding and masked NaNs.

```bash
set -e
MODEL_SRC="$ROPE_SRC/hcu_vllm_das/models/hy_v4_flash"
HIP_VISIBLE_DEVICES="" TRITON_INTERPRET=1 python3 -B verify_routes.py \
  "$MODEL_SRC/w4a8_route_prepare.py" --cpu
HIP_VISIBLE_DEVICES="$TEST_HCU" python3 -B verify_routes.py \
  "$MODEL_SRC/w4a8_route_prepare.py" >"$WORK/routes.log"
python3 -B stage_routes.py "$ROPE_SRC" "$WORK/tp_routes" "$WORK/routes.log"
```

Separately compare 4, 1 and 2 waves with the same FWHT kernel, layout
and FP32 butterfly order. Exercise normal, near-zero, high magnitude,
signed zero, nonfinite and sparse inputs. Keep both FP8 bytes and FP32
scale bytes unchanged. Per size, a candidate must win at least eight of
nine paired timings and have a lower median. Unseen sizes retain four
waves. Confirm the selected rows were actually captured on all ranks.

```bash
set -e
HIP_VISIBLE_DEVICES="$TEST_HCU" python3 -B verify_fwht.py \
  "$MODEL_SRC/indexpool_triton.py" >"$WORK/fwht.log"
python3 -B stage_fwht.py "$ROPE_SRC" "$WORK/tp_fwht" "$WORK/fwht.log"
```

### Cache history check outside performance runs

An isolated, warm single-engine TP4 service should have no other clients.
The order probe fills three long prompts, each with a distinct cache salt,
first serially and then concurrently in two submission orders, with a new
salt per prompt on every pass. Each fill generates one token. The two
subsequent serial visits generate 32 tokens each. Require zero aggregate
hits on cold fill, at least 99.9% hits per revisit and zero preemptions.
Submission times establish client overlap only. Actual GPU grouping needs
scheduler data. An output difference is a diagnostic failure. Preserve
the complete directory, including failed runs, outside the repository.

```bash
python3 -B probe_fill_order.py --port "$PORT" --data "$DATA" --out "$WORK/order"
python3 -B audit_cache_history.py "$SWEEP" "$TAG" >"$WORK/history.json"
```

The second command is offline. It expects the same service's ordinary
greedy checks and independent cold checks under directories suffixed
_greedy_plain, _greedy_scores and _salt30. Their fill history and timing
can differ. Ordinary checks lack per-request cache counters. A discrepancy
alone cannot identify a faulty kernel or establish the cause.

### Checking fill boundaries

After all timing, run this diagnostic on an idle single-engine TP4 service
with scheduler token budget 512 and APC. Keep the ordinary prompt files local.

```bash
python3 -B probe_fill_offset.py --port "$PORT" --data "$DATA" --out "$WORK/offset"
```

The second chat prompt stays fixed. Only the synthetic leading request
changes length. Independent cache salts prevent earlier trials from supplying
KV. The script checks actual input counts, cold and hot cache counters,
overlap at the client, greedy top scores and repeated 32-token replies.
The output lists the first divergence, if any. Confirm actual scheduler
boundaries separately before assigning a cause.

### Testing the IndexPool Top511 postprocessor

Native Top512 produces an unordered list. Keep its membership, numerical
rank and tie rule unchanged. The trial removes one lowest-ranked candidate
by reduction and sorts the remaining logical IDs once. A repeated worst ID
loses only one occurrence. The source hash pins the provider implementation.

```bash
REF="$TP4_ROTATION/hcu_adapter/kernels/indexer_topk_lightop.py"
HIP_VISIBLE_DEVICES=-1 TRITON_INTERPRET=1 python3 -B verify_top511.py "$REF" --cpu
HIP_VISIBLE_DEVICES="$FREE_GPU" TRITON_CACHE_DIR="$WORK/triton" \
  python3 -Bu verify_top511.py "$REF" >"$WORK/post.log" 2>&1
python3 -B stage_top511.py "$TP4_ROTATION" "$NEW_TREE" "$WORK/post.log"
```

Run on a free gfx938 64 CU device after service timing. The probe compares
outputs on identical candidate lists across 10 inputs and records nine
interleaved graph timings for each size. Staging requires matching output on
all trials and a qualified setting for 4, 32 and 64 rows. Other unqualified
sizes stay on the original implementation. Check four rank capture logs,
end-to-end accuracy, and timed client results separately. The probe does
not measure the preceding native selection or predict total TPOT.

### Balanced four-device TP2 DP2 test

Use a fresh directory alongside the TP4 DFly3 rotary tree. Attention uses two TP2
groups. With EP disabled and PCP1 the vLLM MoE layer flattens TP2 and DP2
into ETP4. Keep the N384 table and selector (1536 / 4) from the TP4 tree.
The N768 table applies to a standalone two-device TP2 server. Using it on
this four-device configuration fails during weight loading at M=1.

```bash
python3 -B stage_tp2dp2.py "$WORK/tp_rope30" "$WORK/tp_d2r30"
python3 -B verify_index_carry.py "$WORK/tp_rope30/hcu_vllm_das/models/hy_v4_flash/indexpool_prepare.py"
```

Set candidate.py --src to the new directory and use the following arguments
in addition to the existing model, tokenizer, run, devices and port options.

```bash
--tp 2 --dp 2 --budget 512 --fraction 0.84 --draft-sample probabilistic \
  --drafts 3 --stripe-new --private-engram --offload
```

Validate first and add --start to serve. Keep the default standard rejection
sampler. Record graph capture, replica placement and both per-replica cache
audits. At total concurrency 8 each replica should carry four clients with
warm request affinity. Compare against the same 4-card TP4 rotary settings
at total concurrency 8. Report CPU Engram on the DP pair and device Engram on
TP4. These measurements compare deployable configurations and do not isolate
hardware effects. The separate carry probe uses synthetic chunk boundaries
and checks kernel output only.

### Recording complete HIP Graph events on DTK 26.10

The profile launcher exports `HIP_GRAPH_ACCUMULATE_DISPATCH=0` before
executing the server. For a separate manual profiler set this on the worker
processes before starting Python. Keep timed runs separate. Check coverage
with `probe_moe_trace.py OUTPUT --index 1` on an available device. Compare
Eager and Graph event names, counts and coverage against device events.
A blank interval in Kineto alone does not establish device idleness.

For the original TP4 DFly3 trace, use `python3 -B annotate_tp4.py PREFIX
--graphs G0 G1 G2 G3 --traces T0 T1 T2 T3` with each rank's
`backbone/computation_graph.py` and gzipped trace in TP rank order.
The extra inference track duplicates collective intervals for inspection.
Never add it to the device work. Operator roles follow graph order and
require the original 146-call structure. For four-rank all-reduce diagnostics
pass `--chain 16 --diagnose` to bench_ar.py under torchrun. It checks rank
agreement, records differences against a host sum rounded once to BF16,
and still fails exact parity if AITER differs from RCCL.
