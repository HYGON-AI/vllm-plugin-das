# Vendor contract: masked W4A8 MoE GEMM `MODE` selection (gfx938 DeepGEMM)

Status: **shipped default-on with kernel-level evidence only.** No serve A/B
(TPOT) and no GSM8K/accuracy run has been done for this pin yet -- see
"Pending validation". Measured against deepgemm
`2.1.0+dtk2604.torch2110.2610081222.g4327ec` in container
`lwc-kimik31-test` (`vllm 0.28.1+dtk2604.torch2110.2609171627.g77acaf`,
gfx938, masked HIPC path). Owner: plugin (`vllm_hcu`).

Precedent for treating this as not-yet-closed: the P1 envelope tightening
(`docs/vendor_deepgemm_masked_expected_m.md`) also looked fine in isolation
and turned out to be a +3.4 ms/step regression in a controlled serve A/B, so
kernel-level wins are only provisional until the serve A/B lands.

## 1. What the wheel does today

`deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(...)` picks its kernel through

```python
select_w4a8_hipc_masked_mode(expected_m, n, k)   # deepgemm/configs/w4a8_masked_hipc.py
```

whose table (identical for both K3 MoE shapes) is:

| expected_m | 1 | 2 | 4 | 8 | 16 | 32 | 64 | >=128 |
|---|---|---|---|---|---|---|---|---|
| MODE | 1162 | 1162 | 1162 | 1162 | 1162 | 1322 | 1642 | 1644 |

The table keys **only the expected envelope**; `n` and `k` are passed in but
do not change the pick at the deployed decode envelopes. That is wrong for
the K3 down projection, which has a short K.

## 2. Measured consequence (both fleet layouts)

Container lwc-kimik31-test, GPU dev0, median of 20 iterations, empirical
HBM copy bandwidth 1379 GB/s, K3.1 Pro W4A8.

**Layout A -- 32-rank production service** (dp8 x tp4, enable_expert_parallel,
EP=32): each rank owns 28 of 896 experts and the expert weights are *not*
tensor-sharded, so the masked GEMMs see gate_up N=6144, K=3584 (294 MB of
weights per call) and down N=3584, K=3072 (147 MB). The production trace
(dp0_pp0_tp0_dcp0_ep0_rank0.1794627291630237650, 26 decode steps) reports
205 masked calls and 37.2 ms of masked time per step, i.e. 181 us per call --
consistent with 308 MB/call at ~1.7 TB/s, which is exactly the bandwidth this
shape reaches below, and excludes a TP-sharded reading (that would imply
0.3 TB/s).

| GEMM | envelope | auto MODE | auto ms/call | auto GB/s | pinned MODE | pinned ms/call | pinned GB/s | gain |
|---|---|---|---|---|---|---|---|---|
| gate_up | 16 | 1162 | 0.2294 | 1344 | 1162 (same) | 0.1995 | 1545 | **no device change** |
| gate_up | 32 | 1322 | 0.2190 | 1407 | **1162** | 0.2079 | 1483 | **-5.1%** |
| gate_up | 64 | 1642 | 0.2908 | 1060 | **1162** | 0.2238 | 1378 | **-23.0%** |
| down | 16 | 1162 | 0.1429 | 1079 | 1162 (same) | 0.1203 | 1281 | **no device change** |
| down | 32 | 1322 | 0.1458 | 1057 | **1162** | 0.1248 | 1235 | **-14.4%** |
| down | 64 | 1642 | 0.1846 | 835 | **1162** | 0.1348 | 1143 | **-27.0%** |

**Layout B -- 8-rank 12-layer service** (dp2 x tp4, EP=8): 112 experts per
rank with TP4-sharded weights, so gate_up N=1536, K=3584 and
down N=3584, K=768.

| GEMM | envelope | auto MODE | auto ms/call | auto GB/s | pinned MODE | pinned ms/call | pinned GB/s | gain |
|---|---|---|---|---|---|---|---|---|
| down | 16 | 1162 | 0.2036 | 757 | **1002** | 0.1318 | 1170 | **-35.3%** |
| down | 32 | 1322 | 0.2736 | 566 | **1002** | 0.1392 | 1055 | **-49.1%** |
| down | 64 | 1642 | 0.3418 | 428 | **1002** | 0.1411 | 948 | **-58.7%** |
| gate_up | 64 | 1642 | 0.3600 | 857 | **1644** | 0.2472 | 1202 | **-31.3%** |
| gate_up | 16/32 | 1162 | 0.2490 | 1326 | (keep vendor) | -- | -- | -- |

Envelopes above 64 were not measured on either layout, so both pins stop
there (the sharded gate_up pin runs from 64 up because at 64 and above the
vendor table itself returns tiles that were measured against 1644).

## 3. Plugin policy

`vllm_hcu/model_executor/layers/fused_moe/experts/w4a8_masked_mode_policy.py`:

* armed only for the measured wheel (`MEASURED_DEEPGEMM_VERSION`) and the
  measured shapes: `(n, k) == (3584, 768)` for down, `(1536, 3584)` for
  gate_up; anything else keeps the vendor selector;
* armed statically, with no runtime probe. An earlier draft probed on the
  first eager call; that cannot work here because decode CUDA graphs are
  captured before any eager decode call, and a graph keeps the kernel it
  recorded, so a probe-gated pin would arm too late to affect decode at all.
  The gates are instead: wheel identity, a launcher that advertises a
  `config` parameter (checked with `inspect.signature`), the exact shape, and
  the measured envelope window. The launcher call is not wrapped in
  `try/except`, so a rejected MODE surfaces as a real launch error instead of
  being silently downgraded after graphs already captured the pinned kernel;
* `down`, `expected_m <= 64` -> `MODE = 1002`;
* `up`, `expected_m >= 64` -> `MODE = 1644`;
* **default off**; `VLLM_HCU_K3_MOE_W4A8_MODE_PIN=1` enables the pin for a serve A/B (the production decode envelope of 16 gets no device change, so there is no reason to arm it by default);
* one INFO line per (GEMM kind, envelope) on first pinned use, so a plain
  serve log proves the pin fired at the envelope you care about; one WARNING
  for a wheel mismatch or a launcher without a `config` parameter, which makes
  a silent no-op visible;
* "bit-exact" above is a statement about the measured build, not a runtime
  guarantee -- a fault inside the kernel would surface later, so `MODE` ids
  must be re-measured when the wheel changes.

## 4. Pending validation

0. The pin ships **off**. The operator enables it per serving run
   (`VLLM_HCU_K3_MOE_W4A8_MODE_PIN=1`) for the production A/B; at the deployed
   decode envelope (16) the vendor already returns MODE 1162, so the A/B only
   moves at envelope >= 32 (concurrency >= ~120 on the 32-rank ramp) and on the
   8-rank 12-layer service (down GEMM, -35 % per call).

1. Serve A/B TPOT on the deployed model (`VLLM_HCU_K3_MOE_W4A8_MODE_PIN=1`
   vs `=0`, same tree/bench). Projected from the microbench: ~0.09 ms per MoE
   layer per decode step, i.e. ~8.6 ms/step of the 93-layer masked-MoE slab
   at bs64 decode (~1.1 ms/step on the 12-layer bench). That number is a
   projection, not a measurement.
   Projection for the 32-rank production service (measured masked 37.2 ms/step
   at 205 calls): ~0.025 ms per GEMM call at envelope 16, i.e. about
   **-4.8 ms/step** (-1.9% of a 249.8 ms step); at envelope 32 it grows to
   ~-7.7 ms/step. Also unverified until the A/B runs.
   Serve-log check (necessary, not sufficient): the pinned lines carry
   `expected_m=<envelope>`, and a line with the decode envelope (~16) must
   appear before `Graph capturing finished`. That proves at least one decode
   capture size was pinned; it does not prove every captured batch size was,
   because larger capture sizes can have an envelope above 64 (down) or a
   missing `DPMetadata` fallback to `max_tokens_per_expert` skips the down pin
   (that fallback already logs its own warning).
2. GSM8K smoke on the same tree to confirm end-to-end accuracy (the bit-exact
   evidence above is synthetic-input kernel level).
3. Re-measure if the DeepGEMM wheel changes; the pin is a no-op then and a
   new measurement is required.

## 5. Ask to the vendor

1. Make `select_w4a8_hipc_masked_mode` shape-aware: the short-K masked GEMM
   (K <= 1024) should not receive the same tile as the wide gate_up GEMM at
   envelopes <= 16.
2. Confirm that `MODE 1002` / `MODE 1644` are contract-stable identifiers for
   W4A8 masked HIPC weights (they are stable enough for us to pin, but 1002
   is currently an internal constant, `_MASKED_MARLIN2_INTERNAL_MODE`).
3. Publish the per-shape/per-envelope preferred MODE table (or a calibration
   tool) so consumers do not have to microbenchmark a 3584x768 down GEMM to
   discover a 1.7x mispick.
