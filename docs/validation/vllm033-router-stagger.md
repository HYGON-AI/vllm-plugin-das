# Instance-owned V41 router projection and Top-6

The owned FP4 decoder and the non-FP4 `HcuV41HostDecoderLayer` construction
seams bind the exact GateLinear and MoERunner router after native construction.
These seams live in `adapter_extension/src/hcu_vllm_das`, which is included in
the v0.33 wheel. The retired repository-root `vllm_hcu` tree is not a production
registration path. The PCP-only FP4+EPLB decoder does not carry a contradictory
`not validate_config` binding condition.

Native classes, checkpoint parameter names and weight storage are unchanged.
Unknown instance forwards, quantized
weights, other router tiers, DeepSeekV4 BF16-output policy, non-FP32 outputs,
TP/PCP/DCP !=1 and the existing custom-ops disable switch retain native behavior.
The optional Adapter owns tensor/device/shape qualification and the Triton
kernel. Unsupported runtime metadata calls the saved original bound method;
in-place weight reloads read the same live Parameter. return_bias follows the
native `_return` contract. There are no process-global Core replacements.

The native old GSU1 projection's reduction order can be reproduced on the
qualified generic row domain; GSU8 atomic cases remain native. The kernel does
not embed batch7, input65536, output1024 or a fixed graph batch42/48. See Adapter
`docs/v41-router-stagger.md` for the exhaustive survey and rejected proposal.

Validation artifacts live under `run/dsv4.1/033/fp8_optimization_20261123`:
`ROUTER_STAGGER_GATE.json`, the original failed all-row/native-control evidence,
maintained kernel/contract/L0 checks, real checkpoint consumer and qualified
126-scenario gate. Whole model HumanEval164 / trace / serving results must be
read separately; isolated kernel timing does not establish end-to-end speedup.

The optional fused Top-6 binds only an unmodified `FusedTopKBiasRouter`
instance with 384 experts, top_k=6, sqrtsoftplus scoring, no hash table
and no fused shared-expert slots. Other routers retain Core behavior, including
native EPLB processing around `_compute_routing`. All scoring, correction and
vision bias, token IDs, index dtype, normalization and scaling are forwarded.
Core's padding accessor trims an oversized mask; a short/malformed mask is
passed to qualification unchanged, then falls back to native validation rather
than silently dropping padding. Missing providers preserve the native method.
Only FP32 logits are admitted by the companion provider; sigmoid, BF16 and
FP16 retain native selection until separately qualified.

`VLLM_HCU_USE_CUSTOM_OPS=0` disables both bindings. `HCU_VLLM_TOPK_384_K6=0`
disables only fused selection. Switches also refuse the eager fast path after
binding; restart serving when changing a captured/compiled policy.

Review regressions exercise the owned non-FP4 constructor, actual Core router
selection with provider leaves doubled on CPU, short/long padding, hash routing,
unsupported shapes, missing providers and rollback. Installed-wheel validation
must import the packaged sources outside the repository. CPU dispatch evidence
does not establish gfx938 numerics, Graph behavior or whole-model accuracy.

The existing `run_v41_dp_engram_host_cpu.sh` acceptance replay also runs with
the master switch unset. Its parallel-config double declares tensor parallelism
and follows the mocked TP group, so the real owned constructor reaches the
router hook without weakening production admission or disabling custom ops.

## Correction-bias provider compatibility (2026-12-14)

Top-6 binding and dispatch require the Adapter's
`TOPK_384_K6_CONTRACT_VERSION == 3`, which preserves Core's FP32 square root,
score-plus-bias and subtract-bias normalization semantics. Missing/older contracts retain the
saved native router even when the default sub-switch is enabled; projection
binding remains independent. Runtime rollback and short-mask validation remain
unchanged.

The packaged Host decoder constructor test now uses the real Adapter and the
installed native routing leaf for the nonzero-bias counterexample. On gfx938,
feature OFF versus ON matches expert IDs and weights within atol=rtol=1e-5;
changing logits and bias in HIP Graph replay also matches native. CPU policy
regressions include missing/old contracts and runtime contract loss. These
operator/constructor checks do not establish multi-rank model accuracy or TPOT.

The native/Graph regression lives in
`tests/vllm033/gfx938/test_router_fusion_hcu.py` with the `hcu` marker, so
`run_v033_ci.py --tier device-gfx938` collects it. Portable policy cases remain
in `test_router_fusion_policy.py`; neither the portable tier with devices
hidden nor the gfx936 tier selects this gfx938-only numerical regression.
The runner's rejection of skipped/xfail results remains unchanged. Both files
share test-only decoder construction/ownership fixtures from
`tests/fixtures/v41_router_fusion.py`.

The follow-up validation passes 43 portable routing/runtime cases without skips,
121 stdlib CI checks, and the moved gfx938 native/Graph case. The portable
JUnit now passes the unchanged strict result gate.

## Explicit native/fused execution coverage (2026-12-14)

The earlier device parity result at `b9531c969b70e65d266b375d84df41e1a45b674a`
did not establish fusion execution: an old provider or an always-false
qualification function could make OFF, ON and capture all use native routing.
The strengthened test requires the installed v3 contract, the owned router's
binding to that exact provider object, and the saved original Core method.
Test-only counters wrap and call the actual native, qualification and fusion
leaves, preserving their results. OFF must call native once and never fusion;
ON, stream warmup and capture must each call fusion once and never native.
BF16 and FP16 logits separately exercise real provider rejection and exact
native fallback parity. The first replay and three changed-input replays
compare IDs and weights; replay does not require Python dispatch to run again.

Portable tests exercise the same binding assertions and counters with the
existing CPU leaf doubles. Missing binding and v1 contracts must fail the
coverage assertions. An always-false qualifier produces identical OFF/ON
outputs but must fail the fusion-call assertion, preserving a direct negative
control for the original false-green result. Device selection remains gfx938
only, and the strict skipped/xfail result rejection is unchanged. These checks
do not establish multi-rank model accuracy or serving performance.

The strengthened portable policy plus the existing sqrtsoftplus/runtime routing
contracts pass 56 cases without skips; their JUnit passes the unchanged strict
result gate. The 21 CI selection/result-gate regressions also pass, including
gfx938-only selection and skipped/xfail rejection. Logs and JUnit are under
`run/dsv4.1/033/community_review_round4_20261214/validation/router-round4-*`.
These CPU results do not qualify the strengthened device test.

Round-four gfx938 validation passes the strengthened real-provider/native and Graph test. Independent device processes with a v1 provider, unconditional refusal or capture-only refusal each fail at the expected coverage assertion. CPU portable checks pass 56 cases with no skips.

## Version 3 admission and numerical checks

Both constructor binding and execution check the provider version and the
two callable entry points. Versions 1 and 2, missing entries, incompatible
hidden-state shapes or devices and non-FP32 correction or vision bias go
through the saved native method. This preserves Core validation errors.
A v2 Plugin also falls back on a v3 Adapter until both packages are updated.

The gfx938 Host decoder fixture now resolves the provider through the real
module lookup. It checks a pair of adjacent logits at the sixth expert in
eager execution and Graph replay with exact native ID and weight comparisons.
The test also checks native fallback for unresolved negative logits. Three
independent controls with a v2 provider, unconditional refusal or refusal
only during capture fail the required coverage assertions. The portable
policy and routing suite passes 69 cases without skips.
