# V4 DeepEP auto transport on v0.33

Old Plugin sources: `1228d9e`, `7a0e4e8` and `38560f1`. Core remains unmodified.
The paired Adapter supplies the explicit all-to-all manager/communicator
registry; this Plugin supplies the `deepep_auto` schema, communicator, jointly
sized HT/LL buffer and descriptor-scoped capture intent.

Use the real Core descriptor: HT for prefill/PIECEWISE, LL for FULL decode.
Keep distinct 512-token PIECEWISE and 384-token FULL capacities. Do not infer
decode from a small token count or spoof the process-wide capture predicate.

HT dispatch needs host-visible dynamic counts. Use Core's
`eager_break_during_capture` around that kernel with static routed and shared
outputs; keep surrounding segments and FULL/LL captured. Consume the real
SharedExperts result inside every boundary call, and publish its static output
to the outer consumer only while constructing the capture. Otherwise replay
retains Python state and can assert or reuse stale shared results.

Focused tests: `tests/vllm033/test_deepep_auto.py` and
`tests/vllm033/test_dsv4_breakable.py`. Native evidence under the model project's
`run/shared-state-native-20261212_1855` includes three changed-input Core Graph
waves with real GPU weak references and SharedExperts state, all with zero
observed error. This is not independent random distributed qualification.

The model activation/checkpoint feature is a subsequent dependent commit.
Install the complete model branch `port/deepseek-v4-0731-mixed-w4a8-v033` from
both `gaoffang/adapter-das` and `gaoffang/vllm-plugin-das` for the integrated
result. Original-command DP8/EP8 serving, main/draft FULL_AND_PIECEWISE capture,
64 concurrent short requests and full HumanEval pass. Target and v0.28 both
score 160/164 (97.5610% single-sample Pass@1); task81 improves, task129 regresses.
The combined CPU cohort passes 166 cases with 10 hardware skips. Evidence:
`run/qualification-20261212_1854`, `run/functional-final-20261212_1908` and
`run/final-cpu-20261212_1924`. No throughput or cross-hardware claim is made.
