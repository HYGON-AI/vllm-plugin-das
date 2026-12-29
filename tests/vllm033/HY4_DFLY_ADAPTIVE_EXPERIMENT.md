# Flash DFly Adaptive Verification Candidate

This experiment adapts vLLM PR [#71287](https://github.com/vllm-project/vllm/pull/71287),
head `c85085cc9ee22985ab87270f61859eea89acc741`, to the installed HCU Core ABI.
It is default off and has not qualified whole-model generation or performance.

The existing DFly sampling fast path bypassed Core's acceptance prediction. The
adaptive path now calls the installed `DraftModelSpeculator.sample_draft`, with
its raw Tensor logits cache ABI, so greedy and probabilistic drafts both populate
the confidence buffer. Core retains ownership of online estimator construction,
verification feedback, verification budget selection, and batch compaction.

The target FlashMLA metadata builder advertises the verification query bound and
permits nonuniform decode lengths only for the explicitly enabled experiment.
Other backend defaults remain unchanged. This follows the upstream metadata
change but still needs HCU kernel validation: host query lengths can understate
individual device query lengths, and padding requests can have zero queries.

## Enable

In a text-only Flash graph configuration, set
`"enable_adaptive_verification":true` in the standard `--speculative-config`
option. The target and draft both need graph execution and standard rejection
sampling. Expert ownership, KV layout and verifier capacity checks still apply.
Fixed-width DFly runs with the original defaults.

## Validation

`test_hyv4_flash_dfly_adaptive_cpu.py` checks explicit admission, the native Core
varlen backend gate and decode split, and native sampler/verification feedback
integration. Its recorder is a CPU double for acceptance estimation, not a
numerical validation of the HIP estimator.

`test_hyv4_flash_dfly_adaptive_hcu.py` exercises the real estimator, CPU softmax
reference, unchanged sampling draws, request-slot permutation, all-padding
requests, and changed-input HIP Graph replays. It explicitly does not qualify
variable-length target attention or whole-model quality.

On 2026-12-09, the focused CPU selection passed 50 cases (including the existing
EP Graph and compact-prefill regressions). The two real HCU sampling/estimation
cases passed on node18 GPU7 with `HIP_GRAPH_ACCUMULATE_DISPATCH=0`, after both
customer reference workloads finished and both resident queues were empty. Logs
and exact manifests are in `hy4_maas_opt_20261207/official_feature_audit_20261209_v2/`.
These checks do not provide target-attention, whole-model, or performance results.

Before comparing deployment rankings, also require full/partial/zero target
verification budgets, mixed prefill/decode, active/idle EP ranks, real KV transfer,
and the agreed HumanEval regression threshold. Report fixed DFly5 and adaptive
DFly separately, with accepted length and actual verification-token counts.
Any remaining topology or feature gaps limit an optimal-deployment conclusion.
