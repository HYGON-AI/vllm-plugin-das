# Hy3 Channel INT8 EP8 migration

## Ownership and admission

Reuse Core's model, compressed-tensors weight loading, routing, expert-map and
prepare/finalize reduction. Plugin supplies the optional INT8 expert provider;
no new Adapter production change was needed in this case.

The added admission profile is BF16 on gfx936, EP8 with 192 global/logical
experts and 24 local experts per rank, hidden4096, intermediate1536 and top8.
Check actual local w13=[24,3072,4096] and w2=[24,4096,1536], contiguous
int32 expert_map, device identity and unpadded storage. Preserve existing EP2
admission independently; a matching expert count alone does not qualify a topology.
This profile does not establish DP/PCP/SP/EPLB or other collective support.

Trace Core's actual dispatch and final reduction before extending topology:
local experts cannot recover off-rank routes without the matching communication
owner. Do not fake framework capability or add an all-reduce on top of Core.

## Why the native plan is refused

The recorded AITER component recheck failed numerical comparison: 77.1% of
elements mismatched. Preserve that RED result. The initial Plugin profile forced the
existing whole-call Core Triton fallback, even if vendor lookup returned a plan.
Do not remove that guard based on a successful model startup, admit a future
packing plan implicitly, or reuse the EP2 global ASM profile for EP8.

Any attempt to retire the guard needs actual checkpoint scale/loading checks,
independent MoE numerics with off-rank routes and empty local work, changed-input
Graph replay, real collectives, and the model evaluation on the final package pair.
A selector/shape test is not numerical evidence. Keep fallback and native timings
separate; no native acceleration claim is supported by the historical run.

## Historical evidence and reuse

Service run20261208_111743 reached Application startup complete.
HumanEval152/164 (92.68%) belongs to that original source/native combination.
The gfx936 candidate Core binaries are an explicit runtime dependency;
arbitrary installed binaries and a fresh wheel have not thereby been qualified.
This score does not qualify the failed native plan, performance or clean exit.

Read [the launch command and retained report](../../../docs/validation/hy3-int8-ep8-v033/README.md)
before reproducing. Freeze actual Core/Adapter/Plugin commits, native library
identity and checkpoint bytes for a new run. Record runtime provider/fallback
and MTP/Graph settings, not only --moe-backend aiter.
Preserve old evidence scope after a code or package update.


## Subsequent 028 contract candidate

The exact Hy3 geometry now has an early028-contract branch before the legacy
fallback guard. It selects the vendor plan and prepares weights/scales as028 did;
no solution keeps Core fallback. This is a candidate, not independent numerical
qualification: actual028 and033 AITER agree on saved synthetic inputs, but both
differ from Core fallback. Preserve both findings. Later HumanEval150/164 is a
separate cohort with two additional failures; do not claim improved precision,
ASM acceleration or equivalence. See the subsequent-run section in the linked
validation record. Keep the helper source provenance and existing EP2 branch.

## Review correction: production remains fallback

The subsequent028-contract early execution branch was removed from production after review.
It bypassed the unqualified-plan guard and omitted solution-specific expert-map and shuffle contracts.
The exact028 helper is retained only at tools/diagnostics/hy3_dispatch_028.py for comparison, not imported by production.
All Hy3 native plans remain refused until independently qualified; original canonical tensors reach Core fallback.
The150/164 report describes the removed experimental path only, not the current production route.
The independent811 tool candidate is unchanged and remains experimental.
