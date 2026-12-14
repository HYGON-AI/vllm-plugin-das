# V4 publication review fixes, 2026-12-14

PRs 662 and 654 have paired changes. They retain separate quantization owners
and share model publication, one runner factory, transport dispatch and DSpark
selection. The shared product files are identical across both branches.
A real Git merge of the two corrected branches completes without conflicts.

CPU source validation uses Core 3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d and
Adapter 8b6675aaa0cc8f8ef99dfc1372b725b74d619ef6 in container
gf_test_vllm_033_1130, with GPUs hidden and automatic Plugin activation disabled.
The tests explicitly call the real Adapter extension API, process lifecycle,
Core ModelRegistry/schema and Adapter runner registry. Runner/model constructor
leaves are CPU doubles; native transport and arithmetic are not exercised.

| Source combination | CPU result |
| --- | --- |
| Mixed PR alone | 109 passed, 14 peer-only skipped |
| FP8 PR alone | 110 passed, 8 peer-only skipped |
| Actual Git merge, both model/transport cohorts | 191 passed |
| Mixed package/metadata/wheel boundaries | 5 passed |
| FP8 package/metadata/wheel boundaries | 5 passed |

The initial source-path union exposed the expected newer FP8 cleanup interface
missing from the mixed baseline; a real Git merge includes that FP8 change and
passes the combined suite. The initial wheel attempts hit root Git ownership
checks; exact repository safe.directory entries allowed the subsequent builds.
No global wildcard trust exception was added.

Coactivation covers both orders, standalone enablement, repeat activation,
factory uniqueness, both actual quant config classes, foreign-owner refusal,
non-V4/Core fallback and shared scale-alias/DSpark scope. Mixed post-load tests
also cover speculative_config=None, zero and five tokens under eager/Graph
configuration. FP8 construction retains unswizzled scales and separate FULL/LL
capacity from larger PIECEWISE buckets.

Raw passing logs are stored beside this file. Historical HumanEval results are
not reclassified as validation of these revised sources. This review fix did
not rerun GPU serving, native Graph replay or full HumanEval. Both paired fixes
must be merged before claiming the coinstalled configuration is supported.

## Follow-up: process-local activation

The 2026-12-14 follow-up moves inherited-publication validation into the
lifecycle transaction and adds real fork/failure-latching tests. The updated
merged CPU cohort passes 199 tests without skips. See
[fork policy and validation](fork-policy-20261214.md): an inherited active
Adapter runner still fails closed with a spawn diagnostic; GPU fork support
is not claimed.
