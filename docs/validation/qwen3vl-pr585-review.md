# Qwen3-VL PR #585 review corrections

Reviewed source: `9dafca320d5514ef3b3dbadcf4fbcbdd94114557`, based on
`v0.33.0` at `1c2cacd9672102c867465d93eb94d5535b5ad520`.
AI-assisted implementation and validation in container `vllm_033_myf_qwen3.8`.
Core and Adapter repositories were read for verification and were not modified.

## Review disposition

- **Missing model classes / false healthy publication (P2): fixed.** Validate
  the complete expected target set before wrapping any constructor. Publish
  class and constructor identities only after every target is wrapped. Health
  checks reject missing/replaced classes, replaced constructors, and removed
  wrapper markers. Already-loaded modules and lazy loader completion use the
  same validation.
- **Existing CPU regressions (P2): fixed.** Extension fixtures provide the new
  hook's install/health entry points and expect its capability/imports. The
  padding tests now exercise the stride-aware path with complete metadata.
  Delivered guard tests are maintained under `tests/vllm033`, with additional
  lazy-import, publication, real Core configuration, and attention regressions.
- **`kratio=None` remapping (P2): defensive guard restored.** The initial
  subpage branch already returns before integer remapping; no `table * None`
  failure was reproduced. Restore the explicit non-None guard and remove the
  unreachable later None branch. Test both subpage/oversized routes and the
  preserved LSE gather fallback, including absent and strided output buffers.
  Let the existing `_prefill` owner retain output allocation and LSE tuple
  semantics instead of duplicating them in the routing wrapper.
- **Dense materialized tie default (P1): not reproduced through Core.** Actual
  Core `VllmConfig.with_hf_config` forwards the multimodal parent's setting to
  the text config before constructing the backbone. Six combinations of
  top-level False/True and nested absent/False/True produce identical guarded
  and unguarded results. Retain explicit/materialized flat values instead of
  blindly changing True to False. Correct the module documentation: dense
  misbinding on this Core path is not established. Installed Transformers
  5.20.2 does not give every base configuration a True default; presence must
  not be inferred solely from historical Transformers behavior.

Review sources:
- https://github.com/HYGON-AI/vllm-plugin-das/pull/585#discussion_r4794871207
- https://github.com/HYGON-AI/vllm-plugin-das/pull/585#discussion_r4794871215
- https://github.com/HYGON-AI/vllm-plugin-das/pull/585#pullrequestreview-6182860559
- https://github.com/HYGON-AI/vllm-plugin-das/pull/585#pullrequestreview-6182864911

## Validation

The original two affected CPU suites reproduced **32 failed / 49 passed**.
After correction:

| Check | Result |
| --- | --- |
| Extension, paged attention, guard, E4M3 CPU suites | 166 passed |
| Flash activation, flash attention, package boundary CPU suites | 130 passed |
| Native paged attention HCU suite | 56 passed |
| Real dense and MoE module import with installed guard | Passed |
| Ruff 0.17.6 on six changed Python files | Passed |
| Git whitespace check | Passed |

Set paths relative to the plugin repository, with sibling `vllm` and
`adapter-das` checkouts:

```bash
export PYTHONPATH="$PWD/adapter_extension/src:$PWD/../adapter-das"
export VLLM_TARGET_ROOT="$PWD/../vllm"

python3 -m pytest -q \
  tests/vllm033/test_extension.py \
  tests/vllm033/test_paged_attention.py \
  tests/vllm033/test_qwen3_vl_tie_embeddings.py \
  tests/vllm033/test_e4m3_attention.py \
  tests/vllm033/test_flash_activation.py \
  tests/vllm033/test_flash_attention.py \
  tests/vllm033/test_package_boundary.py

HIP_VISIBLE_DEVICES=0 VLLM033_HCU_TEST=1 python3 -m pytest -q \
  tests/vllm033/test_paged_attention_hcu.py
```

The HCU suite compares independent attention references and checks changed
query/cache/page-table/length/scale inputs under Graph capture and replay.
Eight added cases force the byte-span limit on small allocations and assert
that the stride-aware branch actually executes. They cover both layouts,
E4M3/E5M2 storage, and padded/unpadded pages. They do not allocate an actual
multi-GiB cache; the CPU meta-tensor test covers the real 32-bit byte boundary.

No full-model serving or HumanEval evaluation was rerun for this follow-up.
Historical PR scores remain historical results. The 32B score differences do
not establish their cause and do not exclude an accuracy regression. These
checks establish the tested contracts and numerics, not a guarantee of zero
risk for untested workloads or an installed wheel.
