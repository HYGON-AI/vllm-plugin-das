# HY4 Flash W4A8 · unified P/D deployment

## Stock vLLM 0.33, identical sources on P and D

Use the same plugin and adapter on every node with the original decoder's vLLM package. The producer's IndexPool write path lives in `adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/pcp_global_write.py` and `pcp_runner.py`. The Adapter V2 runner factory selects it for a supported HY4 Flash PCP producer. The decoder continues to use its normal runner.

Keep the original role configurations, including both PCP settings on P (`HCU_HY4_FLASH_EXPERIMENTAL_PCP=1` and `hy4_flash_pcp=true` in the additional configuration). Set `HCU_HY4_FLASH_REQUIRE_STOCK_CORE=1` on all nodes. It rejects the historical Core backport and emits each model worker's import paths. Verify the package and source manifests before starting each role. The selected vLLM tree must include the original native libraries. No core patch or write to the installed vLLM tree is needed.

## Historical qualification before the plugin-owned PCP implementation

The `proj_033_hy4_flash_w4a8` branch now contains both P and D implementations in one source tree. Install `adapter_extension` from the same revision on all roles; select the role with its launch configuration. Separate plugin branches or P/D checkouts are no longer required.

The integrated adapter tree was qualified at `fc84eabb0033dc2280fed0b8a581b5c429563cd5` on 2026-12-21. Packaging commit `4c69831e` adds this note and the exact proxy files used for qualification without changing that adapter tree. The delivery branch also preserves upstream naming revision `80ec0c84`: its only adapter change is a MiniMax-specific error message. Every other adapter file, including all HY4 Flash implementations, is byte-identical to the qualified tree. No HY4 arithmetic, launch policy or communication code changes in this final integration.

| Role | Qualified configuration |
|---|---|
| P × 2 | Each uses eight BW1000/gfx936 cards, TP1/PCP8/EP8, DP1/PP1, MegaMoE high-throughput, PIECEWISE Graph, 16 GiB KV per card |
| D × 1 | Four cards, TP2/DP2, no EP, expert TP4, AITER, FULL_AND_PIECEWISE Graph, fixed DFly5, 24 GiB KV per card |

Both producers and the decoder loaded the same manifest of 346 adapter files. The integration preserves the P kernels from `7af89bac` and incorporates the D TP/DP Graph, routing and window optimizations from `5a7cafef`. Unlike the earlier history-only `ours` merges, this is a combined runtime tree.

Validation completed for this integrated tree:

- CPU regressions: 450 passed, 10 device tests skipped, and 175 subtests passed. Skipped cases are not counted as device passes.
- Native PD: 12 known-answer requests plus 32 HumanEval requests; all 44 transfers verified.
- HumanEval32: 32/32, zero request or scoring errors, no output-token-limit hits.
- Actual worker inspection: both eight-rank PCP/EP producers, decoder TP/DP Graph and DFly, source hashes, captured window sizes and routing slots checked.

Full-length performance revalidation is running for 61440/6144 and 256000/1280, actual APC 85%, C=1/2/4/8/16/32, with separate full-output warmup and 2C measured requests. The functional and accuracy checks above do not establish a throughput gain, production tail-latency capacity or customer SLA acceptance. Historical curves from the earlier separate source revisions remain historical results until replaced by this run.

The matching wrapper and proxy from the 2026-12-21 qualification are available together at commit `4c69831e`. The historical proxy SHA256 was `eb5ece79778d7d57a97bd78cef1dcabec290efb775cb418d682db3e36a3c23b3`. The current [proxy documentation](experiments/hy4_pd_proxy/README.md) lists the active digest, JSON forwarding changes and CPU checks. Run `experiments/hy4_pd_proxy/serve_pd_fresh_20261218.py` for health and model discovery. It uses paired stream cleanup and fresh producer connections without retries.

This unifies the plugin revision, not every external dependency. Use the matching Python 3.12 / Torch 2.13.0 / DTK26.10 / Core0.33 image and driver, DeepGEMM MegaMoE, DeepEP and AITER versions. The December 21 qualification used a historical Core PCP backport on P and the original Core on D. The stock deployment above supersedes that arrangement.

Weights, binary wheels, images, client data and private raw performance records are not included. The public cookbook contains the role commands and environment requirements. Local validation evidence is under `hy4_maas_opt_20261207/unified_pd_validation_20261221_v1` and the corresponding `_he32` directory.
