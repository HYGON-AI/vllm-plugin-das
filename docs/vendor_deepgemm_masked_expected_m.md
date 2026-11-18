# Vendor requirement: masked-GEMM `expected_m` semantics (DeepGEMM / LightOp)

Scope: the proprietary HCU wheels' grouped masked kernels consumed by
`vllm_hcu/model_executor/layers/fused_moe/experts/batched_deep_gemm_moe.py`:

- `deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc`
- `deepgemm.m_grouped_i8_gemm_nt_masked`
- `deepgemm.m_group_gemm.m_grouped_fp8_gemm_nt_masked_ll`
- `lightop.activation.fuse_silu_mul_quant_ep(..., expect_m=)`
- `lightop.activation.fuse_situ_mul_quant_ep(..., expect_m=)`
- `lightop.activation.fuse_silu_mul_clamp_quant_ep(..., expect_m=)`

## Observed behavior (trace evidence, 1114 Kimi-K3.1 decode trace)

The `F<float>` masked-GEMM family's duration scales with the host-side
`expected_m` argument, not with the actual routed rows: the kernel's inner
loop walks the full envelope even for experts whose `masked_m` row count is
far smaller. With the upstream even-load-balancing estimate
(`total_tokens * topk / num_experts` rounded up to 16), hot-expert-skewed
decode steps pay a multi-x dead-loop overhead.

## Requirement (contract we depend on)

1. **Correctness is bound by `masked_m`, not by `expected_m`.** Rows at or
   beyond `masked_m[e]` for expert `e` must never contribute to the output —
   accumulate with beta=0 into untouched workspace, or skip reads entirely
   (`skip_zero` semantics). Rows below `masked_m[e]` must be computed fully
   regardless of how small `expected_m` is relative to `masked_m[e]`.
2. **`expected_m` may only bound scheduling/launch.** It may size the grid,
   tile loop, or per-expert barrier scratch. It must NOT clamp the reads of
   `masked_m[e]`, the workspace pointer arithmetic, or the store range of
   valid rows (`row < masked_m[e]`).
3. **Store after envelope overflow is undefined-but-bounded.** If a kernel
   chooses to write padding rows (any content) for `masked_m[e] <= row <
   expected_m`, downstream consumers never observe those rows: the combine /
   `topk_weight_and_reduce` stage reads strictly `masked_m` rows. Writing
   them must still stay inside the (`E, max_num_tokens, N`) workspace
   allocation — never index past `max_num_tokens`.

## Consumer change enabled by this contract

`id: tighten-expected-m` — **default OFF** since the 2026-11-18 nmz22
controlled A/B: with the policy enabled (`VLLM_HCU_K3_MOE_TIGHTEN_EXPECTED_M=1`,
set `=0` or leave unset to bypass) the vendor dispatch selected the
`MT64x128` masked-GEMM configuration instead of `MT16x128` and the decode
step went from 38.77 ms to 42.17 ms at bs16/4000/128 (same commit tree,
same bench). The policy replaces the even-split estimate with
`round_up(max_e masked_m[e], 16)` clamped to `[16, max_num_tokens]`
(`expected_m_policy.tighten_expected_m`). Re-enable it for experiments when
a wheel/config generation actually benefits; it is safe iff requirement 1
holds — if a wheel violates it, keep the policy bypassed: the patch is fully
bypassed at the policy function.

## Ask

Vendor to confirm points 1–3 for the current wheel generation, and
(optionally, for a future generation) accept `expected_m=0` as "derive the
envelope from `masked_m` on device", eliminating the host-side estimate
entirely.
