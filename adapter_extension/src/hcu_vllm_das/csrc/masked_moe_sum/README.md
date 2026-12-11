# Masked MoE Sum (`libmasked_moe_sum_v1.so`)

Pure-HIP `gfx936` masked MoE reduction kernel that skips remote / invalid EP routes (`topk_ids` out of range or `expert_map[gid] < 0`).

- Eliminates `second = torch.zeros((M, top_k, H))` zero-initialization before `asm_fmoe_a8(..., mode=1)` (saves 43 memsets per decode step in Qwen4 + MTP3).
- Skips ~50% of `second` HBM reads on EP=2 while remaining 100% bit-exact with `torch.zeros` + `ops.moe_sum`.
- Toggle: `VLLM_HCU_MASKED_MOE_SUM=1` (default on).
