# Pure-HIP Skinny BF16 LM Head & Fused LM Head + Argmax (`skinny_lm_head`)

Native `gfx936` (`v_mmac_f32_16x16x16_bf16`) pure-HIP kernels for Qwen4-35B-A3B decode
`lm_head` (`K = 2048`, `N = 248320` or `N = 124160`):

- `skinny_lm_head.hip`:
  - `skinny_mmac_bk128_gemm_launch`: High-bandwidth `BK=128` 1-pass MMAC BF16 GEMM
    eliminating `hipBLASLt`'s 2×/3× weight re-read cliffs at `M = 20, 40, 48, 64, 80`
    (`N=248320`: `1735 µs → 968 µs` at `M=40`) and boosting `N=124160` (`635 µs → 440–490 µs`).
  - `skinny_mmac_bk128_argmax_launch`: Fused `lm_head + argmax` with persistent strided `N`
    reduction in registers (zero `[M, N]` logit HBM writes!) for MTP draft steps (`get_top_tokens`).
- `build.sh`: Compiles `libskinny_lm_head_v1.so` via `/opt/dtk/bin/hipcc --offload-arch=gfx936`.
