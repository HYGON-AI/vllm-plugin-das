# Kimi K3.1 RMSNorm/SiTU and INT8 quantization

This default-on path fuses eligible BF16 producers with symmetric per-token INT8
quantization and passes the explicit `(int8_activation, fp32_scale)` pair to the
existing INT8 linear implementation. Model weights and communication scheduling
are unchanged. Metadata/BoltOPs defaults are described separately in
`kimi_k31_decode_metadata_boltops.md`.

Set these before starting workers:

```sh
export VLLM_HCU_USE_CUSTOM_OPS=1
export VLLM_HCU_USE_FUSED_RMS_QUANT=1
export VLLM_HCU_K3_FUSED_ACT_QUANT=1
```

`VLLM_HCU_K3_FUSED_ACT_QUANT` defaults to `1`; set it to `0` to restore the
original producers and quantization. The custom-op master switch, fused-input
gate and unsupported-input fallback remain effective. Source-pair borrowing is
disabled during `torch.compile`.

## Producer and consumer behavior

- RMSNorm uses one fused launch, preserving the supported native reduction
  order, epsilon conversion and BF16 rounding boundary before quantization.
- The optimized SiTU path retains two launches: activation with partial absmax,
  followed by final reduction and tiled INT8 quantization. It does not claim a
  single-launch SiTU implementation.
- KDA's mixed projection and MLA/latent linears consume prepared INT8 pairs
  through their explicit interfaces. The BF16 activation is retained where
  gate/indexer consumers still need it.
- Routed and shared MoE branches may borrow one source pair within the same
  call. Strong references, exact Tensor identity and available version counters
  guard the scope, which resets on normal return and exceptions. Results are
  never cached by data pointer or reused for a later step.
- The existing SP layer forward also passes prepared KDA and post-attention
  pairs to consumers. Its collective implementations, padding arithmetic and
  replicated/sharded shared-expert policy retain the branch's existing behavior.

Native RMS admission and the optimized vector/tiled kernels retain the exact
LightOp/Triton/BoltOPs build and gfx938 checks from the validated implementation.
Unsupported native RMS layouts/providers keep the existing producer. Generic
fallbacks retain their original admission rules; changing a dependency or
deployment geometry requires renewed numerical and serving validation.

## Validation

CPU producer/rounding, routing, call-lifetime and compiler-gate tests can run
without an accelerator:

```sh
HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
  VLLM_PLUGINS=__disabled__ TRITON_INTERPRET=1 OMP_NUM_THREADS=4 \
  python -m pytest -q \
  tests/kernels/test_kimi_k31_activation_quant.py \
  tests/kernels/test_kimi_k31_activation_quant_optimized.py \
  tests/runtime_patch/test_kimi_k31_activation_quant_route.py -m 'not hcu'
```

Run the `hcu` cases only when GPU use is authorized. They check native BF16 and
INT8 parity, FP32 scales at the original `rtol=1e-6, atol=0`, and graph replay
after input/weight changes. Remove `TRITON_INTERPRET` for hardware execution.
The migration itself runs CPU checks only.

Migration validation: 324 CPU cases passed across the fusion tests, existing
producer/linear/SP consumers, metadata sharing and BoltOPs routing. Accelerator
initialization was prohibited and CUDA remained uninitialized; 143 hardware
cases were not run. Six existing failures were reproduced at unchanged parent
`087f71c` and excluded from that regression count: two mixed-precision config
selection expectations and four batched-expert AST fixtures missing the
`tighten_expected_m` helper. Their production/test files are not changed here.

The unchanged producer implementation previously passed 115 GPU numerical/graph
checks in the isolated experiment. Its 12-target-layer service test reduced
independent quantization launches from 56 to 0 and observed a forward median of
27.115 to 27.021 ms. These are historical measurements under DP2/TP4, spec4,
synthetic acceptance5 and DecodeBench dummy KV; they do not establish a new
measurement on this branch, full-model accuracy or improved tail latency.

Shared-expert dispatch/split/auxiliary-stream changes, expert SiTU worklists,
small-matrix INT8 ASM and W4A8 mode changes are separate optimizations and are
not included in this migration.
