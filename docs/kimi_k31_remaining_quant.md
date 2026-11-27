# Kimi K3.1: remaining activation quantization consumers

This extends the default-on activation fusion path at `95e1cf2` to the two
remaining deployed consumers in TP4 SP serving: shared gate/up projections and
the K3.1 DSA query expansion. It retains the existing custom-op, fused-input,
provider/layout and compiler gates. Unsupported consumers keep their old path.

## Shared experts with TP-sharded weights

The existing SP shared forward performs one BF16 all-gather, a TP-partial MLP,
and one reduce-scatter. Its gathered tensor cannot borrow the source pair for
the rank-local tensor: both the Tensor identity and the token domain differ.

Eligible fused RMS producers now allocate the contiguous INT8 matrix and the
contiguous FP32 scales as disjoint views of one byte buffer. The local routed
linear consumes these same contiguous views. The shared path can send this
buffer directly, with no packing launch. Each rank's wire block is:

```
[rows * hidden INT8 bytes][rows * 4 FP32 scale bytes]
```

One INT8 all-gather concatenates rank blocks in token order. One Triton unpack
launch writes a contiguous full-token INT8 matrix and FP32 scale array for the
existing shared gate/up GEMM. No BF16 dequantization is performed. The explicit
prequantized GEMM uses a BF16 view only for shape/dtype metadata; its activation
values are never read. The SiTU/down fusion and original reduce-scatter remain.
There is no additional collective, nor a change to shared weights, expert
routing, communication roles or stream scheduling.

For 32 local rows and hidden size 7168, each rank sends 229504 bytes instead of
458752 BF16 bytes. Scales travel as raw bytes, preserving all FP32 bits. The
unpack kernel does not specialize on the local row count. Per-step pair scopes
retain strong references and reset on normal return and exceptions.

Set `VLLM_HCU_K3_SP_SHARED_QUANT_GATHER=0` to retain the original BF16 shared
all-gather. It defaults to `1` and only applies when the existing activation fusion
is admitted. With it disabled, RMS pairs retain their separate allocations.

## K3.1 DSA q_b_proj

`KimiK31FusedQuantMLAWrapper` now uses the existing `try_rms` admission for
`q_a_layernorm`, retains its native BF16 result for the DSA indexer, and passes
the explicit INT8/scale pair into `q_b_proj`. The outer wrapper's CP, q-LoRA and
fused-QKV fallback conditions are unchanged. The actual strided 1536-wide input
is covered by native numerical and changed-input Graph checks.

Set `VLLM_HCU_K3_DSA_QB_FUSED_QUANT=0` to retain this wrapper's original q-norm
and plain q_b projection. It defaults to `1`. Disabling
`VLLM_HCU_K3_FUSED_ACT_QUANT` disables both extensions.

## Validation

CPU transport/routing regressions are in
`tests/runtime_patch/test_kimi_k31_remaining_quant.py`; native producer/GEMM
and changed-input Graph checks are in
`tests/kernels/test_kimi_k31_remaining_quant.py`.

207 CPU regressions and 159 GPU numerical/Graph cases passed. The GPU suite
includes the existing independent KDA FP64 oracle checks, plus four 256-step
native/BoltOPs state comparisons and 128 changing-batch metadata refreshes.
KDA maximum observed output/state errors were 6.10e-5 / 1.34e-7, within the
unchanged output rtol=1e-2, atol=2e-4 and state rtol=2e-4, atol=2e-6 gates.
NULL and untouched state slots remained exact. Metadata fields and persistent
scratch contents matched the native builder bit for bit.

`tests/distributed/single_node/tp_ep/check_kimi_k31_sp_quant_transport.py`
checks raw INT8/FP32 bits and changed-input Graph replay at 1, 5 and 32 local
rows. Run it with `torchrun --standalone --nproc-per-node=4`.

`tests/distributed/single_node/tp_ep/check_kimi_k31_real_weight_equivalence.py`
loads selected real checkpoint weights with `--model` and records results with
`--output`. Shared MLP layers 1/47/92 and DSA layers 3/47/92 (zero-based), three
input shapes each and all four TP ranks produced 72 cases. Eager and changed-input
Graph results were bit exact, including the BF16 input retained for the indexer.
The shared tests use real NCCL all-gather and reduce-scatter and the deployed
1536-wide per-rank shared intermediate. The DSA tests retain the 2112 row stride.
These are operator/subgraph checks, rather than full-model quality evaluations.

Serving verification used DP2×TP4, 12 target layers, spec7, synthetic acceptance5
and DecodeBench dummy KV. Both groups used the same configuration and profiler
settings, toggling only the two new extensions. All 348 complete target-Graph
samples per group had 14 standalone quantizations before and 0 after. Kernel
counts fell from 567 to 561; NCCL kernel counts stayed at 44. The median of the
eight per-rank Graph GPU-span medians changed from 31.5807 to 31.3556 ms.

Two warm unprofiled controls averaged 3137.02 versus 3118.40 output tokens/s
(-0.59%). This short workload did not demonstrate a stable end-to-end throughput
gain. Wire unpack still performs a data copy, and kernel removal alone does not
establish an end-to-end speedup. The cropped model, dummy KV and synthetic
acceptance are performance fixtures, not end-to-end accuracy evidence.
