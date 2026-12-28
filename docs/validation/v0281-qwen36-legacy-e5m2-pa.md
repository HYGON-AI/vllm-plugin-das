# Qwen3.6 legacy E5M2 paged-attention compatibility

Set `VLLM_HCU_QWEN_LEGACY_E5M2_PA=1` before worker startup to opt in on
BW100/gfx936 with FlashAttention `2.8.4+dtk2610.torch2110.2611140208.g38948d`.
The default keeps Core's stride-aware path for large interleaved caches.
Different kernel rounding can change greedy decoding. Validate model outputs
on the intended workload before enabling the legacy path.

## Problem and resulting behavior

The contiguous-PA adaptation in PR 553 remaps interleaved K/V pages into a
contiguous virtual view. When that view exceeds `INT32_MAX` bytes, ordinary
decode uses Core's output-only Triton path. Without split-KV buffers that
path executes 2D attention, substantially reducing long-context throughput.

The older `g38948d` native build already accepts real strided E5M2 pages on
gfx936. High physical page IDs beyond 2 GiB and changed-input Graph replay
were qualified against an independent FP32 reference. For this build and
the qualified Qwen geometry, the adapter now keeps the real cache views
and block IDs instead of applying the later contiguous-PA address contract.
The existing small-tensor scalar-descale and output-alias adaptation stays
in place. Model configuration and KV allocation policy are unchanged; no
explicit reduction of the KV-memory budget is used.

## Admission and address bounds

The exception requires all of the following:

- The exact FlashAttention distribution build above and `gfx936`.
- The original `flash_attn_varlen_func` entry point, not HG/unified entry points.
- E5M2 K/V, page size 64, head size 256, 16 Q heads and two KV heads.
- Interleaved dense pages with exactly twice the single-page stride.
- One query per sequence, ordinary causal global attention, local inference.
- No LSE/probability output, dropout, softcap, ALiBi, sinks or `q_v`.
- Logical cache extent no greater than `INT32_MAX` FP8 elements. Interleaved
  physical pages can consequently span almost 4 GiB, but arbitrary larger
  allocations are not admitted.

Unknown/newer builds, other architectures, nonqualified geometries and larger
logical extents retain their existing protected paths. Oversized LSE calls
still use the bounded gathered-KV composition. No native extension or Core
vLLM source changes are required.

## Empty contexts and Graph replay

The legacy combine kernel can leave an empty-context row undefined. The
adapter normalizes those output rows to zero with a device-side mask, after
scalar adaptation and before copying back a noncontiguous output. This
does not read lengths on the host. Replaying a captured graph with changed
lengths updates the mask normally.

The admission requires equal query-token and sequence counts; nonuniform
zero-query padding retains the existing fallback. This avoids assuming a
row-to-sequence mapping that is only true for single-token uniform decode.

## Scalar and master qualification

The large-cache legacy path now also requires the optional custom-op master and
unit K scale proven by the attention layer's host `_k_scale_float` (or an absent
K descale). Unknown/non-unit K scales retain Core's original stride-aware K
conversion, avoiding BF16 query pre-rounding. No device scalar is read on CPU.
Host scale metadata must continue to match the layer; changing that static
qualification requires a new capture. The fallback can replay changed device
scales without recasting Q under the legacy rule.

Q and K descales use scalar views so higher-rank inputs preserve the query
shape. Native PA scales its BF16 or FP16 output with a one-element view of
the device V descale to preserve FP32 multiplication. A CPU descale paired
with a device output stays scalar. Gathered LSE and stride-aware attention
continue to use scalar views for all three descales.
The CPU cancellation regression uses K scale 0.75 and the original 0.003 bound.
The device regression adds rank-four descales, master-off, empty rows and
changed-scale/table/length Graph replay. Native kernels and their existing
probability precision are unchanged.
