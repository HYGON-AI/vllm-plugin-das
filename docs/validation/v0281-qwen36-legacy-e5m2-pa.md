# Qwen3.6 legacy E5M2 paged-attention compatibility

Validation date: 2026-12-10. Runtime: vLLM 0.28.1 `29071fe`, DAS base
`f779883b48cf`, BW100/gfx936, FlashAttention
`2.8.4+dtk2610.torch2110.2611140208.g38948d`.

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

## Validation

- CPU contracts cover exact-build/architecture admission, cache/block-ID
  preservation, unknown-build fallback, LSE routing and the logical extent
  boundary, alongside the existing runtime-patch suite.
- HCU numerical tests cover both HND/NHD, BF16/FP8 queries, scalar K/V/Q
  descales, noncontiguous/no output, zero contexts, high physical IDs,
  changed-input Graph replay, 4K/24K contexts, noncontiguous query/metadata
  and a zero softmax scale. Oracle tolerance is `atol=0.003, rtol=0.04`.
- The independent direct-native qualification also checks high pages around
  ID 40000 with nonunit K/V scales in both layouts.

Commands in the installed HCU test environment:

```bash
VLLM_PLUGINS=__disabled__ /opt/source-rebuild/.venv/bin/python -m pytest \
  tests/runtime_patch/test_flash_attention_and_pp.py -q

HIP_VISIBLE_DEVICES=3 /opt/source-rebuild/.venv/bin/python -m pytest \
  tests/kernels/test_fp8_large_cache_decode.py -q
```

The existing `test_flash_pa_contiguous.py` suite has 56 passing and ten failing
cases in this older native environment. The unchanged `f779883b48cf` plugin
reproduces the same ten failures: two E4M3 MTP/BHSD native cases and eight
E4M3 metadata cases rejected on gfx936. They are outside this E5M2 fix; no
new failures were introduced in that comparison.

The paired attention microbenchmark on physical DCU3 measured 24K, batch32
at approximately 1.86 ms after the fix versus 1.81 ms through the original
native adapter. The previous guarded 2D implementation measured about
5.96 ms on the same model geometry. These are attention-only timings;
full-model and 550-row replay results are recorded separately in the task
workspace, together with source hashes, GPU traces and request/token audits.

### Review fixes: scalar and master qualification

The large-cache legacy path now also requires the optional custom-op master and
unit K scale proven by the attention layer's host `_k_scale_float` (or an absent
K descale). Unknown/non-unit K scales retain Core's original stride-aware K
conversion, avoiding BF16 query pre-rounding. No device scalar is read on CPU.
Host scale metadata must continue to match the layer; changing that static
qualification requires a new capture. The fallback can replay changed device
scales without recasting Q under the legacy rule.

Single-element Q/K/V descales are reshaped to zero dimensions before Python
broadcast arithmetic, including gathered LSE and stride-aware query conversion.
The CPU cancellation regression uses K scale 0.75 and the original 0.003 bound.
The device regression adds rank-four descales, master-off, empty rows and
changed-scale/table/length Graph replay. Native kernels and their existing
probability precision are unchanged.
