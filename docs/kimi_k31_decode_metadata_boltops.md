# Kimi K3.1 decode metadata and KDA recurrence

Both optimizations are enabled by default and honor `VLLM_HCU_USE_CUSTOM_OPS`.
These explicit settings reproduce the defaults before starting workers:

```sh
export VLLM_HCU_USE_CUSTOM_OPS=1
export VLLM_HCU_K3_FUSED_DECODE_METADATA=1
```

The fused path applies to supported all-speculative decode
batches with FULL graphs and Mamba `align` state tables. Mixed prefill/decode,
capture-time calls, nonzero common prefixes and unsupported metadata use the
existing builder.

Set `VLLM_HCU_K3_FUSED_DECODE_METADATA=0` to disable the fused metadata path.

One Triton launch writes the builder's existing state indices, sequence masks,
query offsets, accepted-token counts and token indices. The buffers keep the
addresses used by captured model graphs. Padding values and untouched buffer
tails retain the upstream semantics; no previous step's metadata is cached.

`ROWS`, `ACTIVE` and `TOKENS` are runtime arguments with `do_not_specialize`.
The launch capacity is fixed by the builder's maximum scratch capacity. Tail
batch changes therefore reuse the same compiled kernel; different model/static
layout configurations can still require their own specialization.

CPU validation, with accelerators hidden:

```sh
HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
  VLLM_PLUGINS=__disabled__ OMP_NUM_THREADS=4 python -m pytest -q \
  tests/kernels/test_kimi_k31_decode_metadata.py \
  tests/runtime_patch/test_kimi_k31_decode_metadata_route.py -m 'not hcu'
```

When an HCU is authorized and available, the `hcu` cases compare every field
and persistent scratch buffer with upstream, refresh inputs at reused addresses,
and check the actual Triton compiled-cache count for batches 16 down to 1:

```sh
VLLM_PLUGINS=__disabled__ OMP_NUM_THREADS=4 python -m pytest -q \
  tests/kernels/test_kimi_k31_decode_metadata.py -m hcu
```

Historical isolated measurements on the tested gfx938 environment gave
699.71 to 131.78 microseconds for a 16-request, 8-token metadata build. This is
a local construction benchmark, not an end-to-end step reduction or a new
measurement on the current branch. Keep the original workload and all slow
samples when measuring serving behavior.

## BoltOPs KDA recurrence

The separately gated provider defaults to BoltOPs:

```sh
export VLLM_HCU_USE_CUSTOM_OPS=1
export VLLM_HCU_K3_KDA_RECURRENT_BACKEND=boltops
```

Set `VLLM_HCU_K3_KDA_RECURRENT_BACKEND=native` to restore the original backend.
BoltOPs is imported when selected (including by default) with custom ops
enabled. Its `fused_recurrent_kda` signature is checked
before the target is replaced; a missing/incompatible provider fails explicitly.
This change does not vendor or modify BoltOPs.

The adapter selects the tested BF16, 24-head, 128-dimension decode contract,
with FP32 states, two-dimensional speculative state indices, accepted-token
counts, an existing output buffer, a gate bias, fused gates, and 1 to 16 requests.
Other inputs use the original recurrent function. The custom-op master switch
is also checked on each call. The adapter passes `null_state_index=0` explicitly,
matching vLLM's invalid state slot; output and state storage are passed through.
Existing convolution, prefill and speculative-index normalization are preserved.

Run CPU routing and integration regressions with accelerators hidden:

```sh
HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
  VLLM_PLUGINS=__disabled__ OMP_NUM_THREADS=4 python -m pytest -q \
  tests/runtime_patch/test_kimi_k31_recurrent_route.py \
  tests/runtime_patch/test_kimi_k3_reference_adapters.py
```

Hardware cases are opt-in via pytest's existing `hcu` marker:

```sh
VLLM_PLUGINS=__disabled__ OMP_NUM_THREADS=4 python -m pytest -q \
  tests/kernels/test_kimi_k31_recurrent_candidate.py -m hcu
```

They compare output and full state pools against native and an independent
CPU FP64 recurrence, including ragged/empty sequences, null slots, speculative
acceptance, row-strided inputs and repeated updates. The existing tolerances
remain: output `rtol=1e-2, atol=2e-4`; state `rtol=2e-4, atol=2e-6`.

Historical isolated 16-request, 8-token measurements gave 337.81 to 194.64
microseconds per recurrent invocation. Both native and BoltOPs already fuse
gate computation; this is a provider/tile implementation comparison, not a new
gate-fusion claim. It does not establish end-to-end speedup, bitwise equality,
or a new hardware result on this branch. The migration itself runs CPU checks
only; rerun authorized hardware validation when changing the backend versions
or deployment geometry.
