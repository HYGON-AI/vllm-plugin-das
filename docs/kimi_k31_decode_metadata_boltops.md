# Kimi K3.1 decode metadata optimization

The optimization is opt-in and honors `VLLM_HCU_USE_CUSTOM_OPS`. Set the
environment before starting workers:

```sh
export VLLM_HCU_USE_CUSTOM_OPS=1
export VLLM_HCU_K3_FUSED_DECODE_METADATA=1
```

The default is off. The fused path applies to supported all-speculative decode
batches with FULL graphs and Mamba `align` state tables. Mixed prefill/decode,
capture-time calls, nonzero common prefixes and unsupported metadata use the
existing builder.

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
