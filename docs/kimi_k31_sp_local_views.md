# Kimi K3.1 SP local views

SP local views are enabled by default within the existing Kimi SP-MoE path.
Set `VLLM_HCU_K3_SP_LOCAL_VIEWS=0` before starting workers to disable them.
`VLLM_HCU_USE_CUSTOM_OPS=0` also disables the optimization. This does not enable
SP-MoE itself or change its collective providers, padding arithmetic,
replicated/sharded shared-expert policy, model weights or numerical formulas.

For `N` token rows and TP size `P`, each rank owns `ceil(N/P)` rows starting at
`rank * ceil(N/P)`. When the entire window contains real rows, `narrow` views
replace index generation, prefix/block `index_select` copies and padding-mask
multiplications. Ranks whose windows include padding retain the original path.

The prefix and block views share the original storage and preserve independent
outer strides. They observe block writes performed after their creation, just
as the previous gather at consumption time did. Attention-res reads the views;
prefix addition writes a new result. Supported layouts have BF16/FP32 data,
matching devices and row/hidden dimensions, and contiguous innermost dimensions.

The view gate returns the original path under `torch.compile`, preserving the
existing dynamic shape-guard policy. Fixed-shape CUDA Graph capture can use the
views. Existing RMSNorm/SiTU INT8 producer-fusion input/consumer hooks remain
in place; no Aiter collective, shared overlap/split or auxiliary stream is
introduced by this change.

CPU validation:

```sh
HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
  VLLM_PLUGINS=__disabled__ TRITON_INTERPRET=1 OMP_NUM_THREADS=4 \
  python -m pytest -q \
  tests/runtime_patch/test_kimi_k31_sp_local_views_route.py \
  tests/runtime_patch/test_kimi_k3_sp_moe.py \
  tests/runtime_patch/test_kimi_k31_activation_quant_route.py \
  tests/kernels/test_kimi_k31_sp_local_views.py -m 'not hcu'
```

The tests check exact row/block-write semantics against the old path and an
independent full-domain reference, TP1/2/4/8, partial/empty rank windows,
strided storage, operation removal and dynamic-compile fallback. Actual
attention-res view/copy comparisons run through the CPU Triton interpreter.
The `hcu` cases are reserved for authorized hardware runs and check native
BF16/FP32 parity and graph replay with changed inputs/block contents.

Historical isolated 12-layer service traces observed 707 to 619 kernels per
full-batch target window. The later quantization-enabled comparison observed
27.021 to 26.379 ms median forward time. These are previous measurements,
not a new hardware result on this branch or evidence of improved tail latency.
The migration itself uses CPU checks only.

Migration validation: 414 CPU cases passed with local views and activation
fusion enabled by default, including explicit view on/off checks through the
prepared-input SP path and existing decode/BoltOPs regressions. CUDA remained
uninitialized. The 147 hardware cases were not run. The same six pre-existing
parent failures recorded in `kimi_k31_activation_quant.md` were excluded;
their production and test files are unchanged here.
