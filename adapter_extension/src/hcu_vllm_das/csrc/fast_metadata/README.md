# Pure-HIP Pre-Graph Metadata Kernels (`fast_metadata`)

Replaces three eager CPU/Triton metadata hotspots observed before CUDA Graph launch
in Qwen4-35B-A3B decode (`4.56 ms/step` total on `250k c=4`):

1. `prepare_ngram_context_launch`: Fuses 12 eager PyTorch ops in
   `Qwen4ExpModelState.{prepare_inputs, _prepare_ngram_context}` into 1 HIP launch.
2. `build_qsa_metadata_hip_launch`: Pure-HIP replacement for Triton
   `_build_qsa_metadata_kernel` (called twice per step in `QSAForwardMetadataBuilder.build`).
3. `fill_short_conv_spec_metadata_launch`: Single-launch HIP fast path for
   `PleShortConvAttentionMetadataBuilder.build` on pure spec-decode CUDA-Graph steps,
   eliminating Triton `mamba_get_block_table_tensor`, H2D mask copy, and GPU-scalar
   `.fill_(spec_query_start_loc[-1])` D2H sync.
