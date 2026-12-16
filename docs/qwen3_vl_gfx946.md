# Qwen3-VL-8B-Instruct on gfx946

Use this opt-in profile for single-card BF16 inference with DTK 27.04 and
vLLM 0.28.1. Reinstall the plugin to register the launcher. Keep the rest
of your usual serve arguments.

```bash
export HIP_VISIBLE_DEVICES=0 VLLM_USE_NN=1
export TORCH_BLAS_PREFER_HIPBLASLT=0 DISABLE_ADDMM_CUDA_LT=1
export VLLM_HCU_VISION_ROPE=1 VLLM_HCU_VISION_BIAS=1 VLLM_HCU_QWEN3_VL_MLP=1
vllm-hcu-qwen3-vl serve /data1/models/Qwen3-VL-8B-Instruct \
    --dtype bfloat16 --tensor-parallel-size 1
```

The three optional switches enable packed vision RoPE, vision projection bias
and shape-specific BoltOps MLP dispatch independently. Omit them for table-only
testing. Use ordinary `vllm serve` to skip the launcher.

The launcher prepares a private rocBLAS directory before importing vLLM.
It checks the gfx946 kernel file and both stock table hashes in
`/opt/dtk/lib/rocblas/library_gpu8`. Missing or unknown profiles use system
defaults. An existing `ROCBLAS_TENSILE_LIBPATH` takes precedence. A generated
table that fails verification aborts startup.

The 34 BF16 NN mappings affect matching GEMMs throughout the server and its
workers. The launcher does not detect the model or the active GPU. Use it
only for the configuration above. It leaves the installed files untouched
and removes the temporary directory on normal exit.
