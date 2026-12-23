# Qwen3-VL-8B-Instruct on gfx946

For the DTK 1222 build, see [phase GEMM with native small-M text projections](qwen3_vl_phase_gemm.md).

## NN launcher

Use this optional rocBLAS profile for single-card BF16 inference with DTK 27.04 and
vLLM 0.28.1. Reinstall the plugin to register the launcher. Keep the rest
of your usual serve arguments.

```bash
export HIP_VISIBLE_DEVICES=0 VLLM_USE_NN=1
export TORCH_BLAS_PREFER_HIPBLASLT=0 DISABLE_ADDMM_CUDA_LT=1
vllm-hcu-qwen3-vl serve /data1/models/Qwen3-VL-8B-Instruct \
    --dtype bfloat16 --tensor-parallel-size 1
```

Both `vllm serve` and the launcher enable packed vision RoPE, vision projection
bias and TP1 BoltOps MLP dispatch by default for Qwen3-VL. Only supported
gfx946 BF16 inputs use the optimized kernels. The two linear optimizations
require the existing NN layout (enabled by default).

To disable individual optimizations, pass only the relevant fields, for example
`--additional-config '{"hcu":{"vision_bias":false}}'`. To disable all three
without affecting other custom ops, pass
`--additional-config '{"hcu":{"vision_rope":false,"vision_bias":false,"qwen3_vl_mlp":false}}'`.

The fused RoPE takes
priority for supported inputs on HIP, including when FlashAttention rotary
is installed. An explicit `-apply_rotary_emb` in `custom_ops` disables this
fusion even when the vision tower forces upstream device dispatch. The default
native path remains eligible for fusion.

The MLP uses the public BoltOps configuration argument when
available and the configurable Triton backend on the 20261217-1011 build.
If neither interface is available, the MLP uses
`torch.matmul` and logs one warning per process.

Set `VLLM_HCU_USE_CUSTOM_OPS=0` in the engine environment to disable all three
operators. The engine resolves these switches before computing the compilation
cache key. Each launch applies the master switch to explicit requests in
`additional_config.hcu`, including when reusing the same engine arguments.
Workers receiving the validated `VllmConfig` keep its effective values even
if their environment differs. Passing only its public `additional_config`
to a new engine starts a new request. Each new layer picks up its engine's
policy. Changing the environment leaves existing instances unchanged.

The private rocBLAS profile is independent. Use ordinary `vllm serve` to skip it.

The launcher prepares a private rocBLAS directory before importing vLLM.
It verifies SHA-256 digests of the gfx946 HSACO and both stock tables in
`/opt/dtk/lib/rocblas/library_gpu8`. Missing or unknown profiles use system
defaults. An existing `ROCBLAS_TENSILE_LIBPATH` takes precedence. A generated
table that fails verification aborts startup.

The 20261214-0613 and 20261217-1011 images have separate input and output
table hashes for the same gfx946 kernel. Each profile is generated from
its own installed tables.

The 34 BF16 NN mappings are pinned to the measured `safe8` profile, including
the gate/up projection at (M, N, K) = (24576, 256, 4096). They affect matching
GEMMs throughout the server and its workers. The launcher does not
detect the model or the active GPU. Use it only for this configuration.
The launcher leaves installed files untouched and removes its temporary
directory on normal exit.

## Check AOT isolation

Set `VLLM_USE_AOT_COMPILE=1`, `VLLM_HCU_USE_CUSTOM_OPS=1` and a fresh
`VLLM_CACHE_ROOT`. Keep this directory for three successive launches with
the same model and launcher. Disable all three operators using the JSON above,
omit that option on the second launch and restore it on the third.
Send an image request and stop the server between
launches. Check `$VLLM_CACHE_ROOT/torch_compile_cache/torch_aot_compile` for
two distinct graph keys. The last launch should log a direct AOT load from
the first key. The per-switch tests also exercise the master-off cases.

```bash
python3 -m pytest -q tests/runtime_patch/test_platform_hcu_config.py -k qwen3_vl_switch
```
