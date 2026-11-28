# Kimi MoE SiTU scale padding fill

The W4A8 low-latency SiTU path now supplies its FP32 scale buffer to LightOP.
This removes the wrapper's unconditional `torch.full(..., 1.0)` before each
activation-quantization call. LightOP still writes every valid token's scale.
The following masked down GEMM receives exactly the same per-expert counts;
the unused padding scale values have no consumer on this path.

The change is enabled by default. Set
`VLLM_HCU_K3_MOE_SKIP_SCALE_FILL=0` before worker startup to restore
LightOP's scale fill. The change also honors
`VLLM_HCU_USE_CUSTOM_OPS`.
Restart workers to recapture graphs when changing the switch. There is no
cross-call scratch cache; allocation and graph ownership remain with PyTorch.
Other activations, the upstream LightOP API, DecodeBench KV filling, and
DeepGEMM's internal synchronization workspace initialization are unchanged.

The November 28 trace places a float FillFunctor between the masked gate/up
GEMM and SiTU quantization. Its duration includes execution under profiling;
removing this node does not imply an equal end-to-end latency reduction.

Validation:

```sh
HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
VLLM_PLUGINS=__disabled__ OMP_NUM_THREADS=4 python3 -m pytest -q \
  tests/runtime_patch/test_deep_gemm_utils.py

VLLM_PLUGINS=__disabled__ OMP_NUM_THREADS=4 python3 -m pytest -q \
  tests/kernels/test_masked_situ_scale_fill.py -m hcu
```

The hardware cases compare real vendor quantization and masked GEMM outputs,
poison padding scales with NaNs, replay graphs after expert counts grow or
shrink (including empty experts), and verify that the scale fill is absent.
On November 28, all seven scale-fill hardware tests passed on the serving
container's HCU GPU. The default setting removes `aten::full`; valid quantized
values, scales, and masked GEMM outputs match the vendor baseline exactly.
The six numerical cases cover hidden widths 768/3072 and expected token
counts 16/32/64, with empty experts and changing live counts during replay.
Two additional real paged-MQA GPU tests passed with one/two query tokens:
decode cleanup is absent and valid logits/top-k match the cleaned baseline,
including graph replay. This does not establish full-service throughput.

CPU validation on November 28: `test_deep_gemm_utils.py` and
`test_lightop_indexer_clean_logits.py` passed all 26 tests
with HIP/CUDA/ROCR devices hidden and one CPU thread. The CPU test harness was
updated to provide the current apply function's host-policy dependencies and
metadata field, and to answer capture queries without initializing a device.

The latest rank-0 trace (`1795836478330158234`) contains 1,584 clamp kernels
(638.572 ms total) and 6,072 floating-point fill kernels (559.882 ms total).
The decode cleanup patch was present but missing from the platform adapter
registry; registration is restored and covered by a dispatcher regression test.
There are also integer fill kernels (409.321 ms total), which this scale-buffer
change does not remove. Profiler durations must not be summed into a promised
end-to-end speedup. Workers must restart and recapture graphs for both fixes.
