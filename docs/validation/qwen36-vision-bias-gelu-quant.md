# Vision BF16 bias + GELU + INT8 candidate

Base: the fully accepted GELU+INT8 implementation at `aad6f9d1` (functional code `76c121b2`). The previous full550 throughput was 0.5421687 requests/s. This candidate leaves vLLM, the native GEMM, hcu_ops and all runtime dependencies unchanged.

The installed native GEMM bias argument was probed first. It did not preserve the existing `BF16_GEMM_output + BF16_bias` result bitwise, so it is not used. The candidate instead obtains the same TP1 SlimQuant projection without its explicit bias add, then performs FP32 addition and an explicit BF16 cast before the existing exact GELU lookup and INT8 quantization. It preserves both materialization rounding boundaries.

`VLLM_HCU_VISION_GELU_QUANT=1` retains the previous optimization; `VLLM_HCU_VISION_BIAS_GELU_QUANT=1` additionally enables this candidate. The bias switch defaults off. Eligibility requires the original ColumnParallelLinear, TP1, BF16 contiguous input/bias, the audited SlimQuant linear method, no skipped/returned bias and no module forward hooks. Unsupported output consumers restore the BF16 bias before the original activation path. Validation targets the existing custom-quantization-enabled runtime; other master-off combinations require further guard audit before general recommendation.

Completed evidence on physical DCU3, 2026-12-10:

- 58 functionality/numerical/Graph tests passed, including regression of the previous no-bias path and >2 GiB inputs. INT8 operands and FP32 scales match the original operations bitwise.
- Alternating-order bias+GELU+quant microbenchmark at 262144 rows: 15.1416 ms -> 9.9898 ms, 1.5157x.
- Two fixed-output real-image rounds per switch setting, with all three caches reset: approximately 81.32 s -> 79.49 s mean HTTP latency, -2.25%. Both had 774570 input and 4096 output tokens per round.
- Independent prefill traces have identical 72809280 cumulative vision rows. Explicit width4304 bias additions disappear, with no reintroduced GELU or INT8 quantization. Source and native hashes are identical between switch settings.
- Fresh-service paired full550 acceptance is running in `/workspace/work/results/perf_opt2_20261210/bias_r1_off550` and `bias_r1_on550`. The full550 result is pending; no full550 speedup is claimed yet.

The current source is frozen during acceptance. Follow-up work must add a fail-closed guard for master/custom-quantization-off combinations in a separate revision, with explicit tests, before a general rollout. Keep all initial probes and failed attempts.
