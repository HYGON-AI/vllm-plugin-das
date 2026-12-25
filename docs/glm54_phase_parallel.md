# GLM-5.4 channel W4A8 phase parallelism

The opt-in GLM Loop adapter imports `hcu_vllm_das.parallel.glm54_parallel`
on vLLM 0.33 with gfx938, DTK 26.10 and a matched LightOp 0.6.0 installation.
Use the paired adapter-das example `examples/glm5.4-w4a8/serve_phase.sh`
after preload. The original TP8 consumer does not import the phase modules.

## Execution

The eight IPC workers form two additional groups with identical rank order.
One scheduler owns the block tables. Each multi-token request uses a CP
group to split contiguous query intervals across eight ranks. Each rank
runs all heads and stores the gathered compressed KV and index keys.
Single-token rows use a DP group, with at most one request per rank.
Ranks with padding participate in collectives. Only valid rows are dispatched
to experts and inserted into the shared logical history. Output hidden states
are gathered in scheduler order before the original vocabulary projection.

Dense projections are assembled once per consumer. The #760 hipBLASLt
plan selector handles N=6144 with GLM-specific K. Other shapes use INT8
matrix multiplication. Both paths expect contiguous INT8 NK weights
and one FP32 scale per output channel. SwiGLU quantization distinguishes
the W8 activation scale from the CT expert scale and rounding boundaries.

EP8 owns disjoint intervals of 32 experts. The plugin gathers activations,
packs route hits into expert-major buffers, then reduces and scatters the
weighted outputs while the shared branch runs. The INT4 kernel assumes
unsigned bytes in NK layout with even K in the low nibble and zero point 8.
Only active rows may be read. Unique top-8 ids bound the number of rows
per expert by the unpadded global token count. A strided tile loop handles
skew without a CPU count read. These operators target the channel format,
including K=6144 for gate/up and K=2048 for down.

## Reproduction

Run the plugin tests from the checkout with the editable package installed.

```bash
python -m pytest -q tests/vllm033/test_glm54_parallel_cpu.py tests/vllm033/test_minimax31_blas_cpu.py
```

In the paired adapter example, use `check_phase.py --gpu` and
`bench_expert.py` on one available HCU. The latter compares valid BF16
rows exactly against the original kernel and reports median device-event
time for seven repetitions. Use `bench_phase.py` for streaming timings.
To return to TP8, restart just the consumer without
`HCU_ADAPTER_GLM54_PHASE_PARALLEL`.
