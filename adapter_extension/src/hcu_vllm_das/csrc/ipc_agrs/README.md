# Pure-HIP 2-GPU HSW IPC AllGather & ReduceScatter (`ipc_agrs`)

Graph-capturable pure-HIP 128-bit (`uint4`) P2P IPC AllGather and BF16 ReduceScatter
for Hygon BW (`gfx936`) 1-hop HSW intra-node DP/EP MoE communication (`AgRsAll2AllManager`).

- `ipc_agrs.hip`: Uncached IPC memory allocator/mapper (`hipDeviceMallocUncached`),
  single-handshake double-buffered 2-GPU IPC AllGather (1..4 tensors along dim 0),
  and fused 2-GPU IPC BF16 ReduceScatter.
- `build.sh` compiles `libipc_agrs_v1.so` for gfx936 with `HIPCC` (default
  `/opt/dtk/bin/hipcc`). Concurrent workers use separate staging directories.

Set `HCU_BUILD_QWEN4_GFX936=1` to build the library with the other gfx936
wheel kernels. On gfx936, `VLLM_HCU_IPC_AGRS_LIB` takes precedence over the
packaged library, followed by `~/.local/lib/vllm-hcu/libipc_agrs_v1.so`.
Workers build a missing library at the selected path. Set
`VLLM_HCU_IPC_AGRS=0` to disable IPC.

Pre-quantized dispatch requires Qwen4 expert parallelism with the AITER
backend and symmetric, dynamic per-token INT8 W8A8. Other backends receive
the original activations. If AITER cannot use an ASM configuration, the
Triton fallback reconstructs BF16 from the gathered INT8 rows and FP32
scales locally. It performs no additional collective. Set
`VLLM_HCU_IPC_INT8_DISPATCH=0` on all ranks to use BF16 transport while
keeping IPC enabled.
