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
`VLLM_HCU_IPC_AGRS=0` to disable IPC. Use the same plugin and enablement
settings on every rank. Restart workers after changing these settings.

Pre-quantized dispatch requires Qwen4 expert parallelism with the AITER
backend and symmetric, dynamic per-token INT8 W8A8. At manager construction,
the CPU group checks IPC availability. A preinstalled dispatch or combine
wrapper, or an unavailable library on any rank, keeps the group on Core.
Before exchanging handles, both ranks vote on local communicator setup
and the resolved methods and kernels of all registered MoE layers. If either
communicator cannot be prepared, both ranks use Core. An ignored expert, a
different quantization scheme or an unverifiable layer on either rank keeps
the entire group on BF16 IPC. Unrelated exclusions such as attention layers
do not affect this check. Set `VLLM_HCU_IPC_INT8_DISPATCH=0` before
initialization to keep BF16 IPC unconditionally.

INT8 dispatch restores BF16 values locally so a wrapper can read or copy the
tensor. The optional `ipc_quant_ag_bf16_2gpu_launch` entry writes these values
while gathering both local and remote rows. It multiplies the transmitted
signed bytes by the FP32 row scale before rounding to BF16. IPC records and
handshakes are unchanged. Older v1 libraries and wrapped quantized gathers
use the original four outputs followed by a local `torch.mul`.

ASM reuses the gathered INT8 rows and FP32 scales only on the original
tensor with an unchanged version. Triton uses the BF16 values.
The local expert sum finishes before returning to the caller. This keeps
wrapper postprocessing visible and gives ASM and Triton the same BF16
ReduceScatter protocol even if only one rank falls back. The former
`VLLM_HCU_FUSED_MOE_SUM_RS` switch no longer defers this public result.
