# Pure-HIP 2-GPU HSW IPC AllGather & ReduceScatter (`ipc_agrs`)

Graph-capturable pure-HIP 128-bit (`uint4`) P2P IPC AllGather and BF16 ReduceScatter
for Hygon BW (`gfx936`) 1-hop HSW intra-node DP/EP MoE communication (`AgRsAll2AllManager`).

- `ipc_agrs.hip`: Uncached IPC memory allocator/mapper (`hipDeviceMallocUncached`),
  single-handshake double-buffered 2-GPU IPC AllGather (1..4 tensors along dim 0),
  and fused 2-GPU IPC BF16 ReduceScatter.
- `build.sh`: Compiles `libipc_agrs_v1.so` via `/opt/dtk/bin/hipcc --offload-arch=gfx936`.
