// SPDX-License-Identifier: Apache-2.0
// Pure-HIP Graph-capturable 128-bit HSW IPC AllGather & IPC ReduceScatter.
//
// Designed for intra-node 2..8 GPU DP/EP AllGatherv + ReduceScatterv in vLLM
// AgRsAll2AllManager over Hygon 1-hop HSW P2P interconnect.
//
// Key properties:
// - Self-contained uncached IPC memory allocation/mapping via hipExtMallocWithFlags
//   (..., hipDeviceMallocUncached) and hipIpcGetMemHandle / hipIpcOpenMemHandle.
// - Per-block monotonic call counter + double-buffered slots (slot = call & 1):
//   mathematically race-free with a SINGLE system-scope release/acquire signal
//   per call and 100% CUDA/HIP Graph capturable & replayable!
// - 128-bit (uint4) coalesced P2P push & local pull/reduce.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstring>

static constexpr int kMaxWorld = 8;
static constexpr int kMaxTensors = 4;

struct __align__(16) PtrArray {
    void* ptrs[kMaxWorld];
};

struct __align__(16) SizeArray {
    int32_t s[kMaxWorld];
};

struct __align__(16) TensorDesc {
    const void* in_ptrs[kMaxTensors];
    void* out_ptrs[kMaxTensors];
    int32_t row_bytes[kMaxTensors];  // bytes per row for each tensor (multiple of 4)
    int32_t num_tensors;
};

static __device__ __forceinline__ void sys_store_release_u64(uint64_t* addr, uint64_t val) {
    __hip_atomic_store(addr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

static __device__ __forceinline__ uint64_t sys_load_acquire_u64(const uint64_t* addr) {
    return __hip_atomic_load(addr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Copy `nbytes` (multiple of 4; fast path when 16-byte aligned) across grid blocks
static __device__ __forceinline__ void copy_chunk_dual(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst_local,
    uint8_t* __restrict__ dst_peer,
    int64_t nbytes,
    int tid,
    int nthreads
) {
    // Check 16-byte alignment of all three pointers and nbytes
    if ((((uintptr_t)src | (uintptr_t)dst_local | (uintptr_t)dst_peer | (uintptr_t)nbytes) & 15u) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* dl4 = reinterpret_cast<uint4*>(dst_local);
        uint4* dp4 = reinterpret_cast<uint4*>(dst_peer);
        int64_t n4 = nbytes >> 4;
        for (int64_t i = tid; i < n4; i += nthreads) {
            uint4 v = s4[i];
            dl4[i] = v;
            dp4[i] = v;
        }
    } else {
        const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* dl1 = reinterpret_cast<uint32_t*>(dst_local);
        uint32_t* dp1 = reinterpret_cast<uint32_t*>(dst_peer);
        int64_t n1 = nbytes >> 2;
        for (int64_t i = tid; i < n1; i += nthreads) {
            uint32_t v = s1[i];
            dl1[i] = v;
            dp1[i] = v;
        }
    }
}

static __device__ __forceinline__ void copy_chunk_single(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int64_t nbytes,
    int tid,
    int nthreads
) {
    if ((((uintptr_t)src | (uintptr_t)dst | (uintptr_t)nbytes) & 15u) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        int64_t n4 = nbytes >> 4;
        for (int64_t i = tid; i < n4; i += nthreads) {
            d4[i] = s4[i];
        }
    } else {
        const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* d1 = reinterpret_cast<uint32_t*>(dst);
        int64_t n1 = nbytes >> 2;
        for (int64_t i = tid; i < n1; i += nthreads) {
            d1[i] = s1[i];
        }
    }
}

// ============================================================================
// Fast 2-GPU Specialized IPC AllGather (1..4 tensors along dim=0)
// ============================================================================
__global__ __launch_bounds__(256)
void ipc_all_gather_2gpu_kernel(
    TensorDesc desc,
    PtrArray data_bufs,
    PtrArray flag_bufs,
    uint64_t* __restrict__ call_cnts,
    int32_t s0,
    int32_t s1,
    int64_t slot_bytes,
    int64_t region_bytes,
    int32_t rank
) {
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int peer = rank ^ 1;

    __shared__ uint64_t s_call;
    if (tid == 0) {
        uint64_t c = call_cnts[bid] + 1;
        call_cnts[bid] = c;
        s_call = c;
    }
    __syncthreads();
    const uint64_t call = s_call;
    const int64_t slot_off = static_cast<int64_t>(call & 1ULL) * slot_bytes;

    const int32_t my_rows = (rank == 0) ? s0 : s1;
    const int32_t peer_rows = (rank == 0) ? s1 : s0;
    const int32_t my_row_start = (rank == 0) ? 0 : s0;
    const int32_t peer_row_start = (rank == 0) ? s0 : 0;

    uint8_t* peer_dst_base =
        reinterpret_cast<uint8_t*>(data_bufs.ptrs[peer]) + slot_off + (int64_t)rank * region_bytes;
    const uint8_t* my_recv_base =
        reinterpret_cast<const uint8_t*>(data_bufs.ptrs[rank]) + slot_off + (int64_t)peer * region_bytes;

    // 1. Push local rows to BOTH local output and peer's IPC buffer
    int64_t t_off = 0;
    for (int t = 0; t < desc.num_tensors; ++t) {
        const int64_t rb = desc.row_bytes[t];
        const int64_t total_b = (int64_t)my_rows * rb;
        // Partition across blocks in 16-byte aligned chunks
        const int64_t chunk = (((total_b + nblocks - 1) / nblocks) + 15) & ~15LL;
        const int64_t lo = (int64_t)bid * chunk;
        const int64_t hi = (lo + chunk < total_b) ? (lo + chunk) : total_b;
        if (lo < hi) {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(desc.in_ptrs[t]) + lo;
            uint8_t* dst_loc = reinterpret_cast<uint8_t*>(desc.out_ptrs[t]) + (int64_t)my_row_start * rb + lo;
            uint8_t* dst_peer = peer_dst_base + t_off + lo;
            copy_chunk_dual(src, dst_loc, dst_peer, hi - lo, tid, nthreads);
        }
        // Keep each tensor's IPC offset 16-byte aligned!
        t_off += (total_b + 15) & ~15LL;
    }

    // 2. Signal peer (system-scope release) & wait for peer (system-scope acquire)
    __syncthreads();
    if (tid == 0) {
        uint64_t* peer_flag = reinterpret_cast<uint64_t*>(flag_bufs.ptrs[peer]) + (int64_t)rank * nblocks + bid;
        const uint64_t* my_flag = reinterpret_cast<const uint64_t*>(flag_bufs.ptrs[rank]) + (int64_t)peer * nblocks + bid;
        sys_store_release_u64(peer_flag, call);
        while (sys_load_acquire_u64(my_flag) < call) {
            // spin
        }
    }
    __syncthreads();

    // 3. Pull peer's rows from our uncached IPC buffer into local output
    t_off = 0;
    for (int t = 0; t < desc.num_tensors; ++t) {
        const int64_t rb = desc.row_bytes[t];
        const int64_t total_b = (int64_t)peer_rows * rb;
        const int64_t chunk = (((total_b + nblocks - 1) / nblocks) + 15) & ~15LL;
        const int64_t lo = (int64_t)bid * chunk;
        const int64_t hi = (lo + chunk < total_b) ? (lo + chunk) : total_b;
        if (lo < hi) {
            const uint8_t* src_ipc = my_recv_base + t_off + lo;
            uint8_t* dst_loc = reinterpret_cast<uint8_t*>(desc.out_ptrs[t]) + (int64_t)peer_row_start * rb + lo;
            copy_chunk_single(src_ipc, dst_loc, hi - lo, tid, nthreads);
        }
        t_off += (total_b + 15) & ~15LL;
    }
}

// ============================================================================
// Fast 2-GPU Specialized IPC ReduceScatter (BF16, dim=0)
//
// Each rank sends ONLY the peer's slice (half of AllReduce payload!),
// then reads peer's contribution to our slice and adds into local slice in FP32,
// writing BF16 directly to `output`!
// ============================================================================
static __device__ __forceinline__ uint32_t add_bf16x2_via_fp32(uint32_t a, uint32_t b) {
    float a0 = __uint_as_float(a << 16);
    float b0 = __uint_as_float(b << 16);
    float a1 = __uint_as_float(a & 0xFFFF0000u);
    float b1 = __uint_as_float(b & 0xFFFF0000u);
    __hip_bfloat16 r0 = __float2bfloat16(a0 + b0);
    __hip_bfloat16 r1 = __float2bfloat16(a1 + b1);
    uint16_t u0 = *reinterpret_cast<const uint16_t*>(&r0);
    uint16_t u1 = *reinterpret_cast<const uint16_t*>(&r1);
    return static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
}

__global__ __launch_bounds__(256)
void ipc_reduce_scatter_bf16_2gpu_kernel(
    const uint16_t* __restrict__ input,  // [(s0 + s1), H] bf16
    uint16_t* __restrict__ output,       // [my_rows, H] bf16
    PtrArray data_bufs,
    PtrArray flag_bufs,
    uint64_t* __restrict__ call_cnts,
    int32_t s0,
    int32_t s1,
    int32_t H,
    int64_t slot_bytes,
    int64_t region_bytes,
    int32_t rank
) {
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int peer = rank ^ 1;

    __shared__ uint64_t s_call;
    if (tid == 0) {
        uint64_t c = call_cnts[bid] + 1;
        call_cnts[bid] = c;
        s_call = c;
    }
    __syncthreads();
    const uint64_t call = s_call;
    const int64_t slot_off = static_cast<int64_t>(call & 1ULL) * slot_bytes;

    const int32_t my_rows = (rank == 0) ? s0 : s1;
    const int32_t peer_rows = (rank == 0) ? s1 : s0;
    const int32_t my_row_start = (rank == 0) ? 0 : s0;
    const int32_t peer_row_start = (rank == 0) ? s0 : 0;

    const int64_t row_bytes = (int64_t)H * 2;

    // 1. Push peer's slice from `input[peer_row_start : peer_row_start + peer_rows]`
    //    directly into peer's IPC buffer (128-bit coalesced P2P writes!)
    {
        const int64_t peer_total_b = (int64_t)peer_rows * row_bytes;
        const int64_t chunk = (((peer_total_b + nblocks - 1) / nblocks) + 15) & ~15LL;
        const int64_t lo = (int64_t)bid * chunk;
        const int64_t hi = (lo + chunk < peer_total_b) ? (lo + chunk) : peer_total_b;
        if (lo < hi) {
            const uint8_t* src =
                reinterpret_cast<const uint8_t*>(input) + (int64_t)peer_row_start * row_bytes + lo;
            uint8_t* dst_peer =
                reinterpret_cast<uint8_t*>(data_bufs.ptrs[peer]) + slot_off + (int64_t)rank * region_bytes + lo;
            copy_chunk_single(src, dst_peer, hi - lo, tid, nthreads);
        }
    }

    // 2. Single system-scope release/acquire handshake
    __syncthreads();
    if (tid == 0) {
        uint64_t* peer_flag = reinterpret_cast<uint64_t*>(flag_bufs.ptrs[peer]) + (int64_t)rank * nblocks + bid;
        const uint64_t* my_flag = reinterpret_cast<const uint64_t*>(flag_bufs.ptrs[rank]) + (int64_t)peer * nblocks + bid;
        sys_store_release_u64(peer_flag, call);
        while (sys_load_acquire_u64(my_flag) < call) {
            // spin
        }
    }
    __syncthreads();

    // 3. Fused pull + FP32 add + BF16 write for our own slice
    {
        const int64_t my_total_b = (int64_t)my_rows * row_bytes;
        const int64_t chunk = (((my_total_b + nblocks - 1) / nblocks) + 15) & ~15LL;
        const int64_t lo = (int64_t)bid * chunk;
        const int64_t hi = (lo + chunk < my_total_b) ? (lo + chunk) : my_total_b;
        if (lo < hi) {
            const uint4* loc4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint8_t*>(input) + (int64_t)my_row_start * row_bytes + lo);
            const uint4* rem4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint8_t*>(data_bufs.ptrs[rank]) + slot_off + (int64_t)peer * region_bytes + lo);
            uint4* out4 = reinterpret_cast<uint4*>(
                reinterpret_cast<uint8_t*>(output) + lo);
            int64_t n4 = (hi - lo) >> 4;
            for (int64_t i = tid; i < n4; i += nthreads) {
                uint4 a = loc4[i];
                uint4 b = rem4[i];
                uint4 c;
                c.x = add_bf16x2_via_fp32(a.x, b.x);
                c.y = add_bf16x2_via_fp32(a.y, b.y);
                c.z = add_bf16x2_via_fp32(a.z, b.z);
                c.w = add_bf16x2_via_fp32(a.w, b.w);
                out4[i] = c;
            }
        }
    }
}

// ============================================================================
// Fused Masked MoE Sum + 2-GPU HSW IPC ReduceScatter (BF16, H=2048, top_k<=32)
//
// Eliminates:
//   - Separate `masked_moe_sum` kernel launch + barrier (43x/step)
//   - Intermediate `[s0+s1, 2048]` BF16 HBM write + readback (43x/step)
//   - HSW IPC latency by overlapping local `second` reduction with peer P2P push!
// Bit-exact with `masked_moe_sum_vec8_kernel<true>` + `ipc_reduce_scatter_bf16_2gpu_kernel`.
// ============================================================================
static __device__ __forceinline__ uint32_t compute_local_expert_mask(
    const void* __restrict__ topk_ids,
    int ids_is_i64,
    const int32_t* __restrict__ expert_map,
    int32_t m,
    int32_t top_k,
    int32_t global_num_experts,
    int tid
) {
    uint32_t local_bit = 0;
    if (tid < top_k) {
        const int64_t idx = (int64_t)m * top_k + tid;
        int64_t gid = ids_is_i64
            ? reinterpret_cast<const int64_t*>(topk_ids)[idx]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(topk_ids)[idx]);
        if (gid >= 0 && gid < global_num_experts) {
            if (expert_map == nullptr || expert_map[gid] >= 0) {
                local_bit = 1u;
            }
        }
    }
    // Warp 0 (lanes 0..63 on gfx936) ballots valid expert bits (top_k <= 32)
    uint64_t b = __ballot(local_bit != 0);
    return static_cast<uint32_t>(b & 0xFFFFFFFFULL);
}

static __device__ __forceinline__ uint4 sum_row_masked_bf16_vec8(
    const uint4* __restrict__ second4,  // [M, top_k, 256] uint4 (H=2048)
    int32_t m,
    int32_t top_k,
    uint32_t mask,
    int tid
) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t base = (int64_t)m * top_k * 256 + tid;
    uint32_t bits = mask;
    while (bits != 0u) {
        int k = __ffs(bits) - 1;
        bits &= (bits - 1u);
        uint4 v = second4[base + (int64_t)k * 256];
        const uint16_t* raw = reinterpret_cast<const uint16_t*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] += __uint_as_float(static_cast<uint32_t>(raw[j]) << 16);
        }
    }
    uint4 out_v;
    uint16_t* out_raw = reinterpret_cast<uint16_t*>(&out_v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __hip_bfloat16 b = __float2bfloat16(acc[j]);
        out_raw[j] = *reinterpret_cast<const uint16_t*>(&b);
    }
    return out_v;
}

__global__ __launch_bounds__(256)
void ipc_masked_moe_sum_rs_bf16_2gpu_kernel(
    const uint4* __restrict__ second4,  // [(s0 + s1), top_k, 256] uint4 (H=2048)
    const void* __restrict__ topk_ids,
    int32_t ids_is_i64,
    const int32_t* __restrict__ expert_map,
    uint4* __restrict__ output4,        // [my_rows, 256] uint4
    PtrArray data_bufs,
    PtrArray flag_bufs,
    uint64_t* __restrict__ call_cnts,
    int32_t s0,
    int32_t s1,
    int32_t top_k,
    int32_t global_num_experts,
    int64_t slot_bytes,
    int64_t region_bytes,
    int32_t rank
) {
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const int tid = threadIdx.x;  // 0..255 -> 1 uint4 (8 bf16) per thread for H=2048
    const int peer = rank ^ 1;

    __shared__ uint64_t s_call;
    __shared__ uint32_t s_mask;
    if (tid == 0) {
        uint64_t c = call_cnts[bid] + 1;
        call_cnts[bid] = c;
        s_call = c;
    }
    __syncthreads();
    const uint64_t call = s_call;
    const int64_t slot_off = static_cast<int64_t>(call & 1ULL) * slot_bytes;

    const int32_t my_rows = (rank == 0) ? s0 : s1;
    const int32_t peer_rows = (rank == 0) ? s1 : s0;
    const int32_t my_row_start = (rank == 0) ? 0 : s0;
    const int32_t peer_row_start = (rank == 0) ? s0 : 0;

    uint4* peer_ipc4 = reinterpret_cast<uint4*>(
        reinterpret_cast<uint8_t*>(data_bufs.ptrs[peer]) + slot_off + (int64_t)rank * region_bytes
    );
    const uint4* my_recv4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint8_t*>(data_bufs.ptrs[rank]) + slot_off + (int64_t)peer * region_bytes
    );

    // 1. Reduce peer's rows directly from `second` and push over HSW IPC
    for (int32_t r = bid; r < peer_rows; r += nblocks) {
        const int32_t m = peer_row_start + r;
        if (tid < 64) {
            uint32_t mask = compute_local_expert_mask(
                topk_ids, ids_is_i64, expert_map, m, top_k, global_num_experts, tid
            );
            if (tid == 0) s_mask = mask;
        }
        __syncthreads();
        uint4 v = sum_row_masked_bf16_vec8(second4, m, top_k, s_mask, tid);
        peer_ipc4[(int64_t)r * 256 + tid] = v;
        if (r + nblocks < peer_rows) __syncthreads();
    }

    // 2. Signal peer IMMEDIATELY before computing our local rows so HSW push overlaps!
    __syncthreads();
    if (tid == 0) {
        uint64_t* peer_flag = reinterpret_cast<uint64_t*>(flag_bufs.ptrs[peer]) + (int64_t)rank * nblocks + bid;
        sys_store_release_u64(peer_flag, call);
    }

    // 3. Overlapped local reduction for up to 2 rows per block (covers my_rows <= 128 with nblocks=64!)
    constexpr int kMaxRegRows = 2;
    uint4 reg_loc[kMaxRegRows];
    #pragma unroll
    for (int ri = 0; ri < kMaxRegRows; ++ri) {
        const int32_t r = bid + ri * nblocks;
        if (r < my_rows) {
            const int32_t m = my_row_start + r;
            if (tid < 64) {
                uint32_t mask = compute_local_expert_mask(
                    topk_ids, ids_is_i64, expert_map, m, top_k, global_num_experts, tid
                );
                if (tid == 0) s_mask = mask;
            }
            __syncthreads();
            reg_loc[ri] = sum_row_masked_bf16_vec8(second4, m, top_k, s_mask, tid);
            if (ri + 1 < kMaxRegRows && r + nblocks < my_rows) __syncthreads();
        }
    }

    // 4. Wait for peer's signal (HSW transfer was overlapped with Step 3!)
    if (tid == 0) {
        const uint64_t* my_flag = reinterpret_cast<const uint64_t*>(flag_bufs.ptrs[rank]) + (int64_t)peer * nblocks + bid;
        while (sys_load_acquire_u64(my_flag) < call) {
            // spin
        }
    }
    __syncthreads();

    // 5. Add peer's contribution to our register-buffered local rows and store to `output`
    #pragma unroll
    for (int ri = 0; ri < kMaxRegRows; ++ri) {
        const int32_t r = bid + ri * nblocks;
        if (r < my_rows) {
            const int64_t off = (int64_t)r * 256 + tid;
            uint4 a = reg_loc[ri];
            uint4 b = my_recv4[off];
            uint4 c;
            c.x = add_bf16x2_via_fp32(a.x, b.x);
            c.y = add_bf16x2_via_fp32(a.y, b.y);
            c.z = add_bf16x2_via_fp32(a.z, b.z);
            c.w = add_bf16x2_via_fp32(a.w, b.w);
            output4[off] = c;
        }
    }

    // Tail rows if my_rows > kMaxRegRows * nblocks (e.g. > 128)
    for (int32_t r = bid + kMaxRegRows * nblocks; r < my_rows; r += nblocks) {
        const int32_t m = my_row_start + r;
        if (tid < 64) {
            uint32_t mask = compute_local_expert_mask(
                topk_ids, ids_is_i64, expert_map, m, top_k, global_num_experts, tid
            );
            if (tid == 0) s_mask = mask;
        }
        __syncthreads();
        uint4 a = sum_row_masked_bf16_vec8(second4, m, top_k, s_mask, tid);
        const int64_t off = (int64_t)r * 256 + tid;
        uint4 b = my_recv4[off];
        uint4 c;
        c.x = add_bf16x2_via_fp32(a.x, b.x);
        c.y = add_bf16x2_via_fp32(a.y, b.y);
        c.z = add_bf16x2_via_fp32(a.z, b.z);
        c.w = add_bf16x2_via_fp32(a.w, b.w);
        output4[off] = c;
        __syncthreads();
    }
}

// Match torch.mul(int8, fp32, out=bf16) on both ranks, including the sign of
// quantized zeros. Convert the signed bytes actually transmitted, not the input.
static __device__ __forceinline__ uint4 dequant_bf16_vec8(uint64_t packed, float scale) {
    uint16_t bits[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int8_t q = static_cast<int8_t>(packed >> (8 * j));
        bits[j] = __builtin_bit_cast(uint16_t, __float2bfloat16(float(q) * scale));
    }
    return __builtin_bit_cast(uint4, bits);
}

// ============================================================================
// Fused Per-Token Dynamic INT8 Quant + 2-GPU HSW IPC AllGather (H=2048)
//
// In ONE kernel launch:
//   - Loads local BF16 hidden_states[r, 0..2047] once (1 uint4/thread)
//   - Computes per-row absmax / 127.0f in LDS (matches per_token_quant_int8)
//   - Writes INT8 row + FP32 scale + topk_weights + topk_ids to BOTH local
//     output and peer's HSW IPC buffer
//   - Single release/acquire handshake per block, then pulls peer's rows!
// ============================================================================
__global__ __launch_bounds__(256)
void ipc_quant_ag_2gpu_kernel(
    const uint4* __restrict__ in_bf16,      // [my_rows, 256] uint4 (H=2048)
    const uint8_t* __restrict__ in_w,       // [my_rows, rb_w]
    const uint8_t* __restrict__ in_ids,     // [my_rows, rb_ids]
    int8_t* __restrict__ out_q,             // [s0+s1, 2048]
    float* __restrict__ out_scale,          // [s0+s1]
    uint8_t* __restrict__ out_w,            // [s0+s1, rb_w]
    uint8_t* __restrict__ out_ids,          // [s0+s1, rb_ids]
    uint4* __restrict__ out_bf16,           // optional local [s0+s1, 256], never sent
    int32_t rb_w,                           // bytes per row of topk_weights (multiple of 4)
    int32_t rb_ids,                         // bytes per row of topk_ids (multiple of 4)
    PtrArray data_bufs,
    PtrArray flag_bufs,
    uint64_t* __restrict__ call_cnts,
    int32_t s0,
    int32_t s1,
    int64_t slot_bytes,
    int64_t region_bytes,
    int32_t rank
) {
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const int tid = threadIdx.x;  // 0..255 (4 waves of 64)
    const int peer = rank ^ 1;

    __shared__ uint64_t s_call;
    __shared__ float s_wmax[4];
    if (tid == 0) {
        uint64_t c = call_cnts[bid] + 1;
        call_cnts[bid] = c;
        s_call = c;
    }
    __syncthreads();
    const uint64_t call = s_call;
    const int64_t slot_off = static_cast<int64_t>(call & 1ULL) * slot_bytes;

    const int32_t my_rows = (rank == 0) ? s0 : s1;
    const int32_t peer_rows = (rank == 0) ? s1 : s0;
    const int32_t my_row_start = (rank == 0) ? 0 : s0;
    const int32_t peer_row_start = (rank == 0) ? s0 : 0;

    // Pack per-row IPC record: [2048B int8 | 4B scale | rb_w | rb_ids] padded to 16B
    const int64_t off_scale = 2048;
    const int64_t off_w = off_scale + 4;
    const int64_t off_ids = off_w + rb_w;
    const int64_t rec_bytes = (off_ids + rb_ids + 15) & ~15LL;

    uint8_t* peer_ipc =
        reinterpret_cast<uint8_t*>(data_bufs.ptrs[peer]) + slot_off + (int64_t)rank * region_bytes;
    const uint8_t* my_recv =
        reinterpret_cast<const uint8_t*>(data_bufs.ptrs[rank]) + slot_off + (int64_t)peer * region_bytes;

    // 1. Quantize local rows + push (q, scale, w, ids) to local output AND peer IPC buffer
    for (int32_t r = bid; r < my_rows; r += nblocks) {
        const uint4 raw4 = in_bf16[(int64_t)r * 256 + tid];
        const uint16_t* raw16 = reinterpret_cast<const uint16_t*>(&raw4);
        float vals[8];
        float tmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = __uint_as_float(static_cast<uint32_t>(raw16[j]) << 16);
            vals[j] = fv;
            float av = fabsf(fv);
            tmax = (av > tmax) ? av : tmax;
        }
        // Wave64 max reduction
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            float o = __shfl_xor(tmax, off, 64);
            tmax = (o > tmax) ? o : tmax;
        }
        if ((tid & 63) == 0) s_wmax[tid >> 6] = tmax;
        __syncthreads();
        float amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0e-7f;
        float inv_scale = 1.0f / scale;

        uint64_t packed8 = 0;
        int8_t* q8 = reinterpret_cast<int8_t*>(&packed8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float qf = rintf(vals[j] * inv_scale);
            qf = fminf(fmaxf(qf, -128.0f), 127.0f);
            q8[j] = static_cast<int8_t>(static_cast<int32_t>(qf));
        }

        const int32_t dst_row = my_row_start + r;
        uint8_t* peer_rec = peer_ipc + (int64_t)r * rec_bytes;

        reinterpret_cast<uint64_t*>(out_q + (int64_t)dst_row * 2048)[tid] = packed8;
        reinterpret_cast<uint64_t*>(peer_rec)[tid] = packed8;

        if (tid == 0) {
            out_scale[dst_row] = scale;
            *reinterpret_cast<float*>(peer_rec + off_scale) = scale;
        }
        // Copy topk_weights & topk_ids (4-byte aligned, tiny: 32 bytes each for top_k=8)
        int32_t nw4 = rb_w >> 2;
        if (tid < nw4) {
            uint32_t wv = reinterpret_cast<const uint32_t*>(in_w + (int64_t)r * rb_w)[tid];
            reinterpret_cast<uint32_t*>(out_w + (int64_t)dst_row * rb_w)[tid] = wv;
            reinterpret_cast<uint32_t*>(peer_rec + off_w)[tid] = wv;
        }
        int32_t ni4 = rb_ids >> 2;
        if (tid < ni4) {
            uint32_t iv = reinterpret_cast<const uint32_t*>(in_ids + (int64_t)r * rb_ids)[tid];
            reinterpret_cast<uint32_t*>(out_ids + (int64_t)dst_row * rb_ids)[tid] = iv;
            reinterpret_cast<uint32_t*>(peer_rec + off_ids)[tid] = iv;
        }
        if (out_bf16) {
            out_bf16[(int64_t)dst_row * 256 + tid] = dequant_bf16_vec8(packed8, scale);
        }
        if (r + nblocks < my_rows) __syncthreads();
    }

    // 2. Signal peer & wait
    __syncthreads();
    if (tid == 0) {
        uint64_t* peer_flag = reinterpret_cast<uint64_t*>(flag_bufs.ptrs[peer]) + (int64_t)rank * nblocks + bid;
        const uint64_t* my_flag = reinterpret_cast<const uint64_t*>(flag_bufs.ptrs[rank]) + (int64_t)peer * nblocks + bid;
        sys_store_release_u64(peer_flag, call);
        while (sys_load_acquire_u64(my_flag) < call) {
            // spin
        }
    }
    __syncthreads();

    // 3. Pull peer's packed (q, scale, w, ids) into local outputs
    for (int32_t r = bid; r < peer_rows; r += nblocks) {
        const int32_t dst_row = peer_row_start + r;
        const uint8_t* src_rec = my_recv + (int64_t)r * rec_bytes;
        // Pull 2048B int8 as 128 x uint4 (tid < 128) or 256 x uint64 (all 256 threads)
        const uint64_t packed8 = reinterpret_cast<const uint64_t*>(src_rec)[tid];
        reinterpret_cast<uint64_t*>(out_q + (int64_t)dst_row * 2048)[tid] = packed8;
        // The acquire above covers the scale in the same record. Reading
        // out_scale here would race the write by thread 0.
        const float scale = *reinterpret_cast<const float*>(src_rec + off_scale);
        if (tid == 0) {
            out_scale[dst_row] = scale;
        }
        if (out_bf16) {
            out_bf16[(int64_t)dst_row * 256 + tid] = dequant_bf16_vec8(packed8, scale);
        }
        int32_t nw4 = rb_w >> 2;
        if (tid < nw4) {
            reinterpret_cast<uint32_t*>(out_w + (int64_t)dst_row * rb_w)[tid] =
                reinterpret_cast<const uint32_t*>(src_rec + off_w)[tid];
        }
        int32_t ni4 = rb_ids >> 2;
        if (tid < ni4) {
            reinterpret_cast<uint32_t*>(out_ids + (int64_t)dst_row * rb_ids)[tid] =
                reinterpret_cast<const uint32_t*>(src_rec + off_ids)[tid];
        }
    }
}

extern "C" {

int ipc_alloc_uncached(int64_t nbytes, void** out_ptr, uint8_t* out_handle_64) {
    void* ptr = nullptr;
    hipError_t err = hipExtMallocWithFlags(&ptr, (size_t)nbytes, hipDeviceMallocUncached);
    if (err != hipSuccess) return (int)err;
    err = hipMemset(ptr, 0, (size_t)nbytes);
    if (err != hipSuccess) {
        hipFree(ptr);
        return (int)err;
    }
    err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        hipFree(ptr);
        return (int)err;
    }
    hipIpcMemHandle_t handle;
    err = hipIpcGetMemHandle(&handle, ptr);
    if (err != hipSuccess) {
        hipFree(ptr);
        return (int)err;
    }
    static_assert(sizeof(hipIpcMemHandle_t) == 64, "hipIpcMemHandle_t must be 64 bytes");
    std::memcpy(out_handle_64, &handle, 64);
    *out_ptr = ptr;
    return 0;
}

int ipc_open_handle(const uint8_t* handle_64, void** out_ptr) {
    hipIpcMemHandle_t handle;
    std::memcpy(&handle, handle_64, 64);
    void* ptr = nullptr;
    hipError_t err = hipIpcOpenMemHandle(&ptr, handle, hipIpcMemLazyEnablePeerAccess);
    if (err != hipSuccess) return (int)err;
    *out_ptr = ptr;
    return 0;
}

int ipc_close_handle(void* ptr) {
    return (int)hipIpcCloseMemHandle(ptr);
}

int ipc_free_uncached(void* ptr) {
    return (int)hipFree(ptr);
}

int ipc_all_gather_2gpu_launch(
    int num_tensors,
    const void* in0, const void* in1, const void* in2, const void* in3,
    void* out0, void* out1, void* out2, void* out3,
    int32_t rb0, int32_t rb1, int32_t rb2, int32_t rb3,
    void* data_buf0, void* data_buf1,
    void* flag_buf0, void* flag_buf1,
    void* call_cnts,
    int32_t s0, int32_t s1,
    int64_t slot_bytes, int64_t region_bytes,
    int32_t rank, int32_t nblocks,
    hipStream_t stream
) {
    if (num_tensors <= 0 || num_tensors > kMaxTensors) return -1;
    TensorDesc desc{};
    desc.num_tensors = num_tensors;
    desc.in_ptrs[0] = in0; desc.in_ptrs[1] = in1; desc.in_ptrs[2] = in2; desc.in_ptrs[3] = in3;
    desc.out_ptrs[0] = out0; desc.out_ptrs[1] = out1; desc.out_ptrs[2] = out2; desc.out_ptrs[3] = out3;
    desc.row_bytes[0] = rb0; desc.row_bytes[1] = rb1; desc.row_bytes[2] = rb2; desc.row_bytes[3] = rb3;

    PtrArray data_bufs{};
    data_bufs.ptrs[0] = data_buf0; data_bufs.ptrs[1] = data_buf1;
    PtrArray flag_bufs{};
    flag_bufs.ptrs[0] = flag_buf0; flag_bufs.ptrs[1] = flag_buf1;

    hipLaunchKernelGGL(
        ipc_all_gather_2gpu_kernel,
        dim3(nblocks), dim3(256), 0, stream,
        desc, data_bufs, flag_bufs,
        reinterpret_cast<uint64_t*>(call_cnts),
        s0, s1, slot_bytes, region_bytes, rank
    );
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int ipc_reduce_scatter_bf16_2gpu_launch(
    const void* input,
    void* output,
    void* data_buf0, void* data_buf1,
    void* flag_buf0, void* flag_buf1,
    void* call_cnts,
    int32_t s0, int32_t s1, int32_t H,
    int64_t slot_bytes, int64_t region_bytes,
    int32_t rank, int32_t nblocks,
    hipStream_t stream
) {
    if ((H & 7) != 0) return -1;  // require 16-byte aligned rows (H multiple of 8 bf16)
    PtrArray data_bufs{};
    data_bufs.ptrs[0] = data_buf0; data_bufs.ptrs[1] = data_buf1;
    PtrArray flag_bufs{};
    flag_bufs.ptrs[0] = flag_buf0; flag_bufs.ptrs[1] = flag_buf1;

    hipLaunchKernelGGL(
        ipc_reduce_scatter_bf16_2gpu_kernel,
        dim3(nblocks), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(input),
        reinterpret_cast<uint16_t*>(output),
        data_bufs, flag_bufs,
        reinterpret_cast<uint64_t*>(call_cnts),
        s0, s1, H, slot_bytes, region_bytes, rank
    );
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int ipc_masked_moe_sum_rs_bf16_2gpu_launch(
    const void* second,
    const void* topk_ids,
    int32_t ids_is_i64,
    const void* expert_map,
    void* output,
    void* data_buf0, void* data_buf1,
    void* flag_buf0, void* flag_buf1,
    void* call_cnts,
    int32_t s0, int32_t s1,
    int32_t top_k, int32_t H, int32_t global_num_experts,
    int64_t slot_bytes, int64_t region_bytes,
    int32_t rank, int32_t nblocks,
    hipStream_t stream
) {
    if (H != 2048 || top_k <= 0 || top_k > 32) return -1;
    PtrArray data_bufs{};
    data_bufs.ptrs[0] = data_buf0; data_bufs.ptrs[1] = data_buf1;
    PtrArray flag_bufs{};
    flag_bufs.ptrs[0] = flag_buf0; flag_bufs.ptrs[1] = flag_buf1;

    hipLaunchKernelGGL(
        ipc_masked_moe_sum_rs_bf16_2gpu_kernel,
        dim3(nblocks), dim3(256), 0, stream,
        reinterpret_cast<const uint4*>(second),
        topk_ids, ids_is_i64,
        reinterpret_cast<const int32_t*>(expert_map),
        reinterpret_cast<uint4*>(output),
        data_bufs, flag_bufs,
        reinterpret_cast<uint64_t*>(call_cnts),
        s0, s1, top_k, global_num_experts,
        slot_bytes, region_bytes, rank
    );
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

int ipc_quant_ag_bf16_2gpu_launch(
    const void* in_bf16,
    const void* in_w,
    const void* in_ids,
    void* out_q,
    void* out_scale,
    void* out_w,
    void* out_ids,
    int32_t rb_w,
    int32_t rb_ids,
    void* data_buf0, void* data_buf1,
    void* flag_buf0, void* flag_buf1,
    void* call_cnts,
    int32_t s0, int32_t s1,
    int64_t slot_bytes, int64_t region_bytes,
    int32_t rank, int32_t nblocks,
    hipStream_t stream, void* out_bf16
) {
    if ((rb_w & 3) != 0 || (rb_ids & 3) != 0) return -1;
    PtrArray data_bufs{};
    data_bufs.ptrs[0] = data_buf0; data_bufs.ptrs[1] = data_buf1;
    PtrArray flag_bufs{};
    flag_bufs.ptrs[0] = flag_buf0; flag_bufs.ptrs[1] = flag_buf1;

    hipLaunchKernelGGL(
        ipc_quant_ag_2gpu_kernel,
        dim3(nblocks), dim3(256), 0, stream,
        reinterpret_cast<const uint4*>(in_bf16),
        reinterpret_cast<const uint8_t*>(in_w),
        reinterpret_cast<const uint8_t*>(in_ids),
        reinterpret_cast<int8_t*>(out_q),
        reinterpret_cast<float*>(out_scale),
        reinterpret_cast<uint8_t*>(out_w),
        reinterpret_cast<uint8_t*>(out_ids),
        reinterpret_cast<uint4*>(out_bf16),
        rb_w, rb_ids,
        data_bufs, flag_bufs,
        reinterpret_cast<uint64_t*>(call_cnts),
        s0, s1, slot_bytes, region_bytes, rank
    );
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}

// Preserve the v1 ABI and the same wire protocol for mixed installations.
int ipc_quant_ag_2gpu_launch(
    const void* in_bf16, const void* in_w, const void* in_ids,
    void* out_q, void* out_scale, void* out_w, void* out_ids,
    int32_t rb_w, int32_t rb_ids,
    void* data_buf0, void* data_buf1, void* flag_buf0, void* flag_buf1,
    void* call_cnts, int32_t s0, int32_t s1, int64_t slot_bytes, int64_t region_bytes,
    int32_t rank, int32_t nblocks, hipStream_t stream
) {
    return ipc_quant_ag_bf16_2gpu_launch(
        in_bf16, in_w, in_ids, out_q, out_scale, out_w, out_ids, rb_w, rb_ids,
        data_buf0, data_buf1, flag_buf0, flag_buf1, call_cnts, s0, s1,
        slot_bytes, region_bytes, rank, nblocks, stream, nullptr);
}

}  // extern "C"
