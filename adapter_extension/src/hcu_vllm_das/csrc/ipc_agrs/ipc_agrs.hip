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

}  // extern "C"
