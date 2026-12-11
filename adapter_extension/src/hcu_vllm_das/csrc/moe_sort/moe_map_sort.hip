// SPDX-License-Identifier: Apache-2.0
// Pure HIP C++ single-launch fused EP route-mapping + MoE sorting kernel
// (inspired by SGLang #233) for AITER INT8 ASM MoE (`int8_asm.py`).
//
// Replaces:
//   1. Triton `_route_kernel` (global->local EP mapping + intermediate tensor)
//   2. `aiter.moe_sorting_fwd` (counter zeroing + histogram + prefix sum + scatter)
//
// Supports E_local <= 256, E_global <= 256, K <= 16, M <= 512 (100% of Decode/MTP
// CUDA Graph batches on both TP1 (E=256) and TP1+DP2+EP2 (E_local=128)).

#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxExperts = 256;

__device__ __forceinline__ int wave64_excl_scan(int v, int lane) {
    int x = v;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        int n = __shfl_up(x, off, 64);
        if (lane >= off) x += n;
    }
    return x - v;
}

template <typename IdT, bool HAS_MAP>
__launch_bounds__(kThreads, 2)
__global__ void moe_map_and_sort_single_cta_kernel(
    const IdT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_experts,
    int32_t* __restrict__ out_positions,
    int32_t* __restrict__ out_count,
    int M,
    int K,
    int E_global,
    int E_local,
    int block_m) {
    const int tid = threadIdx.x;
    const int routes = M * K;

    __shared__ int32_t s_map[kMaxExperts];
    __shared__ int32_t s_counts[kMaxExperts];
    __shared__ int32_t s_starts[kMaxExperts];
    __shared__ int32_t s_cursor[kMaxExperts];
    __shared__ int32_t s_wave_totals[4];

    if constexpr (HAS_MAP) {
        if (tid < E_global) s_map[tid] = expert_map[tid];
    }
    s_counts[tid] = 0;
    __syncthreads();

    // Pass 1: histogram local expert counts
    for (int r = tid; r < routes; r += kThreads) {
        int64_t gid = static_cast<int64_t>(topk_ids[r]);
        if (gid >= 0 && gid < E_global) {
            int32_t le = HAS_MAP ? s_map[static_cast<int>(gid)] : static_cast<int32_t>(gid);
            if (le >= 0 && le < E_local) {
                atomicAdd(&s_counts[le], 1);
            }
        }
    }
    __syncthreads();

    // Pass 2: exclusive prefix sum over padded counts across 256 slots (4 Wave64s)
    const int cnt_e = (tid < E_local) ? s_counts[tid] : 0;
    const int pad_e = (cnt_e > 0) ? (((cnt_e + block_m - 1) / block_m) * block_m) : 0;

    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int excl_in_wave = wave64_excl_scan(pad_e, lane);
    if (lane == 63) {
        s_wave_totals[wave_id] = excl_in_wave + pad_e;
    }
    __syncthreads();

    int wave_off = 0;
    if (wave_id == 1) wave_off = s_wave_totals[0];
    else if (wave_id == 2) wave_off = s_wave_totals[0] + s_wave_totals[1];
    else if (wave_id == 3) wave_off = s_wave_totals[0] + s_wave_totals[1] + s_wave_totals[2];

    const int start_e = wave_off + excl_in_wave;
    if (tid < E_local) {
        s_starts[tid] = start_e;
        s_cursor[tid] = start_e;
        out_positions[tid] = cnt_e;
        out_positions[E_local + tid] = start_e;
    }
    if (tid == 0) {
        const int total_padded = s_wave_totals[0] + s_wave_totals[1] + s_wave_totals[2] + s_wave_totals[3];
        out_count[0] = total_padded;
    }
    __syncthreads();

    // Pass 3: write tile expert IDs + padding tail slots for every active expert
    const int32_t pad_id = M | (K << 24);
    if (tid < E_local && pad_e > 0) {
        const int tile_start = start_e / block_m;
        const int num_tiles = pad_e / block_m;
        for (int t = 0; t < num_tiles; ++t) {
            out_experts[tile_start + t] = tid;
        }
        for (int p = cnt_e; p < pad_e; ++p) {
            out_ids[start_e + p] = pad_id;
            out_weights[start_e + p] = 0.0f;
        }
    }

    // Pass 4: scatter valid routes into sorted bins
    for (int r = tid; r < routes; r += kThreads) {
        int64_t gid = static_cast<int64_t>(topk_ids[r]);
        if (gid >= 0 && gid < E_global) {
            int32_t le = HAS_MAP ? s_map[static_cast<int>(gid)] : static_cast<int32_t>(gid);
            if (le >= 0 && le < E_local) {
                int dst = atomicAdd(&s_cursor[le], 1);
                int tok = r / K;
                int slot = r - tok * K;
                out_ids[dst] = tok | (slot << 24);
                out_weights[dst] = topk_weights[r];
            }
        }
    }
    return;
}

}  // namespace

extern "C" int hcu_moe_map_and_sort_v1(
    const void* topk_ids,
    int is_int64,
    const void* topk_weights,
    const void* expert_map,
    void* out_ids,
    void* out_weights,
    void* out_experts,
    void* out_positions,
    void* out_count,
    int M,
    int K,
    int E_global,
    int E_local,
    int block_m,
    void* stream) {
    if (M <= 0 || K <= 0 || E_global <= 0 || E_global > kMaxExperts ||
        E_local <= 0 || E_local > kMaxExperts || block_m <= 0) {
        return -1;
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const bool has_map = (expert_map != nullptr);
    const auto* tw = reinterpret_cast<const float*>(topk_weights);
    const auto* em = reinterpret_cast<const int32_t*>(expert_map);
    auto* oi = reinterpret_cast<int32_t*>(out_ids);
    auto* ow = reinterpret_cast<float*>(out_weights);
    auto* oe = reinterpret_cast<int32_t*>(out_experts);
    auto* op = reinterpret_cast<int32_t*>(out_positions);
    auto* oc = reinterpret_cast<int32_t*>(out_count);

    if (!is_int64) {
        const auto* ti = reinterpret_cast<const int32_t*>(topk_ids);
        if (has_map) {
            hipLaunchKernelGGL((moe_map_and_sort_single_cta_kernel<int32_t, true>),
                               dim3(1), dim3(kThreads), 0, s,
                               ti, tw, em, oi, ow, oe, op, oc, M, K, E_global, E_local, block_m);
        } else {
            hipLaunchKernelGGL((moe_map_and_sort_single_cta_kernel<int32_t, false>),
                               dim3(1), dim3(kThreads), 0, s,
                               ti, tw, em, oi, ow, oe, op, oc, M, K, E_global, E_local, block_m);
        }
    } else {
        const auto* ti = reinterpret_cast<const int64_t*>(topk_ids);
        if (has_map) {
            hipLaunchKernelGGL((moe_map_and_sort_single_cta_kernel<int64_t, true>),
                               dim3(1), dim3(kThreads), 0, s,
                               ti, tw, em, oi, ow, oe, op, oc, M, K, E_global, E_local, block_m);
        } else {
            hipLaunchKernelGGL((moe_map_and_sort_single_cta_kernel<int64_t, false>),
                               dim3(1), dim3(kThreads), 0, s,
                               ti, tw, em, oi, ow, oe, op, oc, M, K, E_global, E_local, block_m);
        }
    }
    return static_cast<int>(hipGetLastError());
}
