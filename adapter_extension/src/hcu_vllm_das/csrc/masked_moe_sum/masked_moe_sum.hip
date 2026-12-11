// SPDX-License-Identifier: Apache-2.0
// Pure-HIP gfx936 Masked MoE Sum: skips non-local / invalid EP routes so
// stage-2 `second` buffer needs no zero-initialization (`torch.empty`) and
// skips ~50% of HBM reads on EP=2.

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace {

template <bool IS_BF16>
__device__ __forceinline__ float load_elem_to_f32(uint16_t raw) {
    if constexpr (IS_BF16) {
        hip_bfloat16 b;
        b.data = raw;
        return static_cast<float>(b);
    } else {
        union {
            uint16_t u;
            __half h;
        } cvt;
        cvt.u = raw;
        return __half2float(cvt.h);
    }
}

template <bool IS_BF16>
__device__ __forceinline__ uint16_t store_f32_to_elem(float v) {
    if constexpr (IS_BF16) {
        hip_bfloat16 b = hip_bfloat16(v);
        return b.data;
    } else {
        union {
            uint16_t u;
            __half h;
        } cvt;
        cvt.h = __float2half_rn(v);
        return cvt.u;
    }
}

template <bool IS_BF16>
__global__ __launch_bounds__(64)
void masked_moe_sum_vec8_kernel(
    const uint16_t* __restrict__ second,
    const void* __restrict__ topk_ids,
    int ids_is_i64,
    const int32_t* __restrict__ expert_map,
    uint16_t* __restrict__ out,
    int M,
    int top_k,
    int H,
    int global_num_experts
) {
    const int m = blockIdx.y;
    const int h_base = (blockIdx.x * 64 + threadIdx.x) * 8;
    if (m >= M || h_base >= H) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t id_row = static_cast<int64_t>(m) * top_k;
    const int64_t sec_tok_base = id_row * H + h_base;

    for (int k = 0; k < top_k; ++k) {
        int64_t gid = ids_is_i64
            ? reinterpret_cast<const int64_t*>(topk_ids)[id_row + k]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(topk_ids)[id_row + k]);
        if (gid < 0 || gid >= global_num_experts) continue;
        if (expert_map != nullptr && expert_map[gid] < 0) continue;

        const uint4 v = *reinterpret_cast<const uint4*>(second + sec_tok_base + static_cast<int64_t>(k) * H);
        const uint16_t* raw = reinterpret_cast<const uint16_t*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] += load_elem_to_f32<IS_BF16>(raw[j]);
        }
    }

    uint4 out_v;
    uint16_t* out_raw = reinterpret_cast<uint16_t*>(&out_v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out_raw[j] = store_f32_to_elem<IS_BF16>(acc[j]);
    }
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * H + h_base) = out_v;
}

}  // namespace

extern "C" int hcu_masked_moe_sum_v1(
    const void* second,
    const void* topk_ids,
    int ids_is_i64,
    const void* expert_map,
    void* out,
    int M,
    int top_k,
    int H,
    int global_num_experts,
    int is_bf16,
    hipStream_t stream
) {
    if (M <= 0 || top_k <= 0 || H <= 0 || (H & 7) != 0) return -1;
    const dim3 grid((H + 511) / 512, M);
    const dim3 block(64);
    const auto* sec_p = reinterpret_cast<const uint16_t*>(second);
    const auto* emap_p = reinterpret_cast<const int32_t*>(expert_map);
    auto* out_p = reinterpret_cast<uint16_t*>(out);
    if (is_bf16) {
        hipLaunchKernelGGL(
            (masked_moe_sum_vec8_kernel<true>),
            grid, block, 0, stream,
            sec_p, topk_ids, ids_is_i64, emap_p, out_p,
            M, top_k, H, global_num_experts
        );
    } else {
        hipLaunchKernelGGL(
            (masked_moe_sum_vec8_kernel<false>),
            grid, block, 0, stream,
            sec_p, topk_ids, ids_is_i64, emap_p, out_p,
            M, top_k, H, global_num_experts
        );
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -2;
}
