// SPDX-License-Identifier: Apache-2.0
// Pure HIP C++ vectorized in-place QSA output gating:
//   attn_out[i] = bf16(float(attn_out[i]) * sigmoid(float(gate[i])))
// Replaces separate PyTorch `sigmoid` + `mul` + temporary [T, 2048] BF16 allocation
// across all 10 Target QSA layers + MTP Draft QSA layer.

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

struct __align__(16) bf16x8 {
    uint16_t v[8];
};

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__launch_bounds__(256, 4)
__global__ void qsa_output_gate_inplace_vec8_kernel(
    bf16x8* __restrict__ attn_out,
    const bf16x8* __restrict__ gate,
    int64_t total_vec8) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec8) return;
    bf16x8 a = attn_out[idx];
    const bf16x8 g = gate[idx];
    bf16x8 o;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float av = bf16_to_f32(a.v[j]);
        float gv = bf16_to_f32(g.v[j]);
        float sig = 1.0f / (1.0f + expf(-gv));
        o.v[j] = f32_to_bf16_rne(av * sig);
    }
    attn_out[idx] = o;
}

}  // namespace

extern "C" int hcu_qsa_output_gate_inplace_bf16(
    void* attn_out,
    const void* gate,
    int64_t numel,
    void* stream) {
    if (numel <= 0) return 0;
    if ((numel & 7) != 0) return -1;
    const int64_t total_vec8 = numel >> 3;
    constexpr int kThreads = 256;
    const int64_t blocks = (total_vec8 + kThreads - 1) / kThreads;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        qsa_output_gate_inplace_vec8_kernel,
        dim3(static_cast<unsigned int>(blocks)),
        dim3(kThreads),
        0,
        s,
        reinterpret_cast<bf16x8*>(attn_out),
        reinterpret_cast<const bf16x8*>(gate),
        total_vec8);
    return static_cast<int>(hipGetLastError());
}
