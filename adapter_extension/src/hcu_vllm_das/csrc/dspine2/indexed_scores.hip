// SPDX-License-Identifier: Apache-2.0
// One gfx936 wave per candidate. Avoid materializing [batch, candidates, 2048].
#include <hip/hip_runtime.h>
#include <cstdint>

using packed_bf16 = uint16_t __attribute__((ext_vector_type(8)));

__global__ void score_rows(const packed_bf16* __restrict__ head,
                           const packed_bf16* __restrict__ query,
                           const int64_t* __restrict__ ids,
                           float* __restrict__ scores, int width) {
    int row = blockIdx.x * 4 + threadIdx.x / 64;
    int lane = threadIdx.x % 64;
    int token = static_cast<int>(ids[row]);
    float acc = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = lane + i * 64;
        packed_bf16 x = head[token * 256 + k];
        packed_bf16 y = query[(row / width) * 256 + k];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc += __uint_as_float(unsigned(x[j]) << 16) *
                   __uint_as_float(unsigned(y[j]) << 16);
    }
    #pragma unroll
    for (int d = 32; d > 0; d /= 2)
        acc += __shfl_down(acc, d, 64);
    if (!lane) scores[row] = acc;
    return;
}

extern "C" int indexed_scores(const void* head, const void* query,
                               const int64_t* ids, float* out, int rows,
                               int width, hipStream_t stream) {
    score_rows<<<rows * width / 4, 256, 0, stream>>>(
        static_cast<const packed_bf16*>(head),
        static_cast<const packed_bf16*>(query), ids, out, width);
    return hipGetLastError();
}
