// SPDX-License-Identifier: Apache-2.0
// Split 512 indirect rows over four waves. Each lane owns one hidden column.
#include <hip/hip_runtime.h>
#include <cstdint>

__global__ void sum_rows(const uint16_t* __restrict__ embedding,
                         const uint16_t* __restrict__ probs,
                         const int64_t* __restrict__ ids,
                         float* __restrict__ output) {
    __shared__ float partial[4][64];
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int col = blockIdx.x * 64 + lane;
    const int base = blockIdx.y * 512 + wave * 128;
    float acc = 0;
    #pragma unroll 8
    for (int j = 0; j < 128; ++j) {
        int token = static_cast<int>(ids[base + j]);
        float value = __uint_as_float(unsigned(embedding[token * 2048 + col]) << 16);
        acc += value * __uint_as_float(unsigned(probs[base + j]) << 16);
    }
    partial[wave][lane] = acc;
    __syncthreads();
    if (!wave)
        output[blockIdx.y * 2048 + col] = (partial[0][lane] + partial[1][lane]) +
                                         (partial[2][lane] + partial[3][lane]);
    return;
}

extern "C" int weighted_embedding(const uint16_t* embedding, const uint16_t* probs,
                                   const int64_t* ids, float* out, int rows,
                                   hipStream_t stream) {
    sum_rows<<<dim3(32, rows), 256, 0, stream>>>(embedding, probs, ids, out);
    return hipGetLastError();
}
