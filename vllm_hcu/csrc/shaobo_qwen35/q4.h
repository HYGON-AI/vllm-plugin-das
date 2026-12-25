// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include <cstdint>
#include <hip/hip_runtime.h>
using V4 = float __attribute__((ext_vector_type(4)));
using U = uint16_t;
template <int W, int R, int NW, bool INTERLEAVE>
__global__ void
q4_update(const float *__restrict__ norm, const float *__restrict__ gate,
          const U *__restrict__ v, const int *__restrict__ ix,
          const int *__restrict__ acc, const int *__restrict__ cu, float *state,
          U *out, int pitch, int stride, int batchSize, int slots) {
  constexpr int wave = 64;
  constexpr int D = 128 / W / 4;
  constexpr int per = wave / W;
  constexpr int groups = R * per * NW;
  // In the wide-batch path, neighboring workgroups visit distinct heads.
  static_assert(128 % groups == 0);
  const int n = blockIdx.z;
  const int h = INTERLEAVE ? blockIdx.x % 48 : blockIdx.y;
  const int slice = INTERLEAVE ? blockIdx.x / 48 : blockIdx.x;
  const int lane = threadIdx.x % W, grp = threadIdx.x / W;
  int t0 = cu[n];
  const int end = cu[n + 1];
  if (t0 < 0 || end <= t0 || end > 4 * batchSize || end - t0 > 4)
    return;
  const int count = end - t0;
  int sel = acc[n];
  if (sel <= 0 || sel > 4)
    return;
  int read = ix[n * 4 + sel - 1];
  if (read <= 0 || read >= slots)
    return;
  int first = slice * groups + grp;
  int offset = h * 16384 + first * 128 + lane * 4;
  V4 data[R][D];
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int j = 0; j < D; j++)
      data[r][j] = *(const V4 *)(state + int64_t(read) * pitch + offset +
                                 r * (per * NW) * 128 + j * W * 4);
  }
#pragma unroll 1
  for (int i = 0; i < count; i++) {
    int t = t0 + i;
    int dest = ix[n * 4 + i];
    float g = gate[(t * 48 + h) * 2], beta = gate[(t * 48 + h) * 2 + 1];
    const float *nq = norm + (t * 16 + h / 3) * 256 + lane * 4;
    V4 k[D], q[D];
#pragma unroll
    for (int j = 0; j < D; j++) {
      q[j] = *(const V4 *)(nq + j * W * 4);
      k[j] = *(const V4 *)(nq + 128 + j * W * 4);
    }
    float d[R] = {}, o[R] = {};
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
      for (int j = 0; j < D; j++) {
        data[r][j] *= g;
#pragma unroll
        for (int z = 0; z < 4; z++)
          d[r] += k[j][z] * data[r][j][z];
      }
    }
#pragma unroll
    for (int s = W / 2; s > 0; s >>= 1) {
#pragma unroll
      for (int r = 0; r < R; r++)
        d[r] += __shfl_xor(d[r], s, W);
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
      int row = first + r * per * NW;
      float update =
          (__uint_as_float((uint32_t)v[t * stride + h * 128 + row] << 16) -
           d[r]) *
          beta;
#pragma unroll
      for (int j = 0; j < D; j++) {
        data[r][j] += k[j] * update;
#pragma unroll
        for (int z = 0; z < 4; z++)
          o[r] += q[j][z] * data[r][j][z];
        if (dest > 0 && dest < slots)
          *(V4 *)(state + int64_t(dest) * pitch + offset + r * per * NW * 128 +
                  j * W * 4) = data[r][j];
      }
    }
#pragma unroll
    for (int s = W / 2; s > 0; s >>= 1) {
#pragma unroll
      for (int r = 0; r < R; r++)
        o[r] += __shfl_xor(o[r], s, W);
    }
    if (!lane) {
#pragma unroll
      for (int r = 0; r < R; r++) {
        uint32_t a = __float_as_uint(o[r]);
        out[(t * 48 + h) * 128 + first + r * per * NW] =
            (U)((a + 32767 + ((a >> 16) & 1)) >> 16);
      }
    }
  }
}

template <int W, int NW, bool Interleave>
static int launch_q4(const float *norm, const float *gate, const U *v,
                     const int *ix, const int *acc, const int *cu, float *state,
                     U *out, int pitch, int stride, int batch, int slots,
                     hipStream_t stream) {
  constexpr int slices = 128 / (64 / W * 2 * NW);
  dim3 grid(Interleave ? slices * 48 : slices, Interleave ? 1 : 48, batch);
  q4_update<W, 2, NW, Interleave><<<grid, 64 * NW, 0, stream>>>(
      norm, gate, v, ix, acc, cu, state, out, pitch, stride, batch, slots);
  return hipGetLastError();
}
