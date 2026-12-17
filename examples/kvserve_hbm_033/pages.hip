// Single-layer E5M2 staging and slot mapping. KVServe owns the actual codecs.
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
using B = unsigned char;
using F = hip_bfloat16;
__global__ void gather(const B *tmp, const long *slots, F *rows, int n) {
  long s = slots[blockIdx.x];
  for (int i = threadIdx.x; i < 2048; i += 256) {
    long idx = (s / 64) * 131072 + ((i / 128) * 64 + s % 64) * 128 + i % 128;
    rows[blockIdx.x * 2048 + i] =
        F(s >= 0 && s < n * 64
              ? __half2float(__ushort_as_half(unsigned(tmp[idx]) << 8))
              : 0.f);
  }
}
// Each 64-token page holds 65536 code bytes then 4096 bytes of scales/metadata.
__global__ void insert(B *kv, const long *slots, const B *codes,
                       const unsigned *meta, int n, bool mix, int rows) {
  long s = slots[blockIdx.x];
  if (s < 0 || s >= n * 64)
    return;
  B *pg = kv + (s / 64) * 69632;
  for (int i = threadIdx.x; i < 1024; i += 256)
    pg[(i / 64 * 64 + s % 64) * 64 + i % 64] = codes[blockIdx.x * 1024 + i];
  if (threadIdx.x < 16) {
    int a = threadIdx.x * 64 + s % 64, b = blockIdx.x * 16 + threadIdx.x;
    if (mix) {
      auto *p = (const unsigned short *)meta;
      auto *out = (unsigned short *)(pg + 65536);
      out[a] = p[b];
      out[a + 1024] = p[b + rows];
    } else
      ((unsigned *)(pg + 65536))[a] = meta[b];
  }
}
// Prefix sharing can alias physical pages; restore each page exactly once.
__global__ void unique_pages(int *w, const int *bt, int pitch, int width,
                             const int *lengths, int n) {
  int r = blockIdx.x;
  for (int i = threadIdx.x; i < min(width, (lengths[r] + 63) / 64); i += 256) {
    unsigned p = bt[r * pitch + i];
    if (p < unsigned(n) && atomicExch(w + 1 + p, 1) == 0)
      w[1 + n + atomicAdd(w, 1)] = p;
  }
}
__global__ void pairs(const int *w, long *ids, int n, int m) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < m) {
    ids[i * 2] = i < w[0] ? w[n + 1 + i] : 0;
    ids[i * 2 + 1] = i < w[0] ? i : -1;
  }
}
__global__ void stage(const int *w, const B *kv, B *dst, unsigned short *meta,
                      int n, int m) {
  int i = blockIdx.x / 16;
  int x = blockIdx.x % 16 * 256 + threadIdx.x;
  if (i >= w[0])
    return;
  const B *src = kv + w[1 + n + i] * 69632;
  ((uint4 *)dst)[i * 4096 + x] = ((const uint4 *)src)[x];
  if (x < 128) {
    auto *p = (const uint4 *)(src + 65536);
    ((uint4 *)meta)[i * 128 + x] = p[x];
    ((uint4 *)meta)[(m + i) * 128 + x] = p[128 + x];
  }
}
__device__ B e5(float x) {
  unsigned sign = __float_as_uint(x) >> 31;
  float a = fminf(fabsf(x), 57344.f);
  unsigned u = __float_as_uint(a);
  return (sign << 7) |
         (a < 0x1p-14f ? __float2uint_rn(a * 65536.f)
                       : ((u + 0xfffff + ((u >> 21) & 1)) >> 21) - 448);
}
__global__ void to_fp8(const int *w, const F *val, B *tmp, int n) {
  int i = blockIdx.x / 128;
  if (i >= w[0])
    return;
  int offset = (blockIdx.x % 128) * 1024 + threadIdx.x * 4;
  auto *x = val + i * 131072 + offset;
  *((uchar4 *)(tmp + w[n + 1 + i] * 131072 + offset)) = make_uchar4(
      e5(float(x[0])), e5(float(x[1])), e5(float(x[2])), e5(float(x[3])));
}
extern "C" int pages(int op, B *kv, B *tmp, int n, long *slots, int batch,
                     F *val, B *codes, unsigned *meta, int *w, long *ids,
                     const int *bt, int pitch, int width, const int *lens,
                     int m, int mix, hipStream_t s) {
  if (op == 0)
    gather<<<batch, 256, 0, s>>>(tmp, slots, val, n);
  if (op == 1)
    insert<<<batch, 256, 0, s>>>(kv, slots, codes, meta, n, mix, batch * 16);
  if (op == 2) {
    auto err = hipMemsetAsync(w, 0, (n + 1) * 4, s);
    if (err != hipSuccess)
      return err;
    unique_pages<<<batch, 256, 0, s>>>(w, bt, pitch, width, lens, n);
    if (mix)
      stage<<<m * 16, 256, 0, s>>>(w, kv, codes, (unsigned short *)meta, n, m);
    else
      pairs<<<(m + 255) / 256, 256, 0, s>>>(w, ids, n, m);
  }
  if (op == 3)
    to_fp8<<<m * 128, 256, 0, s>>>(w, val, tmp, n);
  return hipGetLastError();
}
