// SPDX-License-Identifier: Apache-2.0
// Qwen4 QSA -> KVServe P1 frames. One workgroup per K or V token row.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace {
using Byte = unsigned char;
using BF = hip_bfloat16;
constexpr int kMax = 16;
constexpr int kFrame = 16 + 512 * 520;
struct Batch {
    Byte* pages[kMax];  // start of the complete slab
    Byte* wires[kMax];
};

__device__ inline float bf(float x) {
    // Finite E5M2 values stay within FP32 range for the entire transform.
    // Keep the high 16 bits, rounding halfway cases to even.
    unsigned u = __float_as_uint(x);
    return __uint_as_float((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u);
}

// BF16 round after every butterfly, including the final normalization.
__device__ inline void transform(float (&v)[4]) {
    const int lane = threadIdx.x % 32;
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float b = __shfl_xor(v[j], step, 32);
            v[j] = bf((lane & step) ? b - v[j] : v[j] + b);
        }
    }
    #pragma unroll
    for (int step = 1; step <= 2; step *= 2) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!(j & step)) {
                float a = v[j], b = v[j + step];
                v[j] = bf(a + b);
                v[j + step] = bf(a - b);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = bf(v[j] * 0.08838834764831845f);
    return;
}

// Round BF16 to E5M2 once, including subnormals. Saturate like the reference.
__device__ inline Byte e5m2(float x) {
    unsigned sign = __float_as_uint(x) >> 31;
    float a = fminf(fabsf(x), 57344.0f);
    unsigned u = __float_as_uint(a);
    unsigned bits = a < 0x1p-14f ? __float2uint_rn(a * 65536.0f)
        : ((u + 0xfffff + ((u >> 21) & 1)) >> 21) - 112 * 4;
    return (sign << 7) | bits;
}

// QSA shares a scale across four 128-value transforms; dense KV does not.
template<bool Encode, bool Wide>
__device__ inline void quantize(Byte* page, Byte* codes, BF* low, BF* scale) {
    int tid = threadIdx.x;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (Encode) {
            v[j] = __half2float(__ushort_as_half(unsigned(page[j * 32]) << 8));
        } else {
            int q = (codes[j * 16] >> ((tid & 1) * 4)) & 15;
            v[j] = bf(bf(q * float(*scale)) + float(*low));
        }
    }
    transform(v);
    if constexpr (Encode) {
        float lo = fminf(fminf(v[0], v[1]), fminf(v[2], v[3]));
        float hi = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
        __shared__ float mins[4], maxs[4];
        #pragma unroll
        for (int d = 16; d; d /= 2) {
            lo = fminf(lo, __shfl_xor(lo, d, 32));
            hi = fmaxf(hi, __shfl_xor(hi, d, 32));
        }
        if constexpr (Wide) {
            if (tid % 32 == 0) {
                mins[tid / 32] = lo;
                maxs[tid / 32] = hi;
            }
            __syncthreads();
            lo = fminf(fminf(mins[0], mins[1]), fminf(mins[2], mins[3]));
            hi = fmaxf(fmaxf(maxs[0], maxs[1]), fmaxf(maxs[2], maxs[3]));
        }
        float s = bf(fmaxf(bf(hi - lo), bf(1e-5f)) / 14.0f);
        if (!(tid % (Wide ? 128 : 32))) {
            *low = BF(lo);
            *scale = BF(s);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = min(15, max(0, __float2int_rn(bf(bf(v[j] - lo) / s))));
            int other = __shfl_xor(q, 1, 32);
            if (!(tid & 1)) codes[j * 16] = q | (other << 4);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) page[j * 32] = e5m2(v[j]);
    }
    return;
}

// DMTP3 adds five full attention layers but no compressed indexers.
constexpr int kIndexers = 11;
template<bool Encode, int Tokens, int Layers, bool HeadMajor>
__global__ void codec(Batch batch, int* bad) {
    constexpr int kTokens = Tokens;
    constexpr int kIndex = kIndexers * (Tokens / 4) * 128 * 2;
    constexpr int kWire = ((Tokens + 511) / 512) * 16 + Tokens * 520;
    constexpr int kCopies = kIndex / (128 * sizeof(uint4));
    static_assert(kIndex % (128 * sizeof(uint4)) == 0);

    int slab = blockIdx.y;
    if (blockIdx.x < kCopies) {
        int j = blockIdx.x * 128 + threadIdx.x;
        auto* raw = reinterpret_cast<uint4*>(batch.pages[slab]);
        auto* wire = reinterpret_cast<uint4*>(batch.wires[slab]);
        if constexpr (Encode) wire[j] = raw[j];
        else raw[j] = wire[j];
        return;
    }
    int id = blockIdx.x - kCopies;
    int token = (id / 2) % kTokens, kv = id % 2;
    int layer = id / (2 * kTokens);
    int frame = token / 512;
    int remaining = kTokens - frame * 512;
    int n = remaining < 512 ? remaining : 512;
    int row = kv * n + token % 512;
    int tid = threadIdx.x, col = tid / 32 * 128 + tid % 32;
    int head = tid / 64;
    int row_offset = HeadMajor ? head * kTokens + token : 2 * token + head;
    Byte* page = batch.pages[slab] + kIndex + layer * kTokens * 1024
                 + row_offset * 512 + kv * 256 + col % 256;
    Byte* wire = batch.wires[slab] + kIndex + layer * kWire + frame * kFrame;
    if (row == 0 && tid == 0) {
        auto* header = reinterpret_cast<uint32_t*>(wire);
        if constexpr (Encode) {
            header[0] = 0x0150424B;
            header[1] = 4;
            header[2] = n * 1024;
            header[3] = 0;
        } else if (header[0] != 0x0150424B || header[1] != 4 ||
                   header[2] != n * 1024 || header[3] != 0) {
            atomicExch(bad, 1);
        }
    }
    // All offsets below use fixed geometry, never untrusted frame lengths.
    auto* low = reinterpret_cast<BF*>(wire + 16 + n * 512) + row;
    auto* scale = low + 2 * n;
    Byte* codes = wire + 16 + row * 256 + col / 2;
    quantize<Encode, true>(page, codes, low, scale);
}

// Batch independent regions. Keep launch arguments below 4 KiB.
constexpr int kRegions = 192;
struct Regions {
    Byte* pages[kRegions];
    Byte* wires[kRegions];
};

template<bool Encode>
__global__ void dense_codec(Regions batch, int groups, int* bad) {
    int tid = threadIdx.x, col = tid % 32;
    int row = blockIdx.x * 4 + tid / 32;
    if (row >= groups) return;
    Byte* page = batch.pages[blockIdx.y] + row * 128 + col;
    Byte* wire = batch.wires[blockIdx.y];
    if (!row && !col) {
        auto* header = reinterpret_cast<uint32_t*>(wire);
        if constexpr (Encode) {
            header[0] = 0x01444B56;
            header[1] = 4;
            header[2] = groups;
            header[3] = 128;
        } else if (header[0] != 0x01444B56 || header[1] != 4 ||
                   header[2] != groups || header[3] != 128) {
            atomicExch(bad, 1);
        }
    }
    Byte* codes = wire + 16 + row * 64 + col / 2;
    auto* low = reinterpret_cast<BF*>(wire + 16 + groups * 64) + row;
    quantize<Encode, false>(page, codes, low, low + groups);
}
}  // namespace

extern "C" int kvserve_dense_v1(Byte** pages, Byte** wires, int count, int encode,
                                int* bad, hipStream_t stream, int groups) {
    if (count <= 0 || groups <= 0 || groups > (1 << 23)) return hipErrorInvalidValue;
    for (int start = 0; start < count; start += kRegions) {
        Regions batch{};
        int n = count - start < kRegions ? count - start : kRegions;
        for (int i = 0; i < n; ++i) {
            batch.pages[i] = pages[start + i];
            batch.wires[i] = wires[start + i];
        }
        dim3 grid((groups + 3) / 4, n);
        if (encode) dense_codec<true><<<grid, 128, 0, stream>>>(batch, groups, bad);
        else dense_codec<false><<<grid, 128, 0, stream>>>(batch, groups, bad);
        auto rc = hipGetLastError();
        if (rc != hipSuccess) return rc;
    }
    return hipSuccess;
}

template<int Tokens, int Layers, bool HeadMajor>
int qsa(Byte** pages, Byte** wires, int count, int encode, int* bad, hipStream_t stream) {
    if (count <= 0 || count > kMax) return hipErrorInvalidValue;
    Batch batch{};
    for (int i = 0; i < count; ++i) {
        batch.pages[i] = pages[i];
        batch.wires[i] = wires[i];
    }
    constexpr int copies = kIndexers * (Tokens / 4) * 128 * 2 / (128 * sizeof(uint4));
    dim3 grid(copies + 2 * Tokens * Layers, count);
    if (encode) codec<true, Tokens, Layers, HeadMajor><<<grid, 128, 0, stream>>>(batch, bad);
    else codec<false, Tokens, Layers, HeadMajor><<<grid, 128, 0, stream>>>(batch, bad);
    return hipGetLastError();
}

extern "C" int kvserve_q4_v1(Byte** pages, Byte** wires, int count, int encode,
                             int* bad, hipStream_t stream) {
    return qsa<1120, 11, false>(pages, wires, count, encode, bad, stream);
}

extern "C" int kvserve_q4_dmtp3_v1(Byte** pages, Byte** wires, int count, int encode,
                                   int* bad, hipStream_t stream) {
    return qsa<2176, 16, true>(pages, wires, count, encode, bad, stream);
}
