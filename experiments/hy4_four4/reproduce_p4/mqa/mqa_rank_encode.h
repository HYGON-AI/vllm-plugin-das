// SPDX-License-Identifier: MIT
// Experimental rank representation: never consume as numeric MQA logits.
#pragma once
#include <stdint.h>
#if defined(__HIPCC__) || defined(__CUDACC__)
#define HY4_RANK_INLINE __host__ __device__ __forceinline__
#else
#define HY4_RANK_INLINE inline
#endif

HY4_RANK_INLINE uint32_t hy4_rank_encode_bits(uint32_t bits) {
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return 0x7f800000u; // All NaNs above original+inf.
    if (magnitude == 0) return 0x80000000u;         // Collapse signed-zero ties.
    return (bits & 0x80000000u) ? bits : bits-1u;
}

HY4_RANK_INLINE float hy4_rank_encode_float(float value) {
    union { float f; uint32_t u; } item;
    item.f = value;
    item.u = hy4_rank_encode_bits(item.u);
    return item.f;
}
#undef HY4_RANK_INLINE
