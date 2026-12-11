// SPDX-License-Identifier: Apache-2.0
// Pure-HIP gfx936 skinny BF16 LM Head GEMM & fused LM Head + Argmax (v3).
//
// Uses BK=128, BN=128, 4 waves (256 threads) with regular coalesced 128-bit
// (uint4) loads and native gfx936 v_mmac_f32_16x16x16_bf16 instructions,
// plus zero-LDS wave-coalesced GEMV+Argmax for ultra-small M<=4.
// Targets >1.15-1.35 TB/s across M=1..80 for N=248320 / N=124160, K=2048.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <limits>

using shortx4 = short __attribute__((ext_vector_type(4)));
using floatx4 = float __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ floatx4 mmac_bf16_16x16x16(
    shortx4 a, shortx4 b, floatx4 c) {
#if defined(__gfx936__) || defined(__gfx928__)
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
#elif defined(__gfx938__)
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, false, false);
#else
    return c;
#endif
}

static __device__ __forceinline__ uint16_t float_to_bf16_rn(float f) {
    __hip_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

// ============================================================================
// High-Bandwidth BK=128 MMAC Skinny BF16 GEMM (X[M, K] @ W[N, K]^T -> Out[M, N])
//
// Key improvements over v2:
// - BK = 128 (only 16 iterations for K=2048 -> half the barriers!)
// - Regular cached 128-bit (uint4) loads (16 threads cover 1 full K=128 row = 256B!)
// - 4 waves = 256 threads => 16 rows per pass -> BN=128 takes 8 uint4 loads/thread,
//   fully hiding HBM latency in register prefetch!
// - Zero-bank-conflict LDS stride (BK + 8 = 136 bf16 = 272 bytes).
// - Supports BM = 16, 32, 48, 64, 80 (single pass over 1GB W even at M=80!).
// ============================================================================
template <int BM_TILES, int BN_PER_WAVE_TILES>
__global__ __launch_bounds__(256, 2)
void skinny_mmac_bk128_gemm_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ Out,
    int M,
    int N,
    int K
) {
    constexpr int BM = BM_TILES * 16;
    constexpr int NWAVES = 4;
    constexpr int BN_WAVE = BN_PER_WAVE_TILES * 16;
    constexpr int BN = NWAVES * BN_WAVE;   // 64 or 128
    constexpr int BK = 128;
    constexpr int LDS_STRIDE = BK + 8;     // 136 bf16 (avoids LDS bank conflicts)

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane_id = tid & 63;
    const int l_lo = lane_id & 15;
    const int l_hi = lane_id >> 4;

    const int n_block = blockIdx.x * BN;
    const int m_block = blockIdx.y * BM;

    // Single-buffered LDS (W: 128*136*2=34KB or 64*136*2=17KB; X: BM*136*2=4..21KB)
    __shared__ uint16_t sW[BN][LDS_STRIDE];
    __shared__ uint16_t sX[BM][LDS_STRIDE];

    floatx4 acc[BM_TILES][BN_PER_WAVE_TILES];
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < BN_PER_WAVE_TILES; ++nt) {
            acc[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    // 16 threads cover BK=128 (8 bf16 = 16 bytes each) -> 256 threads cover 16 rows/pass!
    const int load_k_off = (tid & 15) * 8;   // 0, 8, ..., 120
    const int load_row_base = tid >> 4;      // 0..15
    constexpr int W_PASSES = BN / 16;        // 4 (BN=64) or 8 (BN=128)
    constexpr int X_PASSES = BM / 16;        // 1..5

    uint4 w_reg[W_PASSES];
    uint4 x_reg[X_PASSES];

    auto prefetch_regs = [&](int k0) {
        #pragma unroll
        for (int p = 0; p < W_PASSES; ++p) {
            int gn = n_block + p * 16 + load_row_base;
            if (gn < N) {
                w_reg[p] = *reinterpret_cast<const uint4*>(W + (int64_t)gn * K + k0 + load_k_off);
            } else {
                w_reg[p] = {0, 0, 0, 0};
            }
        }
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int gm = m_block + p * 16 + load_row_base;
            if (gm < M) {
                x_reg[p] = *reinterpret_cast<const uint4*>(X + (int64_t)gm * K + k0 + load_k_off);
            } else {
                x_reg[p] = {0, 0, 0, 0};
            }
        }
    };

    auto store_regs_to_lds = [&]() {
        #pragma unroll
        for (int p = 0; p < W_PASSES; ++p) {
            *reinterpret_cast<uint4*>(&sW[p * 16 + load_row_base][load_k_off]) = w_reg[p];
        }
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            *reinterpret_cast<uint4*>(&sX[p * 16 + load_row_base][load_k_off]) = x_reg[p];
        }
    };

    const int w_wave_base = wave_id * BN_WAVE;

    // Prologue
    prefetch_regs(0);
    store_regs_to_lds();
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool has_next = (k0 + BK < K);
        if (has_next) {
            prefetch_regs(k0 + BK);
        }

        // 8 K-steps of 16 per BK=128 tile
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k_lds = ks * 16 + l_hi * 4;
            shortx4 a_frag[BM_TILES];
            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                a_frag[mt] = *reinterpret_cast<const shortx4*>(
                    &sX[mt * 16 + l_lo][k_lds]);
            }
            #pragma unroll
            for (int nt = 0; nt < BN_PER_WAVE_TILES; ++nt) {
                shortx4 b_frag = *reinterpret_cast<const shortx4*>(
                    &sW[w_wave_base + nt * 16 + l_lo][k_lds]);
                #pragma unroll
                for (int mt = 0; mt < BM_TILES; ++mt) {
                    acc[mt][nt] = mmac_bf16_16x16x16(a_frag[mt], b_frag, acc[mt][nt]);
                }
            }
        }

        if (has_next) {
            __syncthreads();
            store_regs_to_lds();
            __syncthreads();
        }
    }

    // Store BF16 output
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        int gm = m_block + mt * 16 + l_lo;
        if (gm < M) {
            uint16_t* out_row = Out + (int64_t)gm * N;
            #pragma unroll
            for (int nt = 0; nt < BN_PER_WAVE_TILES; ++nt) {
                int gn_base = n_block + w_wave_base + nt * 16 + l_hi;
                floatx4 c = acc[mt][nt];
                if (gn_base + 12 < N) {
                    out_row[gn_base + 0]  = float_to_bf16_rn(c[0]);
                    out_row[gn_base + 4]  = float_to_bf16_rn(c[1]);
                    out_row[gn_base + 8]  = float_to_bf16_rn(c[2]);
                    out_row[gn_base + 12] = float_to_bf16_rn(c[3]);
                } else {
                    if (gn_base + 0 < N)  out_row[gn_base + 0]  = float_to_bf16_rn(c[0]);
                    if (gn_base + 4 < N)  out_row[gn_base + 4]  = float_to_bf16_rn(c[1]);
                    if (gn_base + 8 < N)  out_row[gn_base + 8]  = float_to_bf16_rn(c[2]);
                    if (gn_base + 12 < N) out_row[gn_base + 12] = float_to_bf16_rn(c[3]);
                }
            }
        }
    }
}

// ============================================================================
// High-Bandwidth BK=128 MMAC Fused LM Head + Argmax (Zero logit HBM writes!)
// ============================================================================
template <int BM_TILES, int BN_PER_WAVE_TILES>
__global__ __launch_bounds__(256, 2)
void skinny_mmac_bk128_argmax_stage1_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_idxs,
    int M,
    int valid_N,
    int K
) {
    constexpr int BM = BM_TILES * 16;
    constexpr int NWAVES = 4;
    constexpr int BN_WAVE = BN_PER_WAVE_TILES * 16;
    constexpr int BN = NWAVES * BN_WAVE;
    constexpr int BK = 128;
    constexpr int LDS_STRIDE = BK + 8;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane_id = tid & 63;
    const int l_lo = lane_id & 15;
    const int l_hi = lane_id >> 4;

    const int m_block = blockIdx.y * BM;
    const int G = gridDim.x;
    const int bid = blockIdx.x;
    const int num_n_tiles = (valid_N + BN - 1) / BN;

    __shared__ uint16_t sW[BN][LDS_STRIDE];
    __shared__ uint16_t sX[BM][LDS_STRIDE];

    float best_val[BM_TILES];
    int32_t best_idx[BM_TILES];
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        best_val[mt] = -std::numeric_limits<float>::infinity();
        best_idx[mt] = 0;
    }

    const int load_k_off = (tid & 15) * 8;
    const int load_row_base = tid >> 4;
    constexpr int W_PASSES = BN / 16;
    constexpr int X_PASSES = BM / 16;
    const int w_wave_base = wave_id * BN_WAVE;

    for (int n_tile = bid; n_tile < num_n_tiles; n_tile += G) {
        const int n_block = n_tile * BN;

        floatx4 acc[BM_TILES][BN_PER_WAVE_TILES];
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < BN_PER_WAVE_TILES; ++nt) {
                acc[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        uint4 w_reg[W_PASSES];
        uint4 x_reg[X_PASSES];

        auto prefetch_regs = [&](int k0) {
            #pragma unroll
            for (int p = 0; p < W_PASSES; ++p) {
                int gn = n_block + p * 16 + load_row_base;
                if (gn < valid_N) {
                    w_reg[p] = *reinterpret_cast<const uint4*>(W + (int64_t)gn * K + k0 + load_k_off);
                } else {
                    w_reg[p] = {0, 0, 0, 0};
                }
            }
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int gm = m_block + p * 16 + load_row_base;
                if (gm < M) {
                    x_reg[p] = *reinterpret_cast<const uint4*>(X + (int64_t)gm * K + k0 + load_k_off);
                } else {
                    x_reg[p] = {0, 0, 0, 0};
                }
            }
        };

        auto store_regs_to_lds = [&]() {
            #pragma unroll
            for (int p = 0; p < W_PASSES; ++p) {
                *reinterpret_cast<uint4*>(&sW[p * 16 + load_row_base][load_k_off]) = w_reg[p];
            }
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                *reinterpret_cast<uint4*>(&sX[p * 16 + load_row_base][load_k_off]) = x_reg[p];
            }
        };

        prefetch_regs(0);
        store_regs_to_lds();
        __syncthreads();

        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool has_next = (k0 + BK < K);
            if (has_next) {
                prefetch_regs(k0 + BK);
            }

            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k_lds = ks * 16 + l_hi * 4;
                shortx4 a_frag[BM_TILES];
                #pragma unroll
                for (int mt = 0; mt < BM_TILES; ++mt) {
                    a_frag[mt] = *reinterpret_cast<const shortx4*>(
                        &sX[mt * 16 + l_lo][k_lds]);
                }
                #pragma unroll
                for (int nt = 0; nt < BN_PER_WAVE_TILES; ++nt) {
                    shortx4 b_frag = *reinterpret_cast<const shortx4*>(
                        &sW[w_wave_base + nt * 16 + l_lo][k_lds]);
                    #pragma unroll
                    for (int mt = 0; mt < BM_TILES; ++mt) {
                        acc[mt][nt] = mmac_bf16_16x16x16(a_frag[mt], b_frag, acc[mt][nt]);
                    }
                }
            }

            if (has_next) {
                __syncthreads();
                store_regs_to_lds();
                __syncthreads();
            }
        }

        // Update running per-lane argmax (bf16-rounded to match F.linear().max() semantics)
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < BN_PER_WAVE_TILES; ++nt) {
                int gn_base = n_block + w_wave_base + nt * 16 + l_hi;
                floatx4 c = acc[mt][nt];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int idx = gn_base + j * 4;
                    if (idx < valid_N) {
                        float val = __bfloat162float(__float2bfloat16(c[j]));
                        if (val > best_val[mt] || (val == best_val[mt] && idx < best_idx[mt])) {
                            best_val[mt] = val;
                            best_idx[mt] = idx;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    __shared__ float s_val[NWAVES][BM];
    __shared__ int32_t s_idx[NWAVES][BM];

    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        float v = best_val[mt];
        int32_t idx = best_idx[mt];
        #pragma unroll
        for (int off : {16, 32}) {
            float ov = __shfl_xor(v, off, 64);
            int32_t oidx = __shfl_xor(idx, off, 64);
            if (ov > v || (ov == v && oidx < idx)) {
                v = ov;
                idx = oidx;
            }
        }
        if (l_hi == 0) {
            s_val[wave_id][mt * 16 + l_lo] = v;
            s_idx[wave_id][mt * 16 + l_lo] = idx;
        }
    }
    __syncthreads();

    if (wave_id == 0 && tid < BM) {
        int gm = m_block + tid;
        if (gm < M) {
            float v = s_val[0][tid];
            int32_t idx = s_idx[0][tid];
            #pragma unroll
            for (int w = 1; w < NWAVES; ++w) {
                float ov = s_val[w][tid];
                int32_t oidx = s_idx[w][tid];
                if (ov > v || (ov == v && oidx < idx)) {
                    v = ov;
                    idx = oidx;
                }
            }
            part_vals[(int64_t)gm * G + bid] = v;
            part_idxs[(int64_t)gm * G + bid] = idx;
        }
    }
}

__global__ __launch_bounds__(256)
void skinny_argmax_stage2_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_idxs,
    float* __restrict__ out_vals,
    int64_t* __restrict__ out_idxs,
    int G,
    int64_t vocab_start
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    float v = -std::numeric_limits<float>::infinity();
    int32_t idx = 0;
    const float* pv = part_vals + (int64_t)m * G;
    const int32_t* pi = part_idxs + (int64_t)m * G;
    for (int i = tid; i < G; i += 256) {
        float ov = pv[i];
        int32_t oidx = pi[i];
        if (ov > v || (ov == v && oidx < idx)) {
            v = ov;
            idx = oidx;
        }
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        float ov = __shfl_xor(v, off, 64);
        int32_t oidx = __shfl_xor(idx, off, 64);
        if (ov > v || (ov == v && oidx < idx)) {
            v = ov;
            idx = oidx;
        }
    }
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    if ((tid & 63) == 0) {
        sv[tid >> 6] = v;
        si[tid >> 6] = idx;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0];
        int32_t bi = si[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                bv = sv[w];
                bi = si[w];
            }
        }
        if (out_vals != nullptr) out_vals[m] = bv;
        out_idxs[m] = vocab_start + (int64_t)bi;
    }
}

extern "C" {

int skinny_mmac_bk128_gemm_launch(
    const void* X, const void* W, void* Out,
    int M, int N, int K, int variant, hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return -1;
    const auto* x_p = reinterpret_cast<const uint16_t*>(X);
    const auto* w_p = reinterpret_cast<const uint16_t*>(W);
    auto* o_p = reinterpret_cast<uint16_t*>(Out);

    if (variant == 0) {
        if (M <= 16) variant = 2;       // BM=16, BN=128
        else if (M <= 32) variant = 4;  // BM=32, BN=128
        else if (M <= 48) variant = 6;  // BM=48, BN=128
        else if (M <= 64) variant = 8;  // BM=64, BN=128
        else variant = 10;              // BM=80, BN=128
    }

    dim3 block(256);
    switch (variant) {
        case 1: hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<1, 1>), dim3((N+63)/64, (M+15)/16), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 2: hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<1, 2>), dim3((N+127)/128, (M+15)/16), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 3: hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<2, 1>), dim3((N+63)/64, (M+31)/32), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 4: hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<2, 2>), dim3((N+127)/128, (M+31)/32), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 5: hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<3, 1>), dim3((N+63)/64, (M+47)/48), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 6: hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<3, 2>), dim3((N+127)/128, (M+47)/48), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 7: hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<4, 1>), dim3((N+63)/64, (M+63)/64), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 8: hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<4, 2>), dim3((N+127)/128, (M+63)/64), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 9: hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<5, 1>), dim3((N+63)/64, (M+79)/80), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 10: hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<5, 2>), dim3((N+127)/128, (M+79)/80), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        default: return -2;
    }
    return (hipGetLastError() == hipSuccess) ? 0 : -3;
}

int skinny_mmac_bk128_argmax_launch(
    const void* X, const void* W,
    void* part_vals, void* part_idxs, void* out_vals, void* out_idxs,
    int M, int valid_N, int K, int G, int64_t vocab_start, int variant, hipStream_t stream
) {
    if (M <= 0 || valid_N <= 0 || K <= 0 || (K & 127) != 0 || G <= 0) return -1;
    const auto* x_p = reinterpret_cast<const uint16_t*>(X);
    const auto* w_p = reinterpret_cast<const uint16_t*>(W);
    auto* pv_p = reinterpret_cast<float*>(part_vals);
    auto* pi_p = reinterpret_cast<int32_t*>(part_idxs);
    auto* ov_p = reinterpret_cast<float*>(out_vals);
    auto* oi_p = reinterpret_cast<int64_t*>(out_idxs);

    if (variant == 0) {
        if (M <= 16) variant = 2;
        else if (M <= 32) variant = 4;
        else variant = 6;
    }

    dim3 block(256);
    switch (variant) {
        case 1: hipLaunchKernelGGL((skinny_mmac_bk128_argmax_stage1_kernel<1, 1>), dim3(G, (M+15)/16), block, 0, stream, x_p, w_p, pv_p, pi_p, M, valid_N, K); break;
        case 2: hipLaunchKernelGGL((skinny_mmac_bk128_argmax_stage1_kernel<1, 2>), dim3(G, (M+15)/16), block, 0, stream, x_p, w_p, pv_p, pi_p, M, valid_N, K); break;
        case 3: hipLaunchKernelGGL((skinny_mmac_bk128_argmax_stage1_kernel<2, 1>), dim3(G, (M+31)/32), block, 0, stream, x_p, w_p, pv_p, pi_p, M, valid_N, K); break;
        case 4: hipLaunchKernelGGL((skinny_mmac_bk128_argmax_stage1_kernel<2, 2>), dim3(G, (M+31)/32), block, 0, stream, x_p, w_p, pv_p, pi_p, M, valid_N, K); break;
        case 5: hipLaunchKernelGGL((skinny_mmac_bk128_argmax_stage1_kernel<3, 1>), dim3(G, (M+47)/48), block, 0, stream, x_p, w_p, pv_p, pi_p, M, valid_N, K); break;
        case 6: hipLaunchKernelGGL((skinny_mmac_bk128_argmax_stage1_kernel<3, 2>), dim3(G, (M+47)/48), block, 0, stream, x_p, w_p, pv_p, pi_p, M, valid_N, K); break;
        default: return -2;
    }
    hipLaunchKernelGGL(skinny_argmax_stage2_kernel, dim3(M), block, 0, stream, pv_p, pi_p, ov_p, oi_p, G, vocab_start);
    return (hipGetLastError() == hipSuccess) ? 0 : -3;
}

}  // extern "C"
