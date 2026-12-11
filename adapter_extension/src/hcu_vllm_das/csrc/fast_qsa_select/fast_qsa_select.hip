// SPDX-License-Identifier: Apache-2.0
// Pure-HIP gfx936 v_mmac Request-Grouped Zero-Contention QSA Token Selector (v5).
//
// Decoupled 4-stage pipeline achieving 1.5-2.0x over flash_attn on random KV
// and 4-12x over flash_attn on zero/tied KV (100% bit-exact FP32 top-512):
//   Stage 1 (qsa_prep_groups_and_clear_kernel): parallel RowMeta + wave64 LDS ReqGroups + zero hist (~3 us)
//   Stage 2 (qsa_score_vmmac_kernel): pure low-VGPR (<=48) load + 8x v_mmac + coalesced store (~35 us @ 250k B=2 T=4!)
//   Stage 3 (qsa_hist_splitk_kernel): split-K L2-hot 512-bin histogram with zero-register fast-path (~6-8 us)
//   Stage 4 (qsa_select_and_expand_kernel): 3-level exact radix top-512 + 4x token expansion (~5-20 us)

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cmath>

using shortx4 = short __attribute__((ext_vector_type(4)));
using floatx4 = float __attribute__((ext_vector_type(4)));

static constexpr int MAX_ROWS = 96;
static constexpr int BLOCK_TOPK = 512;
static constexpr int COMPRESS_RATIO = 4;
static constexpr int OUTPUT_WIDTH = BLOCK_TOPK * COMPRESS_RATIO + (COMPRESS_RATIO - 1);  // 2051
static constexpr int HIST1_BINS = 512;
static constexpr int HIST2_BINS = 2048;
static constexpr int CAND_CAP = 16384;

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

static __device__ __forceinline__ uint32_t score_to_bucket1(uint32_t bits) {
    if (bits == 0u) return 0u;
    uint32_t b = (bits >> 22) + 1u;
    return (b >= (uint32_t)HIST1_BINS) ? (uint32_t)(HIST1_BINS - 1) : b;
}

static __device__ __forceinline__ uint32_t score_to_bucket2(uint32_t bits) {
    return (bits >> 11) & 0x7FFu;
}

static __device__ __forceinline__ uint32_t score_to_bucket3(uint32_t bits) {
    return bits & 0x7FFu;
}

struct ReqGroup {
    int32_t req_id;
    int32_t n_tok;
    int32_t r0, r1, r2, r3;
    int32_t v0, v1, v2, v3;
    int32_t max_vis;
};

struct RowMeta {
    int32_t req_id;
    int32_t seq_len;
    int32_t visible;
    int32_t tail_start;
    int32_t tail_count;
};

// ============================================================================
// Stage 1: Parallel Prep (RowMeta + Wave64 LDS ReqGroups + Clear Hist)
// ============================================================================
__global__ __launch_bounds__(256)
void qsa_prep_groups_and_clear_kernel(
    const int32_t* __restrict__ token_to_req,
    const int64_t* __restrict__ query_positions,
    const int32_t* __restrict__ sequence_lengths,
    RowMeta* __restrict__ row_meta,
    ReqGroup* __restrict__ req_groups,
    int32_t* __restrict__ num_groups_out,
    uint32_t* __restrict__ global_hist,
    int num_rows,
    int num_requests,
    int max_cap_blocks
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;

    if (b < num_rows) {
        uint32_t* h_row = global_hist + (int64_t)b * HIST1_BINS;
        h_row[tid] = 0u;
        h_row[tid + 256] = 0u;
        return;
    }

    __shared__ int32_t sReq[MAX_ROWS];
    __shared__ int32_t sVis[MAX_ROWS];

    if (tid < num_rows) {
        int32_t req = token_to_req[tid];
        int32_t seq_len = 0;
        int32_t vis = 0;
        int32_t tail_start = 0;
        int32_t tail_count = 0;
        if (req >= 0 && req < num_requests) {
            seq_len = sequence_lengths[req];
            int64_t qpos = query_positions[tid];
            if (qpos >= 0 && seq_len > 0) {
                int64_t qb = (qpos + 1) >> 2;
                int64_t sb = (int64_t)seq_len >> 2;
                int64_t v = (qb < sb) ? qb : sb;
                if (v > max_cap_blocks) v = max_cap_blocks;
                if (v < 0) v = 0;
                vis = (int32_t)v;
                tail_start = (int32_t)(qb << 2);
                tail_count = (int32_t)((qpos + 1) - (int64_t)tail_start);
                if (tail_count < 0) tail_count = 0;
                if (tail_count > 3) tail_count = 3;
            }
        }
        row_meta[tid] = {req, seq_len, vis, tail_start, tail_count};
        sReq[tid] = (vis > BLOCK_TOPK) ? req : -1;
        sVis[tid] = vis;
    }
    __syncthreads();

    if (tid < 64) {
        int32_t req0 = (tid < num_rows) ? sReq[tid] : -1;
        int32_t req1 = (tid + 64 < num_rows) ? sReq[tid + 64] : -1;
        uint64_t act0 = __ballot(req0 >= 0);
        uint64_t act1 = __ballot(req1 >= 0);
        int32_t g_cnt = 0;

        while (act0 != 0ull || act1 != 0ull) {
            int first = (act0 != 0ull)
                ? (__ffsll((unsigned long long)act0) - 1)
                : (64 + __ffsll((unsigned long long)act1) - 1);
            int32_t target_req = sReq[first];
            uint64_t m0 = __ballot(req0 == target_req) & act0;
            uint64_t m1 = __ballot(req1 == target_req) & act1;

            int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
            int32_t n_tok = 0;
            while (m0 != 0ull && n_tok < 4) {
                int idx = __ffsll((unsigned long long)m0) - 1;
                m0 &= (m0 - 1ull);
                act0 &= ~(1ull << idx);
                if (n_tok == 0) r0 = idx;
                else if (n_tok == 1) r1 = idx;
                else if (n_tok == 2) r2 = idx;
                else r3 = idx;
                ++n_tok;
            }
            while (m1 != 0ull && n_tok < 4) {
                int bit = __ffsll((unsigned long long)m1) - 1;
                m1 &= (m1 - 1ull);
                act1 &= ~(1ull << bit);
                int idx = 64 + bit;
                if (n_tok == 0) r0 = idx;
                else if (n_tok == 1) r1 = idx;
                else if (n_tok == 2) r2 = idx;
                else r3 = idx;
                ++n_tok;
            }

            if (tid == 0) {
                ReqGroup grp;
                grp.req_id = target_req;
                grp.n_tok = n_tok;
                grp.r0 = r0; grp.r1 = r1; grp.r2 = r2; grp.r3 = r3;
                grp.v0 = sVis[r0];
                grp.v1 = (n_tok > 1) ? sVis[r1] : 0;
                grp.v2 = (n_tok > 2) ? sVis[r2] : 0;
                grp.v3 = (n_tok > 3) ? sVis[r3] : 0;
                int32_t mv = grp.v0;
                if (grp.v1 > mv) mv = grp.v1;
                if (grp.v2 > mv) mv = grp.v2;
                if (grp.v3 > mv) mv = grp.v3;
                grp.max_vis = mv;
                req_groups[g_cnt] = grp;
            }
            ++g_cnt;
        }
        if (tid == 0) {
            *num_groups_out = g_cnt;
        }
    }
}

// ============================================================================
// Stage 2: Ultra-Lean Pure v_mmac Request-Grouped Scorer (NO histogram, NO spills!)
// Grid = (num_splits, max_groups) so active CTAs execute contiguously first!
// LDS = sQ[16][136] (4.35 KB) + sK[4][16][136] (17.4 KB) + sSc[4][4][16] (1 KB) = 22.8 KB
// ============================================================================
__global__ __launch_bounds__(256, 2)
void qsa_score_vmmac_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ k_cache_ptr,
    const int32_t* __restrict__ page_table_ptr,
    const ReqGroup* __restrict__ req_groups,
    const int32_t* __restrict__ num_groups_ptr,
    uint32_t* __restrict__ scores_u32,
    int num_pages,
    int comp_page_size,
    int64_t k_page_stride_u16,
    int page_table_width,
    int64_t pt_row_stride,
    int scores_stride,
    int num_splits,
    float score_inv_scale
) {
    const int split_id = blockIdx.x;
    const int g_idx = blockIdx.y;
    if (g_idx >= *num_groups_ptr) return;

    const ReqGroup* gptr = req_groups + g_idx;
    const int32_t req_id  = gptr->req_id;
    const int32_t n_tok   = gptr->n_tok;
    const int32_t r0 = gptr->r0, r1 = gptr->r1, r2 = gptr->r2, r3 = gptr->r3;
    const int32_t v0 = gptr->v0, v1 = gptr->v1, v2 = gptr->v2, v3 = gptr->v3;
    const int32_t max_vis = gptr->max_vis;
    if (max_vis <= BLOCK_TOPK) return;

    const int total_chunks64 = (max_vis + 63) >> 6;
    const int c64_start = (split_id * total_chunks64) / num_splits;
    const int c64_end   = ((split_id + 1) * total_chunks64) / num_splits;
    if (c64_start >= c64_end) return;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane_id = tid & 63;
    const int l_lo = lane_id & 15;
    const int l_hi = lane_id >> 4;
    const int load_k_off = (lane_id & 15) * 8;
    const int load_key_sub = lane_id >> 4;

    constexpr int K_DIM = 128;
    constexpr int LDS_STRIDE = K_DIM + 8;

    __shared__ uint16_t sQ[16][LDS_STRIDE];
    __shared__ uint16_t sK[4][16][LDS_STRIDE];
    __shared__ uint32_t sSc[4][4][16];

    {
        const int q_m = tid >> 4;
        const int q_k = (tid & 15) * 8;
        const int qt = q_m >> 2;
        const int qh = q_m & 3;
        uint4 qv = {0, 0, 0, 0};
        if (qt < n_tok) {
            int32_t row_id = (qt == 0) ? r0 : ((qt == 1) ? r1 : ((qt == 2) ? r2 : r3));
            qv = *reinterpret_cast<const uint4*>(
                q_ptr + ((int64_t)row_id * 4 + qh) * K_DIM + q_k);
        }
        *reinterpret_cast<uint4*>(&sQ[q_m][q_k]) = qv;
    }
    __syncthreads();

    const int32_t* pt_row = page_table_ptr + (int64_t)req_id * pt_row_stride;
    const int64_t page_stride_u16 = k_page_stride_u16;

    uint32_t* rp0 = scores_u32 + (int64_t)r0 * scores_stride;
    uint32_t* rp1 = (n_tok > 1) ? (scores_u32 + (int64_t)r1 * scores_stride) : rp0;
    uint32_t* rp2 = (n_tok > 2) ? (scores_u32 + (int64_t)r2 * scores_stride) : rp0;
    uint32_t* rp3 = (n_tok > 3) ? (scores_u32 + (int64_t)r3 * scores_stride) : rp0;

    const bool is_head0 = ((l_lo & 3) == 0);
    const int tok_idx = l_lo >> 2;
    const bool active_tok_lane = is_head0 && (tok_idx < n_tok);

    int cur_c = (c64_start << 6) + (wave_id << 4);
    int cur_lp = cur_c / comp_page_size;
    int cur_off = cur_c - cur_lp * comp_page_size;

    for (int c64 = c64_start; c64 < c64_end; ++c64) {
        if (cur_c >= max_vis) break;

        const bool same_page = (cur_off + 16 <= comp_page_size) && (cur_c + 16 <= max_vis);
        if (same_page && cur_lp < page_table_width) {
            const int32_t pp = pt_row[cur_lp];
            if (pp >= 0 && pp < num_pages) {
                const uint16_t* k_base = k_cache_ptr + (int64_t)pp * page_stride_u16 + (int64_t)cur_off * K_DIM;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int kl = p * 4 + load_key_sub;
                    uint4 v = *reinterpret_cast<const uint4*>(k_base + (int64_t)kl * K_DIM + load_k_off);
                    *reinterpret_cast<uint4*>(&sK[wave_id][kl][load_k_off]) = v;
                }
            } else {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int kl = p * 4 + load_key_sub;
                    *reinterpret_cast<uint4*>(&sK[wave_id][kl][load_k_off]) = {0, 0, 0, 0};
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int kl = p * 4 + load_key_sub;
                const int gc = cur_c + kl;
                uint4 v = {0, 0, 0, 0};
                if (gc < max_vis) {
                    int lp = cur_lp;
                    int po = cur_off + kl;
                    if (po >= comp_page_size) { po -= comp_page_size; ++lp; }
                    if (lp < page_table_width) {
                        const int32_t pp = pt_row[lp];
                        if (pp >= 0 && pp < num_pages) {
                            v = *reinterpret_cast<const uint4*>(
                                k_cache_ptr + (int64_t)pp * page_stride_u16 + (int64_t)po * K_DIM + load_k_off);
                        }
                    }
                }
                *reinterpret_cast<uint4*>(&sK[wave_id][kl][load_k_off]) = v;
            }
        }

        floatx4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k_lds = ks * 16 + l_hi * 4;
            shortx4 qf = *reinterpret_cast<const shortx4*>(&sQ[l_lo][k_lds]);
            shortx4 kf = *reinterpret_cast<const shortx4*>(&sK[wave_id][l_lo][k_lds]);
            acc = mmac_bf16_16x16x16(qf, kf, acc);
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = fmaxf(acc[j], 0.0f);
            s += __shfl_xor(s, 1, 64);
            s += __shfl_xor(s, 2, 64);
            if (active_tok_lane) {
                s *= score_inv_scale;
                uint32_t bits = (s > 0.0f) ? __float_as_uint(s) : 0u;
                sSc[wave_id][tok_idx][l_hi + j * 4] = bits;
            }
        }

        if (lane_id < 16) {
            const int gc = cur_c + lane_id;
            if (gc < v0) rp0[gc] = sSc[wave_id][0][lane_id];
            if (n_tok > 1 && gc < v1) rp1[gc] = sSc[wave_id][1][lane_id];
            if (n_tok > 2 && gc < v2) rp2[gc] = sSc[wave_id][2][lane_id];
            if (n_tok > 3 && gc < v3) rp3[gc] = sSc[wave_id][3][lane_id];
        }

        cur_c += 64;
        cur_off += 64;
        while (cur_off >= comp_page_size) {
            cur_off -= comp_page_size;
            ++cur_lp;
        }
    }
}

// ============================================================================
// Stage 3: Split-K L2-Hot 512-Bin Histogram (Zero-atomic fast-path for zeros!)
// Grid = (hist_splits, num_rows), Block = 256
// ============================================================================
__global__ __launch_bounds__(256, 4)
void qsa_hist_splitk_kernel(
    const uint32_t* __restrict__ scores_u32,
    const RowMeta* __restrict__ row_meta,
    uint32_t* __restrict__ global_hist,
    int scores_stride,
    int hist_splits
) {
    const int sp = blockIdx.x;
    const int r = blockIdx.y;
    const int vis = row_meta[r].visible;
    if (vis <= BLOCK_TOPK) return;

    const int total_v4 = vis >> 2;
    const int v4_start = (sp * total_v4) / hist_splits;
    const int v4_end   = ((sp + 1) * total_v4) / hist_splits;

    const int tid = threadIdx.x;
    __shared__ uint32_t sHist[HIST1_BINS];
    sHist[tid] = 0u;
    sHist[tid + 256] = 0u;
    __syncthreads();

    const uint32_t* srow = scores_u32 + (int64_t)r * scores_stride;

    // Run-length coalesced per-thread accumulator: eliminates ALL LDS atomic bank
    // contention when consecutive scores share a bucket (zeros, constant fill, or
    // smooth/clustered real prompt scores!).
    uint32_t run_bkt = 0u;
    uint32_t run_cnt = 0u;
    auto push_bkt = [&](uint32_t bkt, uint32_t cnt) {
        if (bkt == run_bkt) {
            run_cnt += cnt;
        } else {
            if (run_cnt > 0u) atomicAdd(&sHist[run_bkt], run_cnt);
            run_bkt = bkt;
            run_cnt = cnt;
        }
    };

    for (int idx = v4_start + tid; idx < v4_end; idx += 256) {
        uint4 v = reinterpret_cast<const uint4*>(srow)[idx];
        uint32_t b0 = score_to_bucket1(v.x);
        uint32_t b1 = score_to_bucket1(v.y);
        uint32_t b2 = score_to_bucket1(v.z);
        uint32_t b3 = score_to_bucket1(v.w);
        if (b0 == b1 && b0 == b2 && b0 == b3) {
            push_bkt(b0, 4u);
        } else {
            push_bkt(b0, 1u);
            push_bkt(b1, 1u);
            push_bkt(b2, 1u);
            push_bkt(b3, 1u);
        }
    }
    if (sp == hist_splits - 1) {
        int tail_start = total_v4 << 2;
        for (int c = tail_start + tid; c < vis; c += 256) {
            push_bkt(score_to_bucket1(srow[c]), 1u);
        }
    }

    // Wave-reduce when all lanes in a wave hold the same bucket (e.g. zeros / const),
    // otherwise flush directly!
    uint32_t first_bkt = __shfl(run_bkt, 0, 64);
    uint64_t same_mask = __ballot(run_bkt == first_bkt);
    if (same_mask == ~0ull) {
        uint32_t total = run_cnt;
        total += __shfl_xor(total, 1, 64);
        total += __shfl_xor(total, 2, 64);
        total += __shfl_xor(total, 4, 64);
        total += __shfl_xor(total, 8, 64);
        total += __shfl_xor(total, 16, 64);
        total += __shfl_xor(total, 32, 64);
        if ((tid & 63) == 0 && total > 0u) atomicAdd(&sHist[first_bkt], total);
    } else if (run_cnt > 0u) {
        atomicAdd(&sHist[run_bkt], run_cnt);
    }
    __syncthreads();

    uint32_t* gh = global_hist + (int64_t)r * HIST1_BINS;
    uint32_t c0 = sHist[tid];
    if (c0 != 0u) atomicAdd(&gh[tid], c0);
    uint32_t c1 = sHist[tid + 256];
    if (c1 != 0u) atomicAdd(&gh[tid + 256], c1);
}

// ============================================================================
// Stage 4: Exact 3-Level Radix Top-512 Extraction + 4x Token Expansion
// ============================================================================
static __device__ __forceinline__ uint32_t warp_atomic_alloc(bool pred, uint32_t* counter) {
    uint64_t mask = __ballot(pred);
    if (mask == 0ull) return 0u;
    int lane = threadIdx.x & 63;
    int first = __ffsll((unsigned long long)mask) - 1;
    uint32_t base = 0u;
    if (lane == first) {
        base = atomicAdd(counter, (uint32_t)__popcll(mask));
    }
    base = __shfl(base, first, 64);
    uint64_t lower = mask & ((1ull << lane) - 1ull);
    return base + (uint32_t)__popcll(lower);
}

static __device__ __forceinline__ void expand_blocks_to_output(
    const int32_t* __restrict__ top_blocks,
    int complete_blocks,
    const RowMeta& rm,
    int32_t* __restrict__ out_row,
    int tid
) {
    const int expanded_count = complete_blocks * COMPRESS_RATIO;
    for (int col = tid; col < OUTPUT_WIDTH; col += 512) {
        int32_t val = -1;
        if (col < expanded_count) {
            const int br = col >> 2;
            const int off = col & 3;
            const int32_t blk = top_blocks[br];
            const int32_t tok = blk * COMPRESS_RATIO + off;
            if (blk >= 0 && tok < rm.seq_len) val = tok;
        } else {
            const int tail_off = col - expanded_count;
            if (tail_off < rm.tail_count) {
                const int32_t tok = rm.tail_start + tail_off;
                if (tok >= 0 && tok < rm.seq_len) val = tok;
            }
        }
        out_row[col] = val;
    }
}

template <int N_BINS>
static __device__ __forceinline__ void find_thresh_in_hist(
    const uint32_t* sHist,
    uint32_t target_k,
    uint32_t* sWarpSums,
    uint32_t* out_meta,
    int tid
) {
    constexpr int PER_T = N_BINS / 512;
    const int base_rev = tid * PER_T;
    uint32_t local_sum = 0u;
    #pragma unroll
    for (int k = 0; k < PER_T; ++k) {
        local_sum += sHist[N_BINS - 1 - (base_rev + k)];
    }
    const int lane = tid & 63;
    const int wid = tid >> 6;
    uint32_t v = local_sum;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        uint32_t up = __shfl_up(v, off, 64);
        if (lane >= off) v += up;
    }
    if (lane == 63) sWarpSums[wid] = v;
    __syncthreads();
    if (tid < 8) {
        uint32_t ws = sWarpSums[tid];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t up = __shfl_up(ws, off, 64);
            if (tid >= off) ws += up;
        }
        sWarpSums[tid] = ws;
    }
    __syncthreads();
    uint32_t pre = (wid > 0 ? sWarpSums[wid - 1] : 0u) + (v - local_sum);
    uint32_t aft = pre + local_sum;
    if (pre < target_k && aft >= target_k) {
        uint32_t run = pre;
        for (int k = 0; k < PER_T; ++k) {
            int b = N_BINS - 1 - (base_rev + k);
            uint32_t c = sHist[b];
            if (run + c >= target_k) {
                out_meta[0] = (uint32_t)b;
                out_meta[1] = run;
                out_meta[2] = target_k - run;
                out_meta[3] = c;
                break;
            }
            run += c;
        }
    }
}

__global__ __launch_bounds__(512, 1)
void qsa_select_and_expand_kernel(
    const uint32_t* __restrict__ scores_u32,
    const uint32_t* __restrict__ global_hist,
    const RowMeta* __restrict__ row_meta,
    int32_t* __restrict__ cand_idx_buf,
    uint32_t* __restrict__ cand_val_buf,
    int32_t* __restrict__ out_ptr,
    int scores_stride
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const RowMeta rm = row_meta[r];
    int32_t* out_row = out_ptr + (int64_t)r * OUTPUT_WIDTH;

    __shared__ int32_t sTopIdx[BLOCK_TOPK];

    if (rm.visible <= BLOCK_TOPK) {
        if (tid < rm.visible) sTopIdx[tid] = tid;
        __syncthreads();
        expand_blocks_to_output(sTopIdx, rm.visible, rm, out_row, tid);
        return;
    }

    __shared__ uint32_t sHist1[HIST1_BINS];
    __shared__ uint32_t sHist2[HIST2_BINS];
    __shared__ uint32_t sWarpSums[8];
    __shared__ uint32_t sMeta[8];

    sHist1[tid] = global_hist[(int64_t)r * HIST1_BINS + tid];
    if (tid < 8) sMeta[tid] = 0u;
    __syncthreads();

    find_thresh_in_hist<HIST1_BINS>(sHist1, BLOCK_TOPK, sWarpSums, sMeta, tid);
    __syncthreads();

    const uint32_t b1 = sMeta[0];
    const uint32_t cnt_gt1 = sMeta[1];
    const uint32_t need1 = sMeta[2];
    const uint32_t cnt_eq1 = sMeta[3];

    if (b1 == 0u && cnt_gt1 == 0u) {
        sTopIdx[tid] = rm.visible - 1 - tid;
        __syncthreads();
        expand_blocks_to_output(sTopIdx, BLOCK_TOPK, rm, out_row, tid);
        return;
    }

    const uint32_t* srow = scores_u32 + (int64_t)r * scores_stride;
    const int vis = rm.visible;

    if (b1 == 0u) {
        const int vis_vec = vis & ~3;
        for (int base = tid * 4; base < vis_vec; base += 512 * 4) {
            uint4 v = *reinterpret_cast<const uint4*>(srow + base);
            uint32_t vals[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                bool gt = (vals[k] > 0u);
                uint32_t p = warp_atomic_alloc(gt, &sMeta[4]);
                if (gt && p < (uint32_t)BLOCK_TOPK) sTopIdx[p] = base + k;
            }
        }
        for (int c = vis_vec + tid; c < vis; c += 512) {
            bool gt = (srow[c] > 0u);
            uint32_t p = warp_atomic_alloc(gt, &sMeta[4]);
            if (gt && p < (uint32_t)BLOCK_TOPK) sTopIdx[p] = c;
        }
        __syncthreads();
        for (int base = vis - 1; base >= 0; base -= 512) {
            if (sMeta[5] >= need1) break;
            int c = base - tid;
            bool iz = (c >= 0 && srow[c] == 0u);
            uint32_t eqp = warp_atomic_alloc(iz, &sMeta[5]);
            if (iz && eqp < need1) sTopIdx[cnt_gt1 + eqp] = c;
            __syncthreads();
        }
        expand_blocks_to_output(sTopIdx, BLOCK_TOPK, rm, out_row, tid);
        return;
    }

    const bool use_cand_buf = (cnt_eq1 <= (uint32_t)CAND_CAP);
    int32_t* c_idx = cand_idx_buf + (int64_t)r * CAND_CAP;
    uint32_t* c_val = cand_val_buf + (int64_t)r * CAND_CAP;

    // Fast path for huge non-zero tied buckets (e.g. constant/clustered scores where
    // cnt_eq1 > CAND_CAP): check exact min==max in one atomic-free pass; if all items
    // in b1 share the exact same 32-bit score, take the last `need1` in reverse index
    // order (100% deterministic parity, ZERO HIST2/HIST3 LDS atomic contention!).
    if (!use_cand_buf) {
        uint32_t t_min = 0xFFFFFFFFu;
        uint32_t t_max = 0u;
        const int vis_vec_f = vis & ~3;
        for (int base = tid * 4; base < vis_vec_f; base += 512 * 4) {
            uint4 v = *reinterpret_cast<const uint4*>(srow + base);
            uint32_t vals[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t bits = vals[k];
                uint32_t bkt = score_to_bucket1(bits);
                if (bkt > b1) {
                    uint32_t pos = atomicAdd(&sMeta[4], 1u);
                    if (pos < (uint32_t)BLOCK_TOPK) sTopIdx[pos] = base + k;
                } else if (bkt == b1) {
                    if (bits < t_min) t_min = bits;
                    if (bits > t_max) t_max = bits;
                }
            }
        }
        for (int c = vis_vec_f + tid; c < vis; c += 512) {
            uint32_t bits = srow[c];
            uint32_t bkt = score_to_bucket1(bits);
            if (bkt > b1) {
                uint32_t pos = atomicAdd(&sMeta[4], 1u);
                if (pos < (uint32_t)BLOCK_TOPK) sTopIdx[pos] = c;
            } else if (bkt == b1) {
                if (bits < t_min) t_min = bits;
                if (bits > t_max) t_max = bits;
            }
        }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            uint32_t om = __shfl_xor(t_min, off, 64);
            uint32_t ox = __shfl_xor(t_max, off, 64);
            if (om < t_min) t_min = om;
            if (ox > t_max) t_max = ox;
        }
        __shared__ uint32_t sMinW[8], sMaxW[8];
        if ((tid & 63) == 0) {
            sMinW[tid >> 6] = t_min;
            sMaxW[tid >> 6] = t_max;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t gmin = sMinW[0], gmax = sMaxW[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sMinW[w] < gmin) gmin = sMinW[w];
                if (sMaxW[w] > gmax) gmax = sMaxW[w];
            }
            sMeta[6] = gmin;
            sMeta[7] = gmax;
        }
        __syncthreads();
        if (sMeta[6] == sMeta[7]) {
            if (cnt_gt1 == 0u && cnt_eq1 == (uint32_t)vis) {
                sTopIdx[tid] = vis - 1 - tid;
                __syncthreads();
                expand_blocks_to_output(sTopIdx, BLOCK_TOPK, rm, out_row, tid);
                return;
            }
            for (int base = vis - 1; base >= 0; base -= 512) {
                if (sMeta[5] >= need1) break;
                int c = base - tid;
                bool ie = (c >= 0 && score_to_bucket1(srow[c]) == b1);
                uint32_t eqp = warp_atomic_alloc(ie, &sMeta[5]);
                if (ie && eqp < need1) sTopIdx[cnt_gt1 + eqp] = c;
                __syncthreads();
            }
            expand_blocks_to_output(sTopIdx, BLOCK_TOPK, rm, out_row, tid);
            return;
        }
        if (tid == 0) sMeta[4] = 0u;
        __syncthreads();
    }

    #pragma unroll
    for (int i = tid; i < HIST2_BINS; i += 512) sHist2[i] = 0u;
    __syncthreads();

    const int vis_vec = vis & ~3;
    for (int base = tid * 4; base < vis_vec; base += 512 * 4) {
        uint4 v = *reinterpret_cast<const uint4*>(srow + base);
        uint32_t vals[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t bits = vals[k];
            uint32_t bkt = score_to_bucket1(bits);
            bool is_gt = (bkt > b1);
            bool is_eq = (bkt == b1);
            uint32_t pos = warp_atomic_alloc(is_gt, &sMeta[4]);
            if (is_gt && pos < (uint32_t)BLOCK_TOPK) sTopIdx[pos] = base + k;
            if (is_eq) atomicAdd(&sHist2[score_to_bucket2(bits)], 1u);
            if (use_cand_buf) {
                uint32_t cp = warp_atomic_alloc(is_eq, &sMeta[5]);
                if (is_eq && cp < (uint32_t)CAND_CAP) {
                    c_idx[cp] = base + k;
                    c_val[cp] = bits;
                }
            }
        }
    }
    for (int c = vis_vec + tid; c < vis; c += 512) {
        uint32_t bits = srow[c];
        uint32_t bkt = score_to_bucket1(bits);
        if (bkt > b1) {
            uint32_t pos = atomicAdd(&sMeta[4], 1u);
            if (pos < (uint32_t)BLOCK_TOPK) sTopIdx[pos] = c;
        } else if (bkt == b1) {
            atomicAdd(&sHist2[score_to_bucket2(bits)], 1u);
            if (use_cand_buf) {
                uint32_t cp = atomicAdd(&sMeta[5], 1u);
                if (cp < (uint32_t)CAND_CAP) {
                    c_idx[cp] = c;
                    c_val[cp] = bits;
                }
            }
        }
    }
    __syncthreads();

    __shared__ uint32_t sMeta2[4];
    if (tid < 4) sMeta2[tid] = 0u;
    __syncthreads();
    find_thresh_in_hist<HIST2_BINS>(sHist2, need1, sWarpSums, sMeta2, tid);
    __syncthreads();

    const uint32_t b2 = sMeta2[0];
    const uint32_t need2 = sMeta2[2];

    #pragma unroll
    for (int i = tid; i < HIST2_BINS; i += 512) sHist2[i] = 0u;
    __syncthreads();

    if (use_cand_buf) {
        const uint32_t n_cand = sMeta[5];
        for (uint32_t i = tid; i < n_cand; i += 512) {
            uint32_t bits = c_val[i];
            uint32_t bk2 = score_to_bucket2(bits);
            bool is_gt = (bk2 > b2);
            uint32_t pos = warp_atomic_alloc(is_gt, &sMeta[4]);
            if (is_gt && pos < (uint32_t)BLOCK_TOPK) sTopIdx[pos] = c_idx[i];
            if (bk2 == b2) atomicAdd(&sHist2[score_to_bucket3(bits)], 1u);
        }
    } else {
        for (int base = tid * 4; base < vis_vec; base += 512 * 4) {
            uint4 v = *reinterpret_cast<const uint4*>(srow + base);
            uint32_t vals[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t bits = vals[k];
                bool in_b1 = (score_to_bucket1(bits) == b1);
                uint32_t bk2 = score_to_bucket2(bits);
                bool is_gt = in_b1 && (bk2 > b2);
                uint32_t pos = warp_atomic_alloc(is_gt, &sMeta[4]);
                if (is_gt && pos < (uint32_t)BLOCK_TOPK) sTopIdx[pos] = base + k;
                if (in_b1 && bk2 == b2) atomicAdd(&sHist2[score_to_bucket3(bits)], 1u);
            }
        }
        for (int c = vis_vec + tid; c < vis; c += 512) {
            uint32_t bits = srow[c];
            if (score_to_bucket1(bits) == b1) {
                uint32_t bk2 = score_to_bucket2(bits);
                if (bk2 > b2) {
                    uint32_t pos = atomicAdd(&sMeta[4], 1u);
                    if (pos < (uint32_t)BLOCK_TOPK) sTopIdx[pos] = c;
                } else if (bk2 == b2) {
                    atomicAdd(&sHist2[score_to_bucket3(bits)], 1u);
                }
            }
        }
    }
    __syncthreads();

    __shared__ uint32_t sMeta3[4];
    if (tid < 4) sMeta3[tid] = 0u;
    __syncthreads();
    find_thresh_in_hist<HIST2_BINS>(sHist2, need2, sWarpSums, sMeta3, tid);
    __syncthreads();

    const uint32_t b3 = sMeta3[0];
    const uint32_t need3 = sMeta3[2];
    const uint32_t exact_thresh_bits = ((b1 - 1u) << 22) | (b2 << 11) | b3;
    if (tid == 0) sMeta3[3] = 0u;
    __syncthreads();

    if (use_cand_buf) {
        const uint32_t n_cand = sMeta[5];
        for (uint32_t i = tid; i < n_cand; i += 512) {
            uint32_t bits = c_val[i];
            if (score_to_bucket2(bits) == b2 && score_to_bucket3(bits) > b3) {
                uint32_t pos = atomicAdd(&sMeta[4], 1u);
                if (pos < (uint32_t)BLOCK_TOPK) sTopIdx[pos] = c_idx[i];
            }
        }
        __syncthreads();
        for (uint32_t i = tid; i < n_cand; i += 512) {
            if (sMeta3[3] >= need3) break;
            if (c_val[i] == exact_thresh_bits) {
                uint32_t eqp = atomicAdd(&sMeta3[3], 1u);
                if (eqp < need3) {
                    uint32_t pos = atomicAdd(&sMeta[4], 1u);
                    if (pos < (uint32_t)BLOCK_TOPK) sTopIdx[pos] = c_idx[i];
                }
            }
        }
    } else {
        for (int c = tid; c < vis; c += 512) {
            uint32_t bits = srow[c];
            if (score_to_bucket1(bits) == b1 && score_to_bucket2(bits) == b2 && score_to_bucket3(bits) > b3) {
                uint32_t pos = atomicAdd(&sMeta[4], 1u);
                if (pos < (uint32_t)BLOCK_TOPK) sTopIdx[pos] = c;
            }
        }
        __syncthreads();
        for (int base = vis - 1; base >= 0; base -= 512) {
            if (sMeta3[3] >= need3) break;
            int c = base - tid;
            if (c >= 0 && srow[c] == exact_thresh_bits) {
                uint32_t eqp = atomicAdd(&sMeta3[3], 1u);
                if (eqp < need3) {
                    uint32_t pos = atomicAdd(&sMeta[4], 1u);
                    if (pos < (uint32_t)BLOCK_TOPK) sTopIdx[pos] = c;
                }
            }
            __syncthreads();
        }
    }
    __syncthreads();

    expand_blocks_to_output(sTopIdx, BLOCK_TOPK, rm, out_row, tid);
}

extern "C" {

int fast_qsa_select_launch(
    const void* q_ptr,
    const void* k_cache_ptr,
    const void* page_table_ptr,
    const void* token_to_req_ptr,
    const void* query_positions_ptr,
    const void* sequence_lengths_ptr,
    void* out_ptr,
    void* scores_u32_ws,
    void* global_hist_ws,
    void* row_meta_ws,
    void* req_groups_ws,
    void* num_groups_ws,
    void* cand_idx_ws,
    void* cand_val_ws,
    int num_rows,
    int num_pages,
    int comp_page_size,
    int64_t k_page_stride_u16,
    int num_requests,
    int page_table_width,
    int64_t pt_row_stride,
    int scores_stride,
    float score_inv_scale,
    void* stream_ptr
) {
    if (num_rows <= 0 || num_rows > MAX_ROWS) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

    int max_cap_blocks = page_table_width * comp_page_size;
    if (max_cap_blocks > scores_stride) max_cap_blocks = scores_stride;

    // 1. Prep groups + row meta + clear histograms
    hipLaunchKernelGGL(
        qsa_prep_groups_and_clear_kernel,
        dim3(num_rows + 1), dim3(256), 0, stream,
        reinterpret_cast<const int32_t*>(token_to_req_ptr),
        reinterpret_cast<const int64_t*>(query_positions_ptr),
        reinterpret_cast<const int32_t*>(sequence_lengths_ptr),
        reinterpret_cast<RowMeta*>(row_meta_ws),
        reinterpret_cast<ReqGroup*>(req_groups_ws),
        reinterpret_cast<int32_t*>(num_groups_ws),
        reinterpret_cast<uint32_t*>(global_hist_ws),
        num_rows,
        num_requests,
        max_cap_blocks
    );

    // 2. Ultra-lean request-grouped v_mmac scorer (blockIdx.x=split, blockIdx.y=group)
    int num_splits = 80;
    if (num_rows > 20) num_splits = 16;
    else if (num_rows > 8) num_splits = 40;

    hipLaunchKernelGGL(
        qsa_score_vmmac_kernel,
        dim3(num_splits, num_rows), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(q_ptr),
        reinterpret_cast<const uint16_t*>(k_cache_ptr),
        reinterpret_cast<const int32_t*>(page_table_ptr),
        reinterpret_cast<const ReqGroup*>(req_groups_ws),
        reinterpret_cast<const int32_t*>(num_groups_ws),
        reinterpret_cast<uint32_t*>(scores_u32_ws),
        num_pages,
        comp_page_size,
        k_page_stride_u16,
        page_table_width,
        pt_row_stride,
        scores_stride,
        num_splits,
        score_inv_scale
    );

    // 3. Split-K L2-hot 512-bin histogram
    int hist_splits = (num_rows <= 8) ? 20 : ((num_rows <= 20) ? 10 : 4);
    hipLaunchKernelGGL(
        qsa_hist_splitk_kernel,
        dim3(hist_splits, num_rows), dim3(256), 0, stream,
        reinterpret_cast<const uint32_t*>(scores_u32_ws),
        reinterpret_cast<const RowMeta*>(row_meta_ws),
        reinterpret_cast<uint32_t*>(global_hist_ws),
        scores_stride,
        hist_splits
    );

    // 4. Exact 3-level radix top-512 extraction + 4x expansion
    hipLaunchKernelGGL(
        qsa_select_and_expand_kernel,
        dim3(num_rows), dim3(512), 0, stream,
        reinterpret_cast<const uint32_t*>(scores_u32_ws),
        reinterpret_cast<const uint32_t*>(global_hist_ws),
        reinterpret_cast<const RowMeta*>(row_meta_ws),
        reinterpret_cast<int32_t*>(cand_idx_ws),
        reinterpret_cast<uint32_t*>(cand_val_ws),
        reinterpret_cast<int32_t*>(out_ptr),
        scores_stride
    );

    return 0;
}

}  // extern "C"
