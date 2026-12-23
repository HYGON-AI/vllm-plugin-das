// SPDX-License-Identifier: Apache-2.0
// Pure-HIP Non-Temporal float4 Fused GDN MTP Decode:
//   Stage 1: Q/K causal_conv1d_update + SiLU + L2Norm*scale
//   Stage 2: V causal_conv1d_update + SSM recurrence (non-temporal float4 SSM state load/store
//            to bypass L1/L2 and prevent 105-168 MB FP32 SSM state from thrashing gfx936 8 MB L2)
//   Stage 3: In-place L2-hot RMSNormGated

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int kDimK = 128;
constexpr int kDimV = 128;
constexpr int kConvWidth = 4;
constexpr int kMaxMtpTokens = 8;
constexpr int kMaxKeepState = 8;
constexpr int kDtBiasFloat32 = 0;
constexpr int kDtBiasBFloat16 = 1;
constexpr int kDtBiasFloat16 = 2;

struct alignas(8) bf16x4 {
    uint16_t v[4];
};

struct ConvSsmMtpStrides {
    int64_t raw_qkv_row;
    int64_t conv_slot;
    int64_t conv_dim;
    int64_t conv_tok;
    int64_t conv_w_dim;
    int64_t conv_w_width;
    int64_t a_row;
    int64_t b_row;
    int64_t gate_row;
    int64_t ssm_slot;
};

__device__ __forceinline__ float bf16_bits_to_float(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t float_to_bf16_bits_rne(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float fp16_bits_to_float(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float exact_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float subwave32_reduce_sum(float val) {
    val += __shfl_down(val, 16, 32);
    val += __shfl_down(val, 8, 32);
    val += __shfl_down(val, 4, 32);
    val += __shfl_down(val, 2, 32);
    val += __shfl_down(val, 1, 32);
    return val;
}

__device__ __forceinline__ float subwave32_allreduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ float wave64_allreduce_sum(float val) {
    val += __shfl_xor(val, 32, 64);
    val += __shfl_xor(val, 16, 64);
    val += __shfl_xor(val, 8, 64);
    val += __shfl_xor(val, 4, 64);
    val += __shfl_xor(val, 2, 64);
    val += __shfl_xor(val, 1, 64);
    return val;
}

using floatx4 = float __attribute__((ext_vector_type(4)));

template <typename StateT>
__device__ __forceinline__ float4 load_state4(const StateT* ptr);

template <>
__device__ __forceinline__ float4 load_state4<float>(const float* ptr) {
    floatx4 v = __builtin_nontemporal_load(reinterpret_cast<const floatx4*>(ptr));
    return make_float4(v[0], v[1], v[2], v[3]);
}

template <>
__device__ __forceinline__ float4 load_state4<uint16_t>(const uint16_t* ptr) {
    bf16x4 raw = *reinterpret_cast<const bf16x4*>(ptr);
    return make_float4(
        bf16_bits_to_float(raw.v[0]),
        bf16_bits_to_float(raw.v[1]),
        bf16_bits_to_float(raw.v[2]),
        bf16_bits_to_float(raw.v[3]));
}

template <typename StateT>
__device__ __forceinline__ void store_state4(StateT* ptr, float4 val);

template <>
__device__ __forceinline__ void store_state4<float>(float* ptr, float4 val) {
    floatx4 v = {val.x, val.y, val.z, val.w};
    __builtin_nontemporal_store(v, reinterpret_cast<floatx4*>(ptr));
}

template <>
__device__ __forceinline__ void store_state4<uint16_t>(uint16_t* ptr, float4 val) {
    bf16x4 raw;
    raw.v[0] = float_to_bf16_bits_rne(val.x);
    raw.v[1] = float_to_bf16_bits_rne(val.y);
    raw.v[2] = float_to_bf16_bits_rne(val.z);
    raw.v[3] = float_to_bf16_bits_rne(val.w);
    *reinterpret_cast<bf16x4*>(ptr) = raw;
}

__device__ __forceinline__ float load_dt_bias(const void* dt_bias, int head, int dt_bias_type) {
    if (dt_bias_type == kDtBiasBFloat16) {
        return bf16_bits_to_float(static_cast<const uint16_t*>(dt_bias)[head]);
    }
    if (dt_bias_type == kDtBiasFloat16) {
        return fp16_bits_to_float(static_cast<const uint16_t*>(dt_bias)[head]);
    }
    return static_cast<const float*>(dt_bias)[head];
}

template <bool HAS_BIAS, bool APPLY_SILU>
__launch_bounds__(128, 8)
__global__ void gdn_mtp_conv1d_qk_prep_kernel(
    const uint16_t* __restrict__ raw_qkv,
    uint16_t* __restrict__ conv_state,
    const uint16_t* __restrict__ conv_weight,
    const uint16_t* __restrict__ conv_bias,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ num_accepted_tokens,
    float* __restrict__ ws_q_norm,
    float* __restrict__ ws_k_norm,
    int HK,
    int state_indices_width,
    int conv_state_len,
    int max_query_len,
    float scale,
    ConvSsmMtpStrides strides) {
    const int head_slot = blockIdx.x;
    const int req = blockIdx.y;
    const int c_local = threadIdx.x;
    const int wave_id = c_local >> 6;
    const int lane = c_local & 63;

    const int is_k = (head_slot >= HK) ? 1 : 0;
    const int hk = is_k ? (head_slot - HK) : head_slot;
    const int ch = head_slot * kDimK + c_local;

    const int conv_slot = state_indices[req * state_indices_width];
    const int bos = cu_seqlens[req];
    const int eos = cu_seqlens[req + 1];
    const int num_tokens = eos - bos;
    if (conv_slot <= 0 || num_tokens <= 0 || num_tokens > kMaxMtpTokens) {
        return;
    }

    const int accepted = num_accepted_tokens[req];
    const int tok_off = (accepted > 0) ? (accepted - 1) : 0;

    const int eff_state_len = conv_state_len - (max_query_len - num_tokens);
    const int keep_len = eff_state_len - num_tokens;

    uint16_t* cs_base = conv_state
        + static_cast<int64_t>(conv_slot) * strides.conv_slot
        + static_cast<int64_t>(ch) * strides.conv_dim;

    float col0 = bf16_bits_to_float(cs_base[(tok_off + 0) * strides.conv_tok]);
    float col1 = bf16_bits_to_float(cs_base[(tok_off + 1) * strides.conv_tok]);
    float col2 = bf16_bits_to_float(cs_base[(tok_off + 2) * strides.conv_tok]);

    uint16_t keep_bits[kMaxKeepState];
    #pragma unroll
    for (int i = 0; i < kMaxKeepState; ++i) {
        if (i < keep_len) {
            keep_bits[i] = cs_base[(tok_off + 1 + i) * strides.conv_tok];
        }
    }

    uint16_t x_bits[kMaxMtpTokens];
    for (int t = 0; t < num_tokens; ++t) {
        x_bits[t] = raw_qkv[static_cast<int64_t>(bos + t) * strides.raw_qkv_row + ch];
    }

    for (int i = 0; i < keep_len && i < kMaxKeepState; ++i) {
        cs_base[static_cast<int64_t>(i) * strides.conv_tok] = keep_bits[i];
    }
    for (int t = 0; t < num_tokens; ++t) {
        const int dst_idx = keep_len + t;
        if (dst_idx >= 0 && dst_idx < eff_state_len) {
            cs_base[static_cast<int64_t>(dst_idx) * strides.conv_tok] = x_bits[t];
        }
    }

    const int64_t w_base = static_cast<int64_t>(ch) * strides.conv_w_dim;
    const float w0 = bf16_bits_to_float(conv_weight[w_base + 0 * strides.conv_w_width]);
    const float w1 = bf16_bits_to_float(conv_weight[w_base + 1 * strides.conv_w_width]);
    const float w2 = bf16_bits_to_float(conv_weight[w_base + 2 * strides.conv_w_width]);
    const float w3 = bf16_bits_to_float(conv_weight[w_base + 3 * strides.conv_w_width]);
    const float bias_val = HAS_BIAS ? bf16_bits_to_float(conv_bias[ch]) : 0.0f;

    __shared__ float s_wave_sq[2];
    const float out_scale = is_k ? 1.0f : scale;
    float* dst_base = is_k ? ws_k_norm : ws_q_norm;

    for (int t = 0; t < num_tokens; ++t) {
        const float xt = bf16_bits_to_float(x_bits[t]);
        float acc = bias_val + col0 * w0 + col1 * w1 + col2 * w2 + xt * w3;
        col0 = col1;
        col1 = col2;
        col2 = xt;
        if constexpr (APPLY_SILU) {
            acc = exact_silu(acc);
        }
        const float y = bf16_bits_to_float(float_to_bf16_bits_rne(acc));
        float wsq = wave64_allreduce_sum(y * y);
        if (lane == 0) {
            s_wave_sq[wave_id] = wsq;
        }
        __syncthreads();
        const float total_sq = s_wave_sq[0] + s_wave_sq[1];
        const float norm_v = y * rsqrtf(total_sq + 1.0e-6f) * out_scale;
        dst_base[(static_cast<int64_t>(bos + t) * HK + hk) * kDimK + c_local] = norm_v;
        __syncthreads();
    }
}

// DFlash3 uses four destination pointers. DSpine2 commits in place and
// resolves a crossed prefix page through its persistent per-layer table.
// Never carry these pointers across steps.
struct ReplayRow {
    float* src;
    float* dst[4];
};

struct ReplayUpdate {
    float k[128];
    float delta[128];
    float decay;
    float padding[3];
};

static_assert(sizeof(ReplayRow) == 5 * sizeof(int64_t));
static_assert(sizeof(ReplayUpdate) == 260 * sizeof(float));

template <typename StateT, int ValueHeadsPerKeyHead, bool HAS_BIAS, bool APPLY_SILU,
          int LogWidth = 0>
__launch_bounds__(256, 4)
__global__ void gdn_mtp_conv1d_v_ssm_v32_nt_kernel(
    const uint16_t* __restrict__ raw_qkv,
    uint16_t* __restrict__ conv_state,
    const uint16_t* __restrict__ conv_weight,
    const uint16_t* __restrict__ conv_bias,
    const float* __restrict__ ws_q_norm,
    const float* __restrict__ ws_k_norm,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const float* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ num_accepted_tokens,
    StateT* __restrict__ ssm_state,
    uint16_t* __restrict__ out,
    int HK,
    int HV,
    int state_indices_width,
    int conv_state_len,
    int max_query_len,
    int dt_bias_type,
    ConvSsmMtpStrides strides,
    ReplayRow* rows,
    ReplayUpdate* history) {
    constexpr int kChunkV = 32;
    constexpr int kRowsPerSubWarp = 4;

    constexpr bool REPLAY = LogWidth != 0;
    const int v_tile = blockIdx.x;
    const int value_head = blockIdx.y;
    const int req = blockIdx.z;
    const int v_tile_base = v_tile * kChunkV;

    const int tid = threadIdx.x;
    const int sub_warp = tid >> 5;
    const int sub_lane = tid & 31;

    const int bos = cu_seqlens[req];
    const int eos = cu_seqlens[req + 1];
    const int num_tokens = eos - bos;
    if (num_tokens <= 0) {
        return;
    }

    const int accepted = num_accepted_tokens[req];
    const int source_slot =
        (accepted > 0 && accepted <= state_indices_width)
            ? state_indices[req * state_indices_width + accepted - 1]
            : 0;
    const int conv_slot = state_indices[req * state_indices_width];

    if (source_slot <= 0 || conv_slot <= 0 || num_tokens > (REPLAY ? LogWidth : kMaxMtpTokens)) {
        if (sub_warp < num_tokens) {
            const int token = bos + sub_warp;
            const int64_t out_offset =
                (static_cast<int64_t>(token) * HV + value_head) * kDimV + v_tile_base + sub_lane;
            out[out_offset] = 0;
        }
        return;
    }

    const int key_head = value_head / ValueHeadsPerKeyHead;
    const bool record = REPLAY && (LogWidth == 8 || num_tokens == 4);
    if constexpr (REPLAY) {
        if (record && value_head == 0 && v_tile == 0 && tid == 0) {
            rows[req].src = ssm_state + int64_t(source_slot) * strides.ssm_slot;
            if constexpr (LogWidth == 4) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int slot = state_indices[req * 4 + t];
                    rows[req].dst[t] = slot > 0
                        ? ssm_state + int64_t(slot) * strides.ssm_slot : nullptr;
                }
            }
        }
    }

    __shared__ float shared_q[REPLAY ? LogWidth : kMaxMtpTokens][kDimK];
    __shared__ float shared_k[REPLAY ? LogWidth : kMaxMtpTokens][kDimK];
    __shared__ uint16_t shared_v[REPLAY ? LogWidth : kMaxMtpTokens][kChunkV];
    __shared__ float shared_decay[REPLAY ? LogWidth : kMaxMtpTokens];
    __shared__ float shared_beta[REPLAY ? LogWidth : kMaxMtpTokens];

    if (sub_warp < num_tokens) {
        const int t = sub_warp;
        const int token = bos + t;
        const int k_base = sub_lane * 4;
        const int64_t qk_off = (static_cast<int64_t>(token) * HK + key_head) * kDimK + k_base;
        *reinterpret_cast<float4*>(&shared_q[t][k_base]) =
            *reinterpret_cast<const float4*>(ws_q_norm + qk_off);
        *reinterpret_cast<float4*>(&shared_k[t][k_base]) =
            *reinterpret_cast<const float4*>(ws_k_norm + qk_off);

        if (sub_lane == 0) {
            const float a_val = bf16_bits_to_float(a[static_cast<int64_t>(token) * strides.a_row + value_head]);
            const float b_val = bf16_bits_to_float(b[static_cast<int64_t>(token) * strides.b_row + value_head]);
            const float g = -__expf(a_log[value_head]) *
                            fast_softplus(a_val + load_dt_bias(dt_bias, value_head, dt_bias_type));
            shared_decay[t] = __expf(g);
            shared_beta[t] = fast_sigmoid(b_val);
        }
    }

    const int v_conv_subwarp = (num_tokens < 8) ? 7 : 0;
    if (sub_warp == v_conv_subwarp) {
        const int ch = 2 * HK * kDimK + value_head * kDimV + v_tile_base + sub_lane;
        const int tok_off = (accepted > 0) ? (accepted - 1) : 0;
        const int eff_state_len = conv_state_len - (max_query_len - num_tokens);
        const int keep_len = eff_state_len - num_tokens;

        uint16_t* cs_base = conv_state
            + static_cast<int64_t>(conv_slot) * strides.conv_slot
            + static_cast<int64_t>(ch) * strides.conv_dim;

        float col0 = bf16_bits_to_float(cs_base[(tok_off + 0) * strides.conv_tok]);
        float col1 = bf16_bits_to_float(cs_base[(tok_off + 1) * strides.conv_tok]);
        float col2 = bf16_bits_to_float(cs_base[(tok_off + 2) * strides.conv_tok]);

        uint16_t keep_bits[kMaxKeepState];
        #pragma unroll
        for (int i = 0; i < kMaxKeepState; ++i) {
            if (i < keep_len) {
                keep_bits[i] = cs_base[(tok_off + 1 + i) * strides.conv_tok];
            }
        }

        uint16_t x_bits[REPLAY ? LogWidth : kMaxMtpTokens];
        for (int t = 0; t < num_tokens; ++t) {
            x_bits[t] = raw_qkv[static_cast<int64_t>(bos + t) * strides.raw_qkv_row + ch];
        }

        for (int i = 0; i < keep_len && i < kMaxKeepState; ++i) {
            cs_base[static_cast<int64_t>(i) * strides.conv_tok] = keep_bits[i];
        }
        for (int t = 0; t < num_tokens; ++t) {
            const int dst_idx = keep_len + t;
            if (dst_idx >= 0 && dst_idx < eff_state_len) {
                cs_base[static_cast<int64_t>(dst_idx) * strides.conv_tok] = x_bits[t];
            }
        }

        const int64_t w_base = static_cast<int64_t>(ch) * strides.conv_w_dim;
        const float w0 = bf16_bits_to_float(conv_weight[w_base + 0 * strides.conv_w_width]);
        const float w1 = bf16_bits_to_float(conv_weight[w_base + 1 * strides.conv_w_width]);
        const float w2 = bf16_bits_to_float(conv_weight[w_base + 2 * strides.conv_w_width]);
        const float w3 = bf16_bits_to_float(conv_weight[w_base + 3 * strides.conv_w_width]);
        const float bias_val = HAS_BIAS ? bf16_bits_to_float(conv_bias[ch]) : 0.0f;

        for (int t = 0; t < num_tokens; ++t) {
            const float xt = bf16_bits_to_float(x_bits[t]);
            float acc = bias_val + col0 * w0 + col1 * w1 + col2 * w2 + xt * w3;
            col0 = col1;
            col1 = col2;
            col2 = xt;
            if constexpr (APPLY_SILU) {
                acc = exact_silu(acc);
            }
            shared_v[t][sub_lane] = float_to_bf16_bits_rne(acc);
        }
    }
    __syncthreads();

    const int k_base = sub_lane * 4;
    const int v_local_base = sub_warp * kRowsPerSubWarp;
    const int v_base = v_tile_base + v_local_base;
    const StateT* source_state =
        ssm_state + static_cast<int64_t>(source_slot) * strides.ssm_slot +
        static_cast<int64_t>(value_head) * (kDimV * kDimK);

    float4 h[kRowsPerSubWarp];
    #pragma unroll
    for (int r = 0; r < kRowsPerSubWarp; ++r) {
        h[r] = load_state4<StateT>(source_state + static_cast<int64_t>(v_base + r) * kDimK + k_base);
    }

    #pragma unroll
    for (int t = 0; t < (REPLAY ? LogWidth : num_tokens); ++t) {
        if (REPLAY && t >= num_tokens) break;
        const float4 q4 = *reinterpret_cast<const float4*>(&shared_q[t][k_base]);
        const float4 k4 = *reinterpret_cast<const float4*>(&shared_k[t][k_base]);
        const float decay = shared_decay[t];
        const float beta = shared_beta[t];

        const int dest_slot = state_indices[req * state_indices_width + t];
        StateT* dest_state = (dest_slot > 0)
            ? (ssm_state + static_cast<int64_t>(dest_slot) * strides.ssm_slot +
               static_cast<int64_t>(value_head) * (kDimV * kDimK))
            : nullptr;

        float deltas[kRowsPerSubWarp];
        float dot_hk[kRowsPerSubWarp];
        #pragma unroll
        for (int r = 0; r < kRowsPerSubWarp; ++r) {
            h[r].x *= decay;
            h[r].y *= decay;
            h[r].z *= decay;
            h[r].w *= decay;
            float d = (h[r].x * k4.x + h[r].z * k4.z) + (h[r].y * k4.y + h[r].w * k4.w);
            dot_hk[r] = subwave32_allreduce_sum(d);
        }

        #pragma unroll
        for (int r = 0; r < kRowsPerSubWarp; ++r) {
            const float v_val = bf16_bits_to_float(shared_v[t][v_local_base + r]);
            const float delta = (v_val - dot_hk[r]) * beta;
            if constexpr (REPLAY) deltas[r] = delta;
            h[r].x += delta * k4.x;
            h[r].y += delta * k4.y;
            h[r].z += delta * k4.z;
            h[r].w += delta * k4.w;
        }

        if (record) {
            ReplayUpdate& u = history[(req * LogWidth + t) * HV + value_head];
            if (v_tile == 0 && sub_warp == 0) {
                *reinterpret_cast<float4*>(u.k + k_base) = k4;
                if (sub_lane == 0) u.decay = decay;
            }
            if (sub_lane == 0) {
                *reinterpret_cast<float4*>(u.delta + v_base) =
                    make_float4(deltas[0], deltas[1], deltas[2], deltas[3]);
            }
        } else if (dest_state != nullptr) {
            #pragma unroll
            for (int r = 0; r < kRowsPerSubWarp; ++r) {
                store_state4<StateT>(dest_state + static_cast<int64_t>(v_base + r) * kDimK + k_base, h[r]);
            }
        }

        bf16x4 out4;
        #pragma unroll
        for (int r = 0; r < kRowsPerSubWarp; ++r) {
            float dq = (h[r].x * q4.x + h[r].z * q4.z) + (h[r].y * q4.y + h[r].w * q4.w);
            dq = subwave32_reduce_sum(dq);
            out4.v[r] = float_to_bf16_bits_rne(dq);
        }
        if (sub_lane == 0) {
            const int64_t out_off =
                (static_cast<int64_t>(bos + t) * HV + value_head) * kDimV + v_base;
            *reinterpret_cast<bf16x4*>(out + out_off) = out4;
        }
    }
}

template <bool SigmoidGate>
__launch_bounds__(256, 4)
__global__ void gdn_mtp_rmsnorm_gated_inplace_kernel(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ output_gate,
    const void* __restrict__ norm_weight,
    int total_rows,
    int HV,
    int64_t gate_row_stride,
    bool norm_weight_is_bf16,
    float norm_eps) {
    const int tid = threadIdx.x;
    const int sub_warp = tid >> 5;
    const int sub_lane = tid & 31;
    const int row = blockIdx.x * 8 + sub_warp;
    if (row >= total_rows) {
        return;
    }

    const int token = row / HV;
    const int hv = row % HV;
    const int v_off = sub_lane * 4;
    const int64_t out_base = static_cast<int64_t>(row) * kDimV + v_off;

    const bf16x4 y_raw = *reinterpret_cast<const bf16x4*>(out + out_base);
    float yv[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        yv[i] = bf16_bits_to_float(y_raw.v[i]);
        sum_sq += yv[i] * yv[i];
    }
    sum_sq = subwave32_allreduce_sum(sum_sq);

    if (sum_sq == 0.0f) {
        bf16x4 z = {{0, 0, 0, 0}};
        *reinterpret_cast<bf16x4*>(out + out_base) = z;
        return;
    }

    const float rstd = rsqrtf(sum_sq * (1.0f / static_cast<float>(kDimV)) + norm_eps);
    const int64_t gate_base =
        static_cast<int64_t>(token) * gate_row_stride + static_cast<int64_t>(hv) * kDimV + v_off;
    const bf16x4 g_raw = *reinterpret_cast<const bf16x4*>(output_gate + gate_base);

    bf16x4 out_pack;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g_in = bf16_bits_to_float(g_raw.v[i]);
        const float gate = SigmoidGate ? fast_sigmoid(g_in) : exact_silu(g_in);
        const float nw = norm_weight_is_bf16
            ? bf16_bits_to_float(static_cast<const uint16_t*>(norm_weight)[v_off + i])
            : static_cast<const float*>(norm_weight)[v_off + i];
        out_pack.v[i] = float_to_bf16_bits_rne(yv[i] * rstd * nw * gate);
    }
    *reinterpret_cast<bf16x4*>(out + out_base) = out_pack;
}

// Restore exactly the accepted state and, when required, the state at
// the prefix boundary which Core is about to publish. One grid for all layers.
template<int Width>
__global__ void replay_accepted(
    const ReplayRow* rows, const ReplayUpdate* history, const int* sampled,
    const int64_t* mapping, const int* computed, int capacity, int block_size,
    const int64_t* tables, int table_stride) {
    const int req = blockIdx.y;
    const int row = blockIdx.z * capacity + req;
    const ReplayRow& pages = rows[row];
    if (pages.src == nullptr) return;
    const int count = sampled[req];
    const int slot = mapping[req];
    if (slot < 0 || count < 1 || count > Width) return;
    const int boundary = count - 1 - computed[slot] % block_size;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = i / (128 * 32);
    const int v = (i / 32) % 128;
    const int k = (i % 32) * 4;
    float4 h = load_state4(pages.src + i * 4);
    #pragma unroll
    for (int t = 0; t < Width; ++t) {
        if (t >= count) return;
        const ReplayUpdate& u = history[(row * Width + t) * 32 + head];
        const float4 key = *reinterpret_cast<const float4*>(u.k + k);
        const float delta = u.delta[v];
        h.x *= u.decay; h.x += delta * key.x;
        h.y *= u.decay; h.y += delta * key.y;
        h.z *= u.decay; h.z += delta * key.z;
        h.w *= u.decay; h.w += delta * key.w;
        if constexpr (Width == 8) {
            // The active page is the last scheduled page, which can be
            // different from the accepted prefix checkpoint.
            if (t == boundary) {
                const int col = computed[slot] / block_size - 1;
                if (col >= 0 && col < table_stride) {
                    const int64_t* layer = tables + blockIdx.z * 3;
                    const int page = reinterpret_cast<const int*>(layer[0])[slot * table_stride + col];
                    if (page > 0) {
                        float* dst = reinterpret_cast<float*>(layer[1]) + page * layer[2];
                        if (dst != pages.src) store_state4(dst + i * 4, h);
                    }
                }
            }
            if (t == count - 1) store_state4(pages.src + i * 4, h);
        } else if ((t == count - 1 || t == boundary) && pages.dst[t]) {
            store_state4(pages.dst[t] + i * 4, h);
        }
    }
}

}  // namespace

extern "C" int gdn_replay7_commit(
    ReplayRow* rows, ReplayUpdate* history, const int* sampled, const int64_t* mapping,
    const int* computed, const int64_t* tables, int table_stride,
    int capacity, int layers, int requests, int block_size, hipStream_t stream) {
    if (!tables || table_stride <= 0 || requests <= 0 || requests > capacity ||
        layers <= 0 || block_size < 8) return -1;
    hipLaunchKernelGGL((replay_accepted<8>), dim3(512, requests, layers), dim3(256),
                       0, stream, rows, history, sampled, mapping, computed,
                       capacity, block_size, tables, table_stride);
    return hipGetLastError();
}

extern "C" int gdn_replay_commit(
    ReplayRow* rows, ReplayUpdate* history, const int* sampled, const int64_t* mapping,
    const int* computed, int capacity, int layers, int requests, int block_size,
    hipStream_t stream) {
    if (requests <= 0 || requests > capacity || block_size <= 0) return -1;
    hipLaunchKernelGGL((replay_accepted<4>), dim3(512, requests, layers), dim3(256),
                       0, stream, rows, history, sampled, mapping, computed, capacity, block_size, nullptr, 0);
    return hipGetLastError();
}

extern "C" int gdn_conv_ssm_mtp_nt_launch_v2(
    const void* raw_qkv_ptr,
    void* conv_state_ptr,
    const void* conv_weight_ptr,
    const void* conv_bias_ptr,
    const void* a_ptr,
    const void* b_ptr,
    const void* a_log_ptr,
    const void* dt_bias_ptr,
    const void* state_indices_ptr,
    const void* cu_seqlens_ptr,
    const void* num_accepted_ptr,
    void* ssm_state_ptr,
    const void* output_gate_ptr,
    const void* norm_weight_ptr,
    void* ws_q_norm_ptr,
    void* ws_k_norm_ptr,
    void* out_ptr,
    int num_requests,
    int L,
    int HK,
    int HV,
    int sidx_w,
    int conv_state_len,
    int mql,
    int has_bias,
    int apply_silu,
    int ssm_is_fp32,
    int dt_bias_type,
    int nw_is_bf16,
    int use_sigmoid,
    float scale,
    float norm_eps,
    int64_t raw_qkv_row,
    int64_t conv_slot,
    int64_t conv_dim,
    int64_t conv_tok,
    int64_t conv_w_dim,
    int64_t conv_w_width,
    int64_t a_row,
    int64_t b_row,
    int64_t gate_row,
    int64_t ssm_slot,
    void* stream_ptr, ReplayRow* rows, ReplayUpdate* history) {
    if (num_requests <= 0 || L <= 0) return 0;
    if (rows) {
        if (!history || HV != 32 || HK != 16 || (mql != 4 && mql != 8) || !ssm_is_fp32 ||
            sidx_w != mql || has_bias || !apply_silu) return -2;
    }
    const int ratio = HV / HK;
    if (ratio != 1 && ratio != 2 && ratio != 3 && ratio != 4 && ratio != 8) return -1;

    const ConvSsmMtpStrides strides{
        raw_qkv_row, conv_slot, conv_dim, conv_tok,
        conv_w_dim, conv_w_width, a_row, b_row, gate_row, ssm_slot,
    };

    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint16_t* qkv_p = reinterpret_cast<const uint16_t*>(raw_qkv_ptr);
    uint16_t* cs_p = reinterpret_cast<uint16_t*>(conv_state_ptr);
    const uint16_t* cw_p = reinterpret_cast<const uint16_t*>(conv_weight_ptr);
    const uint16_t* bias_p = reinterpret_cast<const uint16_t*>(conv_bias_ptr);
    const uint16_t* a_p = reinterpret_cast<const uint16_t*>(a_ptr);
    const uint16_t* b_p = reinterpret_cast<const uint16_t*>(b_ptr);
    const float* alog_p = reinterpret_cast<const float*>(a_log_ptr);
    const int32_t* sidx_p = reinterpret_cast<const int32_t*>(state_indices_ptr);
    const int32_t* cu_p = reinterpret_cast<const int32_t*>(cu_seqlens_ptr);
    const int32_t* acc_p = reinterpret_cast<const int32_t*>(num_accepted_ptr);
    const uint16_t* gate_p = reinterpret_cast<const uint16_t*>(output_gate_ptr);
    float* wsq_p = reinterpret_cast<float*>(ws_q_norm_ptr);
    float* wsk_p = reinterpret_cast<float*>(ws_k_norm_ptr);
    uint16_t* out_p = reinterpret_cast<uint16_t*>(out_ptr);

    dim3 qk_grid(2 * HK, num_requests);
    dim3 qk_block(128);
    if (has_bias && apply_silu) {
        hipLaunchKernelGGL((gdn_mtp_conv1d_qk_prep_kernel<true, true>), qk_grid, qk_block, 0, stream,
            qkv_p, cs_p, cw_p, bias_p, sidx_p, cu_p, acc_p, wsq_p, wsk_p,
            HK, sidx_w, conv_state_len, mql, scale, strides);
    } else if (!has_bias && apply_silu) {
        hipLaunchKernelGGL((gdn_mtp_conv1d_qk_prep_kernel<false, true>), qk_grid, qk_block, 0, stream,
            qkv_p, cs_p, cw_p, bias_p, sidx_p, cu_p, acc_p, wsq_p, wsk_p,
            HK, sidx_w, conv_state_len, mql, scale, strides);
    } else if (has_bias && !apply_silu) {
        hipLaunchKernelGGL((gdn_mtp_conv1d_qk_prep_kernel<true, false>), qk_grid, qk_block, 0, stream,
            qkv_p, cs_p, cw_p, bias_p, sidx_p, cu_p, acc_p, wsq_p, wsk_p,
            HK, sidx_w, conv_state_len, mql, scale, strides);
    } else {
        hipLaunchKernelGGL((gdn_mtp_conv1d_qk_prep_kernel<false, false>), qk_grid, qk_block, 0, stream,
            qkv_p, cs_p, cw_p, bias_p, sidx_p, cu_p, acc_p, wsq_p, wsk_p,
            HK, sidx_w, conv_state_len, mql, scale, strides);
    }

    dim3 ssm_grid(4, HV, num_requests);
    dim3 ssm_block(256);

#define LAUNCH_V_SSM(STATE_T, RATIO, HB, AS, REPLAY)                                              \
    hipLaunchKernelGGL(                                                                   \
        (gdn_mtp_conv1d_v_ssm_v32_nt_kernel<STATE_T, RATIO, HB, AS, REPLAY>),                     \
        ssm_grid, ssm_block, 0, stream,                                                   \
        qkv_p, cs_p, cw_p, bias_p, wsq_p, wsk_p, a_p, b_p, alog_p, dt_bias_ptr,           \
        sidx_p, cu_p, acc_p, reinterpret_cast<STATE_T*>(ssm_state_ptr), out_p,            \
        HK, HV, sidx_w, conv_state_len, mql, dt_bias_type, strides, rows, history)

#define DISPATCH_BIAS_SILU(STATE_T, RATIO)                                                \
    if (has_bias && apply_silu)       { LAUNCH_V_SSM(STATE_T, RATIO, true, true, false); }       \
    else if (!has_bias && apply_silu) { LAUNCH_V_SSM(STATE_T, RATIO, false, true, false); }      \
    else if (has_bias && !apply_silu) { LAUNCH_V_SSM(STATE_T, RATIO, true, false, false); }      \
    else                              { LAUNCH_V_SSM(STATE_T, RATIO, false, false, false); }

#define DISPATCH_STATE(RATIO)                                                             \
    if (ssm_is_fp32) { DISPATCH_BIAS_SILU(float, RATIO); }                                \
    else             { DISPATCH_BIAS_SILU(uint16_t, RATIO); }

    if (rows) {
        if (mql == 8) { LAUNCH_V_SSM(float, 2, false, true, 8); }
        else { LAUNCH_V_SSM(float, 2, false, true, 4); }
    } else switch (ratio) {
        case 1: DISPATCH_STATE(1); break;
        case 2: DISPATCH_STATE(2); break;
        case 3: DISPATCH_STATE(3); break;
        case 4: DISPATCH_STATE(4); break;
        default: DISPATCH_STATE(8); break;
    }
#undef DISPATCH_STATE
#undef DISPATCH_BIAS_SILU
#undef LAUNCH_V_SSM

    const int total_rows = L * HV;
    dim3 norm_grid((total_rows + 7) / 8);
    if (use_sigmoid) {
        hipLaunchKernelGGL(
            (gdn_mtp_rmsnorm_gated_inplace_kernel<true>),
            norm_grid, ssm_block, 0, stream,
            out_p, gate_p, norm_weight_ptr, total_rows, HV, gate_row,
            nw_is_bf16 != 0, norm_eps);
    } else {
        hipLaunchKernelGGL(
            (gdn_mtp_rmsnorm_gated_inplace_kernel<false>),
            norm_grid, ssm_block, 0, stream,
            out_p, gate_p, norm_weight_ptr, total_rows, HV, gate_row,
            nw_is_bf16 != 0, norm_eps);
    }
    return 0;
}

// Preserve the installed v1 entry point for existing callers.
extern "C" int gdn_conv_ssm_mtp_nt_launch(
    const void* raw_qkv_ptr,
    void* conv_state_ptr,
    const void* conv_weight_ptr,
    const void* conv_bias_ptr,
    const void* a_ptr,
    const void* b_ptr,
    const void* a_log_ptr,
    const void* dt_bias_ptr,
    const void* state_indices_ptr,
    const void* cu_seqlens_ptr,
    const void* num_accepted_ptr,
    void* ssm_state_ptr,
    const void* output_gate_ptr,
    const void* norm_weight_ptr,
    void* ws_q_norm_ptr,
    void* ws_k_norm_ptr,
    void* out_ptr,
    int num_requests,
    int L,
    int HK,
    int HV,
    int sidx_w,
    int conv_state_len,
    int mql,
    int has_bias,
    int apply_silu,
    int ssm_is_fp32,
    int dt_bias_type,
    int nw_is_bf16,
    int use_sigmoid,
    float scale,
    float norm_eps,
    int64_t raw_qkv_row,
    int64_t conv_slot,
    int64_t conv_dim,
    int64_t conv_tok,
    int64_t conv_w_dim,
    int64_t conv_w_width,
    int64_t a_row,
    int64_t b_row,
    int64_t gate_row,
    int64_t ssm_slot,
    void* stream_ptr) {
    return gdn_conv_ssm_mtp_nt_launch_v2(
        raw_qkv_ptr, conv_state_ptr, conv_weight_ptr, conv_bias_ptr, a_ptr, b_ptr, a_log_ptr,
        dt_bias_ptr, state_indices_ptr, cu_seqlens_ptr, num_accepted_ptr, ssm_state_ptr,
        output_gate_ptr, norm_weight_ptr, ws_q_norm_ptr, ws_k_norm_ptr, out_ptr,
        num_requests, L, HK, HV, sidx_w, conv_state_len, mql, has_bias, apply_silu,
        ssm_is_fp32, dt_bias_type, nw_is_bf16, use_sigmoid, scale, norm_eps, raw_qkv_row,
        conv_slot, conv_dim, conv_tok, conv_w_dim, conv_w_width, a_row, b_row, gate_row,
        ssm_slot, stream_ptr, nullptr, nullptr);
}
