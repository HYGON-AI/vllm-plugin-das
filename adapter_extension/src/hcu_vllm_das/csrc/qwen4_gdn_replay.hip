// SPDX-License-Identifier: Apache-2.0
// Qwen4 gfx936 SSM only. Core owns BF16 convolution, SiLU and output RMSNorm.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int kDimK = 128;
constexpr int kDimV = 128;
constexpr int HK = 16;
constexpr int HV = 32;
constexpr int state_indices_width = 4;
constexpr int kDtBiasBFloat16 = 1;
constexpr int kDtBiasFloat16 = 2;

struct Strides {
    int64_t qkv_row, a_row, b_row, ssm_slot;
};

struct alignas(8) bf16x4 {
    uint16_t v[4];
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

__device__ __forceinline__ float fast_softplus(float x) {
    // Match AITER softplus_th with beta=1 and threshold=20. The FP32
    // addition must round before log; log1pf would change long-lived states.
    return x <= 20.0f ? __logf(1.0f + __expf(x)) : x;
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

template <typename StateT>
__device__ __forceinline__ void store_state4(StateT* ptr, float4 val);

template <>
__device__ __forceinline__ void store_state4<float>(float* ptr, float4 val) {
    floatx4 v = {val.x, val.y, val.z, val.w};
    __builtin_nontemporal_store(v, reinterpret_cast<floatx4*>(ptr));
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

// Normalize exactly the BF16 result returned by Core, including cancellation
// in products rounded by the selected convolution provider.
__global__ void prepare_qk(const uint16_t* qkv, int64_t stride, float* q, float* k) {
    const int token = blockIdx.y;
    const int head = blockIdx.x;
    const int i = threadIdx.x;
    const float x = bf16_bits_to_float(qkv[token * stride + head * kDimK + i]);
    const float sq = wave64_allreduce_sum(x * x);
    __shared__ float sums[2];
    if (i % 64 == 0) sums[i / 64] = sq;
    __syncthreads();
    const float inv = rsqrtf(sums[0] + sums[1] + 1.0e-6f);
    float* dst = head < HK ? q : k;
    const float scale = head < HK ? rsqrtf(float(kDimK)) : 1.0f;
    dst[(token * HK + head % HK) * kDimK + i] = x * inv * scale;
}

// A single verification step. The five pointers are the original source
// followed by the four destination pages. Never carry them across steps.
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


__launch_bounds__(256, 4)
__global__ void verify_ssm(
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ ws_q_norm,
    const float* __restrict__ ws_k_norm,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const float* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ num_accepted_tokens,
    float* __restrict__ ssm_state,
    uint16_t* __restrict__ out,
    int dt_bias_type,
    Strides strides,
    ReplayRow* rows,
    ReplayUpdate* history) {
    constexpr int kChunkV = 32;
    constexpr int kRowsPerSubWarp = 4;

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

    if (source_slot <= 0 || conv_slot <= 0 || num_tokens > 4) {
        if (sub_warp < num_tokens) {
            const int token = bos + sub_warp;
            const int64_t out_offset =
                (static_cast<int64_t>(token) * HV + value_head) * kDimV + v_tile_base + sub_lane;
            out[out_offset] = 0;
        }
        return;
    }


    const int key_head = value_head / (HV / HK);
    const bool record = rows != nullptr && num_tokens == 4;
    if (record && value_head == 0 && v_tile == 0 && tid == 0) {
        rows[req].src = ssm_state + int64_t(source_slot) * strides.ssm_slot;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int slot = state_indices[req * 4 + t];
            rows[req].dst[t] = slot > 0
                ? ssm_state + int64_t(slot) * strides.ssm_slot : nullptr;
        }
    }

    __shared__ float shared_q[4][kDimK];
    __shared__ float shared_k[4][kDimK];
    __shared__ uint16_t shared_v[4][kChunkV];
    __shared__ float shared_decay[4];
    __shared__ float shared_beta[4];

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


    if (sub_warp < num_tokens) {
        const int64_t row = int64_t(bos + sub_warp) * strides.qkv_row;
        shared_v[sub_warp][sub_lane] =
            qkv[row + 2 * HK * kDimK + value_head * kDimV + v_tile_base + sub_lane];
    }
    __syncthreads();

    const int k_base = sub_lane * 4;
    const int v_local_base = sub_warp * kRowsPerSubWarp;
    const int v_base = v_tile_base + v_local_base;
    const float* source_state =
        ssm_state + static_cast<int64_t>(source_slot) * strides.ssm_slot +
        static_cast<int64_t>(value_head) * (kDimV * kDimK);

    float4 h[kRowsPerSubWarp];
    #pragma unroll
    for (int r = 0; r < kRowsPerSubWarp; ++r) {
        h[r] = load_state4<float>(source_state + static_cast<int64_t>(v_base + r) * kDimK + k_base);
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t >= num_tokens) break;
        const float4 q4 = *reinterpret_cast<const float4*>(&shared_q[t][k_base]);
        const float4 k4 = *reinterpret_cast<const float4*>(&shared_k[t][k_base]);
        const float decay = shared_decay[t];
        const float beta = shared_beta[t];

        const int dest_slot = state_indices[req * state_indices_width + t];
        float* dest_state = (dest_slot > 0)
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
            deltas[r] = delta;
            h[r].x += delta * k4.x;
            h[r].y += delta * k4.y;
            h[r].z += delta * k4.z;
            h[r].w += delta * k4.w;
        }

        if (record) {
            ReplayUpdate& u = history[(req * 4 + t) * HV + value_head];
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
                store_state4<float>(dest_state + static_cast<int64_t>(v_base + r) * kDimK + k_base, h[r]);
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

// Restore exactly the accepted state and, when required, the state at
// the prefix boundary which Core is about to publish. One grid for all layers.
__global__ void replay_accepted(
    const ReplayRow* rows, const ReplayUpdate* history, const int* sampled,
    const int64_t* mapping, const int* computed, int capacity, int block_size) {
    const int req = blockIdx.y;
    const int row = blockIdx.z * capacity + req;
    const ReplayRow& pages = rows[row];
    if (pages.src == nullptr) return;
    const int count = sampled[req];
    const int slot = mapping[req];
    if (slot < 0 || count < 1 || count > 4) return;
    const int boundary = count - 1 - computed[slot] % block_size;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = i / (128 * 32);
    const int v = (i / 32) % 128;
    const int k = (i % 32) * 4;
    float4 h = load_state4(pages.src + i * 4);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t >= count) return;
        const ReplayUpdate& u = history[(row * 4 + t) * 32 + head];
        const float4 key = *reinterpret_cast<const float4*>(u.k + k);
        const float delta = u.delta[v];
        h.x *= u.decay; h.x += delta * key.x;
        h.y *= u.decay; h.y += delta * key.y;
        h.z *= u.decay; h.z += delta * key.z;
        h.w *= u.decay; h.w += delta * key.w;
        if ((t == count - 1 || t == boundary) && pages.dst[t]) {
            store_state4(pages.dst[t] + i * 4, h);
        }
    }
}

}  // namespace

extern "C" int gdn_replay_commit(
    ReplayRow* rows, ReplayUpdate* history, const int* sampled, const int64_t* mapping,
    const int* computed, int capacity, int layers, int requests, int block_size,
    hipStream_t stream) {
    if (requests <= 0 || requests > capacity || block_size <= 0) return -1;
    hipLaunchKernelGGL(replay_accepted, dim3(512, requests, layers), dim3(256),
                       0, stream, rows, history, sampled, mapping, computed, capacity, block_size);
    return hipGetLastError();
}


extern "C" int qwen4_gdn_verify(
    const uint16_t* qkv, const uint16_t* a, const uint16_t* b,
    const float* a_log, const void* dt_bias, const int32_t* slots,
    const int32_t* cu, const int32_t* accepted, float* state,
    float* q, float* k, uint16_t* out,
    int n, int length, int dt_bias_type,
    int64_t qkv_stride, int64_t a_stride, int64_t b_stride, int64_t state_stride,
    hipStream_t stream, ReplayRow* rows, ReplayUpdate* history) {
    if (n <= 0 || length <= 0 || (rows && !history)) return -1;
    const Strides strides{qkv_stride, a_stride, b_stride, state_stride};
    hipLaunchKernelGGL(prepare_qk, dim3(2 * HK, length), dim3(kDimK),
                       0, stream, qkv, qkv_stride, q, k);
    const auto rc = hipGetLastError();
    if (rc != hipSuccess) return rc;
    hipLaunchKernelGGL(verify_ssm, dim3(4, HV, n), dim3(256), 0, stream,
                       qkv, q, k, a, b, a_log, dt_bias, slots, cu, accepted,
                       state, out, dt_bias_type, strides, rows, history);
    return hipGetLastError();
}
