// SPDX-License-Identifier: Apache-2.0
// Eight-rank, same-node HIP IPC transport for sparse DP8 decode returns.
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

#ifndef GLM54_EP_ROWS
#define GLM54_EP_ROWS 8
#endif

namespace {
constexpr int ranks = 8;
constexpr int lanes = 64;
constexpr int header_bytes = 256;
constexpr int tokens_per_rank = GLM54_EP_ROWS;
constexpr int hidden = 6144;
constexpr int values = tokens_per_rank * hidden;
static_assert(tokens_per_rank >= 1 && tokens_per_rank <= 16);

__device__ char* address(const uint64_t* peers, int rank) {
    return reinterpret_cast<char*>(peers[rank]);
}

constexpr int packet_stride = 6212 / sizeof(float);
constexpr int first_expert = hidden / sizeof(float) + 1;
constexpr int topk = 8;
constexpr int experts = 33;
constexpr int capacity = (ranks * tokens_per_rank + 127) / 128 * 128;

__global__ void exchange_barrier(const uint64_t* peers, int rank, int phase) {
    const int lane = threadIdx.x;
    auto local = reinterpret_cast<int32_t*>(address(peers, rank)) + phase * ranks;
    __threadfence_system();
    if (lane < ranks) {
        auto remote = reinterpret_cast<int32_t*>(address(peers, lane)) + phase * ranks;
        atomicAdd_system(local + lane, 1);
        atomicSub_system(remote + rank, 1);
    }
    for (int attempt = 0; attempt < 4000000; ++attempt) {
        int outstanding = lane < ranks
            ? __hip_atomic_load(local + lane, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0;
        if (!__any(outstanding > 0)) {
            __threadfence_system();
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }
    // A failed peer cannot produce a valid exchange or silently advance a graph.
    __builtin_trap();
}

constexpr int threads = 128;

template <int width>
__global__ void merge_to_peer(const hip_bfloat16* down, const int32_t* packets,
                             const int32_t* rows, const uint64_t* peers, int rank) {
    const int token = blockIdx.x;
    const int col = (blockIdx.y * blockDim.x + threadIdx.x) * width;
    const int32_t* route = packets + token * packet_stride + first_expert;
    const auto weights = reinterpret_cast<const float*>(route + topk);
    float result[width] = {};
    bool has_local = false;
    for (int k = 0; k < topk; ++k) {
        const int expert = route[k] - rank * experts;
        if (expert >= 0 && expert < experts) {
            const int row = rows[token * topk + k];
            auto src = down + (expert * capacity + row) * hidden + col;
            hip_bfloat16 data[width];
            __builtin_memcpy(data, __builtin_assume_aligned(src, width * sizeof(hip_bfloat16)), sizeof(data));
            #pragma unroll
            for (int part = 0; part < width; ++part) result[part] += float(data[part]) * weights[k];
            has_local = true;
        }
    }
    if (has_local) {
        const int owner = token / tokens_per_rank;
        const int local = token % tokens_per_rank;
        auto dst = reinterpret_cast<float*>(address(peers, owner) + header_bytes)
            + rank * values + local * hidden + col;
        __builtin_memcpy(__builtin_assume_aligned(dst, width * sizeof(float)), result, sizeof(result));
        __threadfence_system();
    }
}

template <int width>
__global__ void sum_active(const int32_t* packets, const uint64_t* peers, int rank,
                           const hip_bfloat16* shared, hip_bfloat16* out) {
    const int row = blockIdx.x;
    const int col = (blockIdx.y * blockDim.x + threadIdx.x) * width;
    const int32_t* route = packets + (rank * tokens_per_rank + row) * packet_stride + first_expert;
    unsigned active = 0;
    for (int k = 0; k < topk; ++k) {
        const int expert = route[k];
        if (expert >= 0) active |= 1u << (expert / experts);
    }
    const auto local = reinterpret_cast<const float*>(address(peers, rank) + header_bytes);
    float result[width] = {};
    constexpr int order[] = {1, 3, 2, 4, 6, 5, 7, 0};
    for (int j = 0; j < ranks; ++j) {
        int source = order[j];
        if (active & (1u << source)) {
            const auto src = local + source * values + row * hidden + col;
            float data[width];
            __builtin_memcpy(data, __builtin_assume_aligned(src, width * sizeof(float)), sizeof(data));
            #pragma unroll
            for (int part = 0; part < width; ++part) result[part] += data[part];
        }
    }
    auto residual = shared + row * hidden + col;
    hip_bfloat16 data[width];
    __builtin_memcpy(data, __builtin_assume_aligned(residual, width * sizeof(hip_bfloat16)), sizeof(data));
    #pragma unroll
    for (int part = 0; part < width; ++part) data[part] = hip_bfloat16(result[part] + float(data[part]));
    auto dst = out + row * hidden + col;
    __builtin_memcpy(__builtin_assume_aligned(dst, width * sizeof(hip_bfloat16)), data, sizeof(data));
}

template <int width>
int run_sparse_combine(const hip_bfloat16* down, const int32_t* packets,
                       const int32_t* rows, const hip_bfloat16* shared,
                       hip_bfloat16* out, const uint64_t* peers, int rank, hipStream_t stream) {
    constexpr int columns = hidden / (threads * width);
    merge_to_peer<width><<<dim3(ranks * tokens_per_rank, columns), threads, 0, stream>>>(
        down, packets, rows, peers, rank);
    exchange_barrier<<<1, lanes, 0, stream>>>(peers, rank, 0);
    sum_active<width><<<dim3(tokens_per_rank, columns), threads, 0, stream>>>(
        packets, peers, rank, shared, out);
    // There is no second exchange until the next EP packet all-gather.
    // That collective depends on every rank's local sum, so the buffer
    // cannot be overwritten while an earlier step is still reading it.
    return int(hipGetLastError());
}

// Keep packet writes separate from expert results. The merge barrier
// guarantees every rank finished reading the previous set of packets.
constexpr int packet_offset = header_bytes + ranks * values * sizeof(float);
constexpr int packet_bytes = tokens_per_rank * packet_stride * sizeof(float);
static_assert(packet_bytes % sizeof(uint4) == 0);
constexpr int vectors = packet_bytes / sizeof(uint4);

__global__ void send_packet(const uint4* src, const uint64_t* peers, int rank) {
    int peer = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto dst = reinterpret_cast<uint4*>(address(peers, peer) + packet_offset);
    if (i < vectors) dst[rank * vectors + i] = src[i];
    __threadfence_system();
}

__global__ void read_packet(uint4* dst, const uint64_t* peers, int rank) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto src = reinterpret_cast<const uint4*>(address(peers, rank) + packet_offset);
    if (i < ranks * vectors) dst[i] = src[i];
}
}  // namespace

extern "C" int send_packets(const uint4* src, const uint64_t* peers, int rank, hipStream_t stream) {
    send_packet<<<dim3((vectors + 127) / 128, ranks), 128, 0, stream>>>(src, peers, rank);
    return int(hipGetLastError());
}

extern "C" int collect_packets(uint4* dst, const uint64_t* peers, int rank, hipStream_t stream) {
    exchange_barrier<<<1, lanes, 0, stream>>>(peers, rank, 1);
    read_packet<<<(ranks * vectors + 127) / 128, 128, 0, stream>>>(dst, peers, rank);
    return int(hipGetLastError());
}

extern "C" int bs64_ipc_bytes() {
    return packet_offset + ranks * packet_bytes;
}

extern "C" int bs64_ipc_rows() {
    return tokens_per_rank;
}

extern "C" int bs64_ipc_sparse_combine(const hip_bfloat16* down, const int32_t* packets,
                                       const int32_t* rows, const hip_bfloat16* shared,
                                       hip_bfloat16* out, const uint64_t* peers,
                                       int rank, hipStream_t stream) {
    return run_sparse_combine<4>(down, packets, rows, shared, out, peers, rank, stream);
}

extern "C" int glm54_ipc_abi() {
    return 1;
}
