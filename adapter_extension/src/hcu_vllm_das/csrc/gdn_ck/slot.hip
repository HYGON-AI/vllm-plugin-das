#include "gdn_prefill_launch.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/ops/gdn/kernel/chunk_delta_h_scan_kernel.hpp"
#include "ck_tile/ops/gdn/kernel/gdn_fwd_output_kernel.hpp"

using namespace ck_tile;
using Scalar = bf16_t;
using StateArgs = ChunkDeltaHScanFwdKargs<Scalar>;
using Policy = ChunkDeltaHScanPolicy<64, true, true>;

struct Checkpoint {
    const bool* has_history;
    const int64_t* offsets;
    const int64_t* slots;
    int64_t stride;
    int rows;
};

template<bool Export>
struct IndexedScan {
    CK_TILE_DEVICE void operator()(StateArgs args, const int* slots, Checkpoint cp) const {
        using Pipeline = ChunkDeltaHWaveRegPipeline<ChunkDeltaHScanFwdTraits<Scalar>, Policy, true, false, Export>;
        __shared__ typename Pipeline::LdsStorage smem;
        const int seq = blockIdx.y / args.num_value_heads;
        const int head = blockIdx.y % args.num_value_heads;
        const int start = args.cu_seqlens[seq];
        const int end = args.cu_seqlens[seq + 1];
        const int live = slots[seq];
        const bool valid = live > 0 && live < cp.rows;
        args.has_initial_state = valid && cp.has_history[seq];
        args.store_final_state = valid;
        auto* pool = args.final_state;
        if(valid) {
            args.initial_state = pool + static_cast<int64_t>(live) * cp.stride;
            args.final_state = pool + static_cast<int64_t>(live) * cp.stride;
        }
        float* snapshot = nullptr;
        index_t target = -1;
        if constexpr(Export) {
            const int64_t offset = cp.offsets[seq], slot = cp.slots[seq];
            if(offset > 0 && offset < end - start && offset % 64 == 0 &&
               valid && slot > 0 && slot < cp.rows) {
                target = offset / 64 - 1;
                snapshot = pool + slot * cp.stride + head * 128 * 128;
            }
        }
        Pipeline{}(args, 0, head, head / 2, blockIdx.x * Policy::kVTile,
                   start, end, args.chunk_offsets[seq], (end - start + 63) / 64, smem, snapshot, target);
    }
};

template<bool Export>
int run_slot(void** buffers, int batch, int tokens, int chunks, hipStream_t stream, Checkpoint cp) {
    using namespace gdn_example;
    PrefillArguments args{};
    args.q = buffers[0]; args.k = buffers[1]; args.v = buffers[2];
    args.g = static_cast<float*>(buffers[3]); args.beta = static_cast<float*>(buffers[4]);
    args.cu_seqlens = static_cast<int64_t*>(buffers[5]);
    args.chunk_indices = static_cast<int64_t*>(buffers[6]);
    args.chunk_offsets = static_cast<int64_t*>(buffers[7]);
    auto* pool = static_cast<float*>(buffers[8]);
    auto* slots = static_cast<int*>(buffers[9]);
    args.g_cum = static_cast<float*>(buffers[10]); args.a = static_cast<uint16_t*>(buffers[11]);
    args.w = static_cast<uint16_t*>(buffers[12]); args.u = static_cast<uint16_t*>(buffers[13]);
    args.h = static_cast<uint16_t*>(buffers[14]); args.v_new = static_cast<uint16_t*>(buffers[15]);
    args.output = static_cast<uint16_t*>(buffers[16]);
    args.t = tokens; args.h_qk = 16; args.h_v = 32; args.head_dim = 128;
    args.num_sequences = batch; args.num_chunks = chunks; args.scale = 0.08838834764831845f;
    args.state_use_g = true; args.is_varlen = true; args.is_bf16 = true;
    if (!use_preshuffled_state(args)) return -1;
    launch_cumsum(args, stream);
    launch_kkt_bf16(args, stream);
    launch_recompute_bf16(args, stream);
    StateArgs state{static_cast<const Scalar*>(args.k), reinterpret_cast<Scalar*>(args.w),
                    reinterpret_cast<Scalar*>(args.u), args.g_cum, nullptr, pool, args.cu_seqlens,
                    args.chunk_offsets, reinterpret_cast<Scalar*>(args.h), reinterpret_cast<Scalar*>(args.v_new),
                    pool, tokens, batch, 0, 16, 32, true, true, true, true, false, true, false, true,
                    nullptr, nullptr, reinterpret_cast<Scalar*>(args.h)};
    auto scan = make_kernel<Policy::kBlockSize, Policy::kBlockPerCu>(IndexedScan<Export>{}, dim3(128 / Policy::kVTile, batch * 32),
                                dim3(Policy::kBlockSize), 0, state, slots, cp);
    scan(stream_config{stream, false});
    using Output = gdn::GdnOutputTiledMmacFwdKernel<Scalar, 2, 1, true>;
    gdn::GdnOutputFwdKargs<Scalar> output{static_cast<const Scalar*>(args.q),
        static_cast<const Scalar*>(args.k), reinterpret_cast<Scalar*>(args.v_new),
        reinterpret_cast<Scalar*>(args.h), args.g_cum, args.cu_seqlens, args.chunk_indices,
        reinterpret_cast<Scalar*>(args.output), args.scale, tokens, chunks, batch, 16, 32, true};
    auto write_output = make_kernel<Output::kBlockSize, 1>(Output{}, dim3(chunks, 16, 1),
        dim3(Output::kBlockSize), 0, output);
    write_output(stream_config{stream, false});
    return hipGetLastError();
}

extern "C" int hcu_gdn_ck_prefill_v1(void** buffers, int batch, int tokens, int chunks, hipStream_t stream,
                                    const bool* history, const int64_t* offsets, const int64_t* indices,
                                    int64_t stride, int rows) {
    if(!history || bool(offsets) != bool(indices) || stride < 32 * 128 * 128 || rows < 1)
        return -2;
    Checkpoint cp{history, offsets, indices, stride, rows};
    return offsets ? run_slot<true>(buffers, batch, tokens, chunks, stream, cp)
                   : run_slot<false>(buffers, batch, tokens, chunks, stream, cp);
}
