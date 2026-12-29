// SPDX-License-Identifier: Apache-2.0
// Isolated wrapper around HYGON-AI/lightop 911fcd6, adaptive_topk.h.
// The source header is shared, the namespace is isolated from an older wheel.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipcub/hipcub.hpp>
#include <cstdint>
#include <climits>
#include <algorithm>
#define at hy4_r28_lightop_exact
#include "adaptive_topk.h"
#undef at

extern "C" int hy4_topk(int mode, const float* x, int64_t stride, int rows, int width,
                       const int* lengths, const int* offsets, int* out, int* work,
                       void* stream_ptr) {
    using namespace hy4_r28_lightop_exact::native;
    namespace fast = fast_topk512_detail;
    static_assert(fast::kFastCandCap == 3072);
    static_assert(adaptive_topk_detail::Threads == 1024);
    if (!x || !lengths || !offsets || !out || !work || stride < width ||
        rows <= 0 || rows > 65535 || width < 512 || width > 81920 ||
        stride * rows >= (1LL << 31) || mode < 0 || mode > 4) return -1;
    const auto stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (mode < 2) {
        adaptive_topk_kernel<512, false>
            <<<rows,adaptive_topk_detail::Threads,0,stream>>>(
               x, stride, width, lengths, nullptr, nullptr, 0, 0, nullptr, rows,
               nullptr, out, nullptr, mode == 1, 0, offsets);
        return static_cast<int>(hipGetLastError());
    }

    // Original 64-CU policy, plus compact-kernel split-only variants.
    int max_splits=std::max(1, std::min(32, (width + 4095) / 4096));
    int splits=std::min(max_splits, std::max(2, (256 + rows - 1) / rows));
    if (mode==3) splits=std::min(max_splits,4);
    if (mode==4) splits=1;
    auto* keys = reinterpret_cast<uint32_t*>(work);
    auto* ids = work + rows*fast::kFastCandCap;
    auto* meta = ids + rows*fast::kFastCandCap;
    auto* pivot = reinterpret_cast<uint32_t*>(meta);
    int* gt=meta+rows;
    int* eq=meta+2*rows;
    fast_topk512_proposal_kernel<false>
        <<<rows,fast::kFastProposalThreads,0,stream>>>(
            x,stride,width,lengths,nullptr,0,0,pivot,gt,eq);
    auto err=hipGetLastError();
    if (err!=hipSuccess) return static_cast<int>(err);
    fast_topk512_compact_kernel<false>
        <<<dim3(splits,rows),fast::kFastCompactThreads,0,stream>>>(
            x,stride,width,lengths,nullptr,0,0,pivot,keys,ids,gt,eq);
    err=hipGetLastError();
    if (err!=hipSuccess) return static_cast<int>(err);
    fast_topk512_finalize_kernel<false>
        <<<rows,fast::kFastFinalizeThreads,0,stream>>>(
            x,stride,width,lengths,nullptr,nullptr,0,0,0,offsets,
            pivot,keys,ids,gt,eq,nullptr,out);
    return static_cast<int>(hipGetLastError());
}
