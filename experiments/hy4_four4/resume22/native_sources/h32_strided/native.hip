
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstring>
#include "flash.h"
#include "intrinsic_mls_ds.h"
#ifndef CUDART_L2E_F
#define CUDART_L2E_F 1.4426950408889634074f
#endif
#include "candidate.h"
extern "C" int hy4_h32_strided(void* q, void* kv, int* indices, float* sink,
    void* out, float* lse, float* max_logits, int rows, int heads, int kv_rows,
    int q_stride, int q_head_stride, int kv_stride, int index_stride, int out_stride,
    float scale, void* stream) {
    if ((heads != 32 && heads != 64) || rows <= 0 || kv_rows <= 0 || out_stride < heads*512) return -1;
    Flash_fwd_mla_params_dsa p{};
    p.q_ptr=q; p.k_ptr=kv; p.o_ptr=out; p.sparse_indices=indices;
    p.attn_sink=sink; p.softmax_lse_ptr=lse; p.scores_max_ptr=max_logits;
    p.seqlen_k=kv_rows; p.q_token_stride=q_stride; p.q_head_stride=q_head_stride;
    p.k_row_stride=kv_stride; p.o_row_stride=out_stride; p.o_head_stride=512;
    p.sparse_indices_row_stride=index_stride;
    p.scale_softmax=scale; p.scale_softmax_log2=scale*1.4426950408889634074f;
    hipStream_t s=reinterpret_cast<hipStream_t>(stream);
    if (heads == 32) {
        flash::hy4_mls_resident_heads<576, true, 32><<<rows,128,21*1024,s>>>(p);
    } else {
        flash::hy4_mls_resident_heads<576, true, 64><<<rows,256,21*1024,s>>>(p);
    }
    return static_cast<int>(hipGetLastError());
}
