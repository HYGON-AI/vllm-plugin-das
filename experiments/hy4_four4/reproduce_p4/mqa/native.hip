
#include "candidate.hpp"
extern "C" int hy4_mqa_rank(const unsigned char* q,const unsigned char* kv,
    const float* weights,const int* lengths,const int* table,float* output,
    int rows,int width,int pages,void* stream_ptr) {
    if(rows<=0||rows>65535||width<=0||width%64||pages<=0) return -1;
    const dim3 grid((width+255)/256,(rows+63)/64);
    auto stream=reinterpret_cast<hipStream_t>(stream_ptr);
    auto launch=[&](auto even_rows,auto even_cols) {
        constexpr bool R=decltype(even_rows)::value,C=decltype(even_cols)::value;
        deepgemm::paged_mqa_logits_prefill_fp8_kernel<16,64,R,C>
            <<<grid,256,0,stream>>>(q,kv,weights,lengths,table,output,rows,width,pages);
    };
    if(rows%64==0) {
        if(width%256==0) launch(std::true_type{},std::true_type{});
        else launch(std::true_type{},std::false_type{});
    } else {
        if(width%256==0) launch(std::false_type{},std::true_type{});
        else launch(std::false_type{},std::false_type{});
    }
    return static_cast<int>(hipGetLastError());
}
