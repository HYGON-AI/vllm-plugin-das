// SPDX-License-Identifier: Apache-2.0
// GLM CT quantization. Only for the prefill specialization of DeepGEMM MLS.
#include <hip/hip_runtime.h>
__device__ inline float ct_bf(float x) {
    unsigned u=__float_as_uint(x);
    return __uint_as_float((u+32767u+((u>>16)&1u))&0xffff0000u);
}
__device__ inline float ct_scale(float a) {
    float r=ct_bf(a/127.5f);
    return r==0.f ? 0.0078125f : r;
}
__device__ inline int ct_q(float x,float s) {
    return int(nearbyintf(fmaxf(-128.f,fminf(127.f,ct_bf(x/s)))));
}
__device__ inline float ct_swiglu(float g,float u) {
    g=ct_bf(g);
    return (g*(1.f/(1.f+expf(-g))))*ct_bf(u);
}
#include "mega_moe_preprocess_w4a8_mls.cuh"
#include "mega_moe_kernel_w4a8_mls.cuh"
using namespace deep_gemm::mega::w4a8_mls;

// One wave per HIPC 32x64 block. Exchange the two K halves in registers.
template<bool Up> __global__ void convert_ob(const uint4* input,const float* scales,
                                            uint4* out,float* result) {
    constexpr int N=Up?16:24, K=Up?96:32;
    int tile=blockIdx.x, k=tile%K, n=(tile/K)%N, e=tile/(N*K);
    int lane=threadIdx.x%64;
    #pragma unroll
    for(int b=threadIdx.x/64;b<8;b+=4) {
        int band=Up?n*4+(b/4)*64+b%4:n*8+b;
        uint4 v=input[(((e*K+k)*N*8+band)*64)+lane];
        unsigned a=lane<32?v.y:v.x;
        unsigned c=lane<32?v.w:v.z;
        unsigned pa=__shfl_xor(a,32,64), pc=__shfl_xor(c,32,64);
        unsigned r0=lane<32?v.x:pa, r1=lane<32?pa:v.y;
        unsigned r2=lane<32?v.z:pc, r3=lane<32?pc:v.w;
        constexpr unsigned hi=0xf0f0f0f0u,lo=0x0f0f0f0fu,bias=0x08080808u;
        int pos=(lane&15)+((lane&16)<<1)+((lane&32)>>1);
        out[(tile*8+b)*64+pos]=make_uint4(
            (r0&hi)|(((r2>>4)&lo)^bias),((r0<<4)&hi)|((r2&lo)^bias),
            (r1&hi)|(((r3>>4)&lo)^bias),((r1<<4)&hi)|((r3&lo)^bias));
    }
    if(!k) {
        int t=threadIdx.x;
        int col=Up?n*128+(t/128)*2048+t%128:n*256+t;
        result[(e*N+n)*256+t]=scales[e*N*256+col]*((t&1)?16.f:1.f);
    }
}
extern "C" int glm54_ob(const int8_t* a,const int8_t* b,const float* sa,const float* sb,
        int8_t* w13,float* s13,int8_t* w2,float* s2,hipStream_t stream) {
    convert_ob<true><<<33*16*96,256,0,stream>>>((const uint4*)a,sa,(uint4*)w13,s13);
    convert_ob<false><<<33*24*32,256,0,stream>>>((const uint4*)b,sb,(uint4*)w2,s2);
    return int(hipGetLastError());
}
extern "C" void glm54_sizes(int cap,uint64_t* out) {
    out[0]=UncachedIpcOffsets::compute(8,33,cap,8,6144).total_bytes;
    out[1]=CombineIpcOffsets::compute(cap,8,6144).total_bytes;
    out[2]=LocalWorkOffsets::compute(8,33,cap,8,6144,2048).total_bytes;
    out[3]=sizeof(HangFixMailbox);
}
extern "C" int glm54_mls(const uint16_t* x,const int64_t* ids,const float* rw,
        const int8_t* w13,const float* s13,const int8_t* w2,const float* s2,
        uint16_t* y,LocalWorkHeader* loc,int rank,int rows,int cap,int grid,hipStream_t stream) {
    if(rank<0 || rank>=8 || rows>cap || rows<=2 || grid<64) return -1;
    auto u=UncachedIpcOffsets::compute(8,33,cap,8,6144);
    w4a8_mls_prepare_kernel<<<1,256,0,stream>>>(loc,8,264);
    w4a8_mls_preprocess_int8_kernel<256,true,false><<<rows,256,0,stream>>>(x,ids,rw,loc,u,rows,6144,8);
    MlsFusedParams p{};
    p.out_y=y; p.w13_ob_tmaj=w13; p.w13s_tmaj=s13; p.w2_ob_tmaj=w2; p.w2s_ob=s2;
    p.loc=loc; p.u_off=u; p.comb_sc_off=CombineIpcOffsets::compute(cap,8,6144).off_comb_sc;
    p.div_l1_pk=FastDivU32::make(16).pack_u64();
    p.div_l2_pk=FastDivU32::make(24).pack_u64();
    p.div_topk_pk=FastDivU32::make(8).pack_u64();
    p.div_l1w_pk=FastDivU32::make(64).pack_u64();
    p.div_l2w_pk=FastDivU32::make(96).pack_u64();
    p.div_nr_pk=FastDivU32::make(8).pack_u64();
    p.rank=rank; p.num_ranks=8; p.epr=33; p.T=rows; p.H=6144; p.IH=2048; p.topk=8;
    p.P_arg=24; p.P_hot=48; p.clamp_val=INFINITY;
    w4a8_mls_fused_kernel<6144,2048,8,0,false,true><<<grid,256,0,stream>>>(p);
    return int(hipGetLastError());
}
