// SPDX-License-Identifier: Apache-2.0
// gfx936 implementation of the BF16 four-channel partial reductions.
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <hip/hip_runtime.h>
using u16=unsigned short;
using u16x4=u16 __attribute__((ext_vector_type(4)));
using f4=float __attribute__((ext_vector_type(4)));
__device__ __forceinline__ float bf(u16 x) {return __uint_as_float(unsigned(x)<<16);}
__device__ __forceinline__ float wave(float x) {
    // Match the reduction produced by the HCU Triton compiler at lane 63.
    #define ADD_DPP(ctl,mask) x=x+__int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x),__float_as_int(x),ctl,mask,15,true))
    ADD_DPP(280,15); ADD_DPP(276,15); ADD_DPP(274,15); ADD_DPP(273,15);
    ADD_DPP(322,10); ADD_DPP(323,15);
    #undef ADD_DPP
    return x;
}
template<int R> __global__ void stages(const u16* __restrict__ X,const float* __restrict__ W,float* __restrict__ D,int m){
    const int thread=threadIdx.x, lane=thread%64, group=thread/64;
    const int split=blockIdx.y, first=blockIdx.x*R;
    const int j=split*1024+thread*4;
    __shared__ float mix[R][10][4];
    f4 w[8];
    #pragma unroll
    for(int h=0;h<8;h++)w[h]=*reinterpret_cast<const f4*>(W+h*12288+j);
    #pragma unroll
    for(int r=0;r<R;r++){
        if(first+r<m) {
            const u16x4 bits=*reinterpret_cast<const u16x4*>(X+(first+r)*12288+j);
            const f4 x={bf(bits.x),bf(bits.y),bf(bits.z),bf(bits.w)};
            float a=x.x*x.x+x.y*x.y, b=x.z*x.z+x.w*x.w;
            float sums[10];
            #pragma unroll
            for(int k=0;k<2;k++){
                int src=(lane>>1)+32*k;
                float p=__shfl(a,src,64), q=__shfl(b,src,64);
                sums[k]=wave((lane&1)?q:p);
            }
            #pragma unroll
            for(int h=0;h<8;h++) {
                f4 y=w[h]*x;
                sums[2+h]=wave((y.x+y.z)+(y.y+y.w));
            }
            if(lane==63){
                #pragma unroll
                for(int h=0;h<10;h++)mix[r][h][group]=sums[h];
            }
        }
    }
    __syncthreads();
    if(thread<R*9){
        int h=thread%9,r=thread/9;
        if(first+r<m){
            float ans=mix[r][h+1][0];
            if(h==0){
                ans=mix[r][0][0]+mix[r][1][0];
                #pragma unroll
                for(int k=1;k<4;k++){ans+=mix[r][0][k];ans+=mix[r][1][k];}
            } else {
                #pragma unroll
                for(int k=1;k<4;k++) ans+=mix[r][h+1][k];
            }
            D[((first+r)*12+split)*9+h]=ans;
        }
    }
    return;
}

namespace {
void hy4_partials_out(const at::Tensor& x, const at::Tensor& weight, at::Tensor& storage) {
    TORCH_CHECK(x.is_cuda() && x.device() == weight.device() &&
                x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kFloat &&
                x.dim() == 3 && x.size(1) == 4 && x.size(2) == 3072 &&
                x.size(0) >= 96 && x.size(0) <= 8192 &&
                weight.numel() == 8 * 12288 && x.is_contiguous() && weight.is_contiguous(),
                "Invalid HY4 iHC inputs");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 7) == 0 &&
                (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15) == 0, "Unaligned iHC input");
    c10::cuda::CUDAGuard guard(x.device());
    int m = static_cast<int>(x.size(0));
    TORCH_CHECK(storage.device() == x.device() && storage.scalar_type() == at::kFloat &&
                storage.dim() == 3 && storage.size(0) == m && storage.size(1) == 12 &&
                storage.size(2) == 9 && storage.is_contiguous(), "Invalid HY4 iHC output");
    at::assert_no_overlap(storage, x);
    at::assert_no_overlap(storage, weight);
    const u16* src = reinterpret_cast<const u16*>(x.data_ptr());
    const float* w = weight.data_ptr<float>();
    float* dst = storage.data_ptr<float>();
    auto stream = at::cuda::getCurrentCUDAStream();
    #define LAUNCH_ROWS(N) stages<N><<<dim3((m+N-1)/N,12),256,0,stream>>>(src,w,dst,m)
    if (m >= 4096) { LAUNCH_ROWS(8); }
    else if (m >= 192) { LAUNCH_ROWS(4); }
    else { LAUNCH_ROWS(2); }
    #undef LAUNCH_ROWS
    TORCH_CHECK(hipGetLastError() == hipSuccess, "Failed to launch HY4 iHC partial reduction");
}
}
TORCH_LIBRARY_FRAGMENT(hcu_vllm_das, m) {
  m.def("hy4_wave_partials_out(Tensor x, Tensor weight, Tensor(a!) partial) -> ()");
}
TORCH_LIBRARY_IMPL(hcu_vllm_das, CUDA, m) {
  m.impl("hy4_wave_partials_out", &hy4_partials_out);
}
