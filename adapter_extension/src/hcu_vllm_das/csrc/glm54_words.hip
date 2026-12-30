#include <hip/hip_runtime.h>
using H=short __attribute__((ext_vector_type(4)));
using F=float __attribute__((ext_vector_type(4)));
struct alignas(16) V{H a,b;};
#define U _Pragma("unroll")
__device__ __forceinline__ F dot(H a,H b,F c){
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a,b,c,true,false);
}
__device__ __forceinline__ float rounded(float a){
    unsigned v=__float_as_uint(a);
    return __uint_as_float((v+32767+((v>>16)&1))&0xffff0000);
}
template<int M,int N,int S>
__global__ __launch_bounds__(64) void words(const V* __restrict__ X,const V* __restrict__ W,float* __restrict__ Y){
    constexpr int A=(M+15)/16;
    int lane=threadIdx.x,o=blockIdx.x*N;
    F acc[A][N]={};
    #pragma unroll 1
    for(int k=0;k<192;k+=S){
        V v[N][S],a[A][S];
        U for(int j=0;j<N;j++)
            U for(int s=0;s<S;s++)v[j][s]=W[((o+j)*192+k+s)*64+lane];
        U for(int i=0;i<A;i++)
            U for(int s=0;s<S;s++)a[i][s]=X[((i*192+k+s)*64)+lane];
        U for(int s=0;s<S;s++)
            U for(int j=0;j<N;j++)
                U for(int i=0;i<A;i++){
                    F t=dot(v[j][s].a,a[i][s].a,acc[i][j]);
                    acc[i][j]=dot(v[j][s].b,a[i][s].b,t);
                }
    }
    U for(int i=0;i<A;i++)U for(int j=0;j<N;j++)U for(int r=0;r<4;r++){
        int m=i*16+lane/16*4+r,n=(o+j)*16+lane%16;
        if(m<M)Y[m*154880+n]=rounded(acc[i][j][r]);
    }
}
extern "C" int project(int m,int n,int s,const V* x,const V* w,float* y,hipStream_t stream){
#define RUN(M,N,S) if(m==M&&n==N&&s==S){words<M,N,S><<<9680/N,64,0,stream>>>(x,w,y);return hipGetLastError();}
#define TRY(M) RUN(M,1,4) RUN(M,1,8) RUN(M,2,2) RUN(M,2,4) RUN(M,2,8) RUN(M,4,2) RUN(M,4,4) RUN(M,8,2)
    TRY(8) TRY(32)
    return -1;
}

extern "C" int glm54_words_abi() { return 1; }
