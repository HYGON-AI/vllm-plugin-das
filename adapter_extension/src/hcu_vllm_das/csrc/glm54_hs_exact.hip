#include <hip/hip_runtime.h>
#include <stdint.h>
using H=uint16_t;
typedef H V4 __attribute__((ext_vector_type(4)));
__device__ inline float un(H x){return __uint_as_float((unsigned)x<<16);}
__device__ inline H bf(float x){
    unsigned a=__float_as_uint(x);
    return (a+0x7fffU+((a>>16)&1))>>16;
}
template<int D,bool Add,int N>
__global__ void rms(const H* __restrict__ x,const H* __restrict__ w,const H* __restrict__ delta,
                    H* __restrict__ r,H* __restrict__ y,int stride){
    constexpr int U=(D+1023)/1024;
    int t=threadIdx.x,i=blockIdx.x;
    __shared__ float partial[4];
    V4 v[256/N][U],g[256/N][U];
    float acc[256/N]={};
    #pragma unroll
    for(int j=0;j<256/N;j++){
        #pragma unroll
        for(int k=0;k<U;k++){
            int c=4*(t+j*N+k*256);
            if(c>=D)continue;
            auto z=*(const V4*)(x+i*stride+c);
            g[j][k]=*(const V4*)(w+c);
            if(Add){
                auto a=*(const V4*)(delta+i*D+c);
                #pragma unroll
                for(int l=0;l<4;l++)z[l]=bf(un(z[l])+un(a[l]));
                *(V4*)(r+i*D+c)=z;
            }
            v[j][k]=z;
            #pragma unroll
            for(int l=0;l<4;l++)acc[j]=fmaf(un(z[l]),un(z[l]),acc[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<256/N;j++){
        #pragma unroll
        for(int off=32;off;off/=2)acc[j]+=__shfl_down(acc[j],off,64);
        if((t&63)==0)partial[(t+j*N)/64]=acc[j];
    }
    __syncthreads();
    float total=(partial[0]+partial[2])+(partial[1]+partial[3]);
    float inv=rsqrtf(__fdiv_rn(total,float(D))+1.0e-5f);
    #pragma unroll
    for(int j=0;j<256/N;j++){
        #pragma unroll
        for(int k=0;k<U;k++){
            int c=4*(t+j*N+k*256);
            if(c>=D)continue;
            V4 out;
            #pragma unroll
            for(int l=0;l<4;l++)out[l]=bf((un(v[j][k][l])*inv)*un(g[j][k][l]));
            *(V4*)(y+i*D+c)=out;
        }
    }
}
extern "C" int rms81(int n,int d,int stride,int threads,H*x,H*w,H*delta,H*r,H*y,hipStream_t st){
    if(n<1 || stride<d || stride%4 || !x || !y || !w || bool(delta)!=bool(r))return -2;
#define GO(D,N,A) if(d==D&&threads==N&&bool(delta)==A){rms<D,A,N><<<n,N,0,st>>>(x,w,delta,r,y,stride);return hipGetLastError();}
#define ALL(N) GO(6144,N,true) GO(6144,N,false) GO(2048,N,false) GO(512,N,false)
    ALL(256) ALL(128) ALL(64)
    return -1;
}

extern "C" int glm54_hs_exact_abi() { return 1; }
