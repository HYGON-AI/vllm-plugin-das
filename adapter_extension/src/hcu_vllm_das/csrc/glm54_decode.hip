// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <stdint.h>
using bf = unsigned short;
using vec = unsigned __attribute__((ext_vector_type(4)));
__device__ __forceinline__ float hi(unsigned x){return __uint_as_float(x&0xffff0000u);}
__device__ __forceinline__ float lo(unsigned x){return __uint_as_float(x<<16);}
__device__ __forceinline__ bf round16(float x){
    unsigned v=__float_as_uint(x);
    return (v+32767u+((v>>16)&1))>>16;
}
struct Pages {
    const bf *main,*tail,*win;
    int t,n;
    __device__ __forceinline__ const bf *ptr(int i) const {
        if(i>=t) return win+(i-t)*32768;
        if(i>=896) return tail+(i-896)*32768;
        return main+i*32768;
    }
};

// One wave transposes groups of K columns, one lane accumulates one QK score.
template<int C,bool flip,int UN,int STEP=0> __global__ void tile(Pages pg,const bf *q,float *s,const bf **ptrs){
    if(blockIdx.y==(flip?((pg.n+63)/64):64)){
        int j=blockIdx.x*64+threadIdx.x;
        if(j<pg.n) ptrs[j]=pg.ptr(j)+16384;
        return;
    }
    __shared__ vec buf[64][C/8];
    int x=threadIdx.x, h=flip?blockIdx.x:blockIdx.y, base=(flip?blockIdx.y:blockIdx.x)*64;
    h=(h+(base/64)*STEP)&63;
    int rot=pg.n>=2048?0:base&255;
    float acc=0;
    int r=x/(C/8),g=x%(C/8);
    const bf *p[C/8];
    #pragma unroll
    for(int j=0;j<C/8;j++){
        int row=base+r+j*(512/C);
        p[j]=pg.ptr(row<pg.n?row:0)+h*256+8*g;
    }
    #pragma unroll UN
    for(int a=0;a<256;a+=C){
        int d=(rot+a)&255;
        vec k[C/8];
        #pragma unroll
        for(int j=0;j<C/8;j++) k[j]=*reinterpret_cast<const vec*>(p[j]+d);
        __syncthreads();
        #pragma unroll
        for(int j=0;j<C/8;j++) buf[r+j*(512/C)][(g ^ r)%(C/8)]=k[j];
        __syncthreads();
        #pragma unroll
        for(int j=0;j<C/8;j++){
            vec v=buf[x][(j ^ x)%(C/8)],u=*reinterpret_cast<const vec*>(q+h*256+d+j*8);
            #pragma unroll
            for(int i=0;i<4;i++){
                acc=__builtin_fmaf(lo(v[i]),lo(u[i]),acc);
                acc=__builtin_fmaf(hi(v[i]),hi(u[i]),acc);
            }
        }
    }
    if(base+x<pg.n) s[h*pg.n+base+x]=acc*0.0625f;
    return;
}


__global__ void finish(const float* x,bf* y,int parts){
    int d=blockIdx.x*128+threadIdx.x;
    float a=x[d];
    for(int j=1;j<parts;j++)a+=x[j*16384+d];
    y[d]=round16(a);
    return;
}


// Compute core in full chunks. The tail is at most 15 additional tokens.
template<int U, bool Rotate>
__global__ void straight(const bf *const *__restrict__ ptrs, const float *__restrict__ p,
                         float *tmp,int n,int parts) {
    int d=blockIdx.x*64+threadIdx.x, h=blockIdx.y, part=blockIdx.z;
    int length=(n/parts)&~15;
    int extra=(n/16)%parts;
    int start=part*length+16*min(extra,part);
    length+=part<extra?16:0;
    int end=part==parts-1?n:start+length;
    p+=h*n;
    float acc=0;
    const int core=length/U*U;
    for(int t=start;t<start+core;t+=U){
        int pos=t;
        if constexpr(Rotate){
            pos+=blockIdx.x*64;
            if(pos>=end)pos-=length;
        }
        #pragma unroll
        for(int i=0;i<U;i++){
            acc=__builtin_fmaf(p[pos+i],lo(ptrs[pos+i][h*256+d]),acc);
        }
    }
    for(int t=start+core;t<end;t+=16){
        #pragma unroll
        for(int i=0;i<16;i++){
            int j=min(t+i,end-1);
            acc=__builtin_fmaf(t+i<end?p[j]:0.f,lo(ptrs[j][h*256+d]),acc);
        }
    }
    tmp[part*16384+h*256+d]=acc;
    return;
}


using byte8 = signed char __attribute__((ext_vector_type(8)));
__global__ void tail(const byte8 *x,const byte8 *w,const float *r,const float *c,
                     const bf *z,bf *out){
    int col=blockIdx.x*4+threadIdx.x/64, lane=threadIdx.x%64;
    int h=col/448, d=col%448;
    byte8 a=x[lane], b=w[col*64+lane];
    int sum=0;
    #pragma unroll
    for(int i=0;i<8;i++)sum+=int(a[i])*int(b[i]);
    #pragma unroll
    for(int i=32;i;i>>=1)sum+=__shfl_xor(sum,i,64);
    if(!lane)out[h*256+(d<192?d:16384+d-192)]=round16((float(sum)*r[0])*c[col]);
    if(d==0)out[h*256+192+lane]=z[512+lane];
    return;
}
extern "C" int single(const byte8* x,const byte8 *w,const float *r,const float *c,
                      const bf *z,bf *out,hipStream_t st){
    tail<<<7168,256,0,st>>>(x,w,r,c,z,out);
    return hipGetLastError();
}


// Reorder head assignment to spread simultaneous 64 KiB-stride accesses.
// The K rotation within an individual dot product is unchanged.
extern "C" int first(Pages pg,const bf* q,float *s,hipStream_t st,const bf**ptrs){
    int k=(pg.n+63)/64;
    if(pg.n<1024 || pg.n>=1280) return -1;
    tile<64,false,2,4><<<dim3(k,65),64,0,st>>>(pg,q,s,ptrs);
    return hipGetLastError();
}
extern "C" int second(Pages pg,const float *p,float* tmp,bf *y,hipStream_t st,const bf**ptrs){
    int parts=4;
    if(parts==4) straight<16,false><<<dim3(4,64,4),64,0,st>>>(ptrs,p,tmp,pg.n,4);
    else straight<16,true><<<dim3(4,64,8),64,0,st>>>(ptrs,p,tmp,pg.n,8);
    finish<<<128,128,0,st>>>(tmp,y,parts);
    return hipGetLastError();
}
