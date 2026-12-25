// SPDX-License-Identifier: Apache-2.0
// E4M3FN GLM decode. Keep the same QK rotation and four FP32 PV splits.
#include "glm54_decode.hip"
namespace packets {
using u8 = unsigned char;
constexpr int WIDTH = 32768, ROW = WIDTH + 512 * sizeof(float);
static __device__ __forceinline__ float unpack(unsigned char x) {
    // E4M3FN packets contain finite values produced by the GLM wire encoder.
    unsigned mag = x & 127u;
    unsigned bits = (mag << 20) + (120u << 23);
    float value = mag < 8 ? float(mag) * 0x1p-9f : __uint_as_float(bits);
    return (x & 128u) ? -value : value;
}

// Match torch.float8_e4m3fn for finite clamped input, including signed zero.
__device__ inline unsigned char encode_fn(float x) {
    unsigned bits=__float_as_uint(x);
    unsigned sign=(bits>>24)&128;
    unsigned value=bits&0x7fffffff;
    unsigned mag;
    if(value < (121u<<23)) {
        mag=(unsigned)nearbyintf(fabsf(x)*512.f);
    } else {
        mag=((value+0x7ffffu+((value>>20)&1u))>>20) - (120u<<3);
    }
    return (unsigned char)(sign | min(126u,mag));
}

__device__ inline float scale(const u8 *row, int offset) {
    return reinterpret_cast<const float*>(row + WIDTH)[offset/64];
}
__device__ inline float restore(u8 x, float s) {
    return lo(round16(unpack(x)*s));
}

template<bool Store>
__global__ void convert(bf *x, u8 *data) {
    const int group=blockIdx.x*4+threadIdx.x/64;
    int i=group/512, d=threadIdx.x%64, j=group%512;
    u8 *row=data+i*ROW;
    int id=j*64+d;
    if constexpr(Store) {
        float v=lo(x[group*64+d]),peak=fabsf(v);
        #pragma unroll
        for(int k=32;k;k>>=1) peak=fmaxf(peak,__shfl_xor(peak,k,64));
        float s=fmaxf(peak,1.e-12f)*(1.f/448.f);
        row[id]=encode_fn(v/s);
        if(!d) reinterpret_cast<float*>(row+WIDTH)[j]=s;
    } else {
        x[group*64+d]=round16(unpack(row[id])*scale(row,id));
    }
    return;
}
extern "C" int convert8(bf* x,u8* y,int n,int pack,hipStream_t st) {
    if(n<1 || n>1280) return -1;
    if(pack) convert<true><<<n*128,256,0,st>>>(x,y);
    else convert<false><<<n*128,256,0,st>>>(x,y);
    return hipGetLastError();
}

struct FP8Pages {
    const u8 *main,*tail,*win;
    int t,n;
    __device__ inline const u8 *ptr(int i) const {
        if(i>=t) return win+(i-t)*ROW;
        if(i>=896) return tail+(i-896)*ROW;
        return main+i*ROW;
    }
};
using octet = unsigned char __attribute__((ext_vector_type(8)));
__global__ void qk8(FP8Pages pg,const bf* q,float *s,const u8 **ptrs){
    int x=threadIdx.x,base=blockIdx.x*64;
    if(blockIdx.y==64){
        if(base+x<pg.n) ptrs[base+x]=pg.ptr(base+x);
        return;
    }
    int h=(blockIdx.y+blockIdx.x*4)&63, rot=base&255;
    __shared__ octet buf[64][8];
    int r=x/8,g=x%8;
    const u8 *row=pg.ptr(base+x<pg.n?base+x:0);
    float acc=0;
    #pragma unroll 2
    for(int a=0;a<256;a+=64){
        int d=(rot+a)&255;
        float sc=scale(row,h*256+d);
        octet k[8];
        #pragma unroll
        for(int j=0;j<8;j++){
            int z=base+r+j*8;
            const u8 *src=pg.ptr(z<pg.n?z:0)+h*256+d+g*8;
            k[j]=*reinterpret_cast<const octet*>(src);
        }
        __syncthreads();
        #pragma unroll
        for(int j=0;j<8;j++) buf[r+j*8][g^r]=k[j];
        __syncthreads();
        #pragma unroll
        for(int j=0;j<8;j++){
            octet v=buf[x][(j^x)&7];
            vec u=*reinterpret_cast<const vec*>(q+h*256+d+j*8);
            #pragma unroll
            for(int i=0;i<4;i++){
                acc=__builtin_fmaf(restore(v[i*2],sc),lo(u[i]),acc);
                acc=__builtin_fmaf(restore(v[i*2+1],sc),hi(u[i]),acc);
            }
        }
    }
    if(base+x<pg.n) s[h*pg.n+base+x]=acc*0.0625f;
    return;
}
__global__ void pv8(const u8 *const *ptrs,const float *p,float *tmp,int n) {
    const int h=blockIdx.y, part=blockIdx.z;
    const int d=h*256+blockIdx.x*64+threadIdx.x;
    int length=(n/4)&~15, extra=(n/16)%4;
    int start=part*length+16*min(extra,part);
    int end=part==3?n:start+length+(part<extra?16:0);
    float acc=0;
    #pragma unroll 16
    for(int j=start;j<end;j++){
        auto row=ptrs[j];
        float v=restore(row[16384+d],scale(row,16384+d));
        acc=__builtin_fmaf(p[h*n+j],v,acc);
    }
    tmp[part*16384+d]=acc;
    return;
}
extern "C" int first8(FP8Pages pg,const bf* q,float *s,hipStream_t st,const u8**ptrs){
    if(pg.n<1024 || pg.n>=1280) return -1;
    qk8<<<dim3((pg.n+63)/64,65),64,0,st>>>(pg,q,s,ptrs);
    return hipGetLastError();
}
extern "C" int second8(FP8Pages pg,const float *p,float* tmp,bf *y,hipStream_t st,const u8**ptrs){
    pv8<<<dim3(4,64,4),64,0,st>>>(ptrs,p,tmp,pg.n);
    finish<<<128,128,0,st>>>(tmp,y,4);
    return hipGetLastError();
}
} // namespace packets
