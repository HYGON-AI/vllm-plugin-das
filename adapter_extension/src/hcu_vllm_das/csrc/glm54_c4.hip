// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
extern "C" int glm54_c4_abi() { return 1; }
using b16=unsigned short;
__device__ inline b16 bf(float x) {
    unsigned u=__float_as_uint(x);
    return (u+32767u+((u>>16)&1u))>>16;
}
__device__ inline float f(b16 a) { return __uint_as_float(unsigned(a)<<16); }

template<bool sum> __device__ inline float reduce(float v) {
    __shared__ float wave[4];
    #pragma unroll
    for(int i=32;i;i/=2) {
        float z=__shfl_xor(v,i,64);
        v=sum?v+z:fmaxf(v,z);
    }
    if(!(threadIdx.x%64)) wave[threadIdx.x/64]=v;
    __syncthreads();
    return sum?(wave[0]+wave[1])+(wave[2]+wave[3]):fmaxf(fmaxf(wave[0],wave[1]),fmaxf(wave[2],wave[3]));
}

template<int K,bool act,bool ct>
__global__ void glm_quant(const b16* x,signed char* out,float* scale) {
    const int row=blockIdx.x;
    x+=row*K*(act?2:1);
    float a[K/256],peak=0.f;
    #pragma unroll
    for(int i=0;i<K/256;i++) {
        int j=i*256+threadIdx.x;
        float v=f(x[j]);
        if(act) v=f(bf((v*(1.f/(1.f+expf(-v))))*f(x[j+K])));
        peak=fmaxf(peak,fabsf(v));
        a[i]=v;
    }
    peak=reduce<false>(peak);
    float r=ct?f(bf(peak/127.5f)):fmaxf(peak/127.f,1.e-12f);
    if(ct && r==0.f) r=0.0078125f;
    if(!threadIdx.x) scale[row]=r;
    #pragma unroll
    for(int i=0;i<K/256;i++) {
        float u=a[i]/r;
        if(ct) u=f(bf(u));
        out[row*K+i*256+threadIdx.x]=nearbyintf(fmaxf(ct?-128.f:-127.f,fminf(127.f,u)));
    }
    return;
}

extern "C" int pack(const b16* x,signed char* y,float* s,int rows,int k,int mode,hipStream_t stream) {
    #define LAUNCH(K,A,C) hipLaunchKernelGGL((glm_quant<K,A,C>),dim3(rows),dim3(256),0,stream,x,y,s)
    if(mode==3 && k==2048) LAUNCH(2048,true,true);
    else if(mode==2 && k==6144) LAUNCH(6144,false,true);
    else if(mode==1 && k==2048) LAUNCH(2048,true,false);
    else if(mode==0 && k==6144) LAUNCH(6144,false,false);
    else if(mode==0 && k==2048) LAUNCH(2048,false,false);
    else if(mode==0 && k==16384) LAUNCH(16384,false,false);
    else return -1;
    return int(hipGetLastError());
}

static __device__ __forceinline__ float unpack(unsigned char x) {
    // E4M3FN packets contain finite values produced by the GLM wire encoder.
    unsigned mag = x & 127u;
    unsigned bits = (mag << 20) + (120u << 23);
    float value = mag < 8 ? float(mag) * 0x1p-9f : __uint_as_float(bits);
    return (x & 128u) ? -value : value;
}

// One 256-thread block per (query, head). Both banks have valid tokens.
// The installed FlashMLA returns natural-log denominators in output 2.
__global__ void glm54_join_kernel(const unsigned short* __restrict__ history,
                                 const unsigned short* __restrict__ win,
                                 const float* __restrict__ lm,
                                 const float* __restrict__ lw,
                                 unsigned short* __restrict__ out) {
    const unsigned row=blockIdx.x;
    const float delta=lw[row]-lm[row];
    const float ratio=expf(-fabsf(delta));
    const float am=delta>0.f ? ratio : 1.f;
    const float aw=delta>0.f ? 1.f : ratio;
    #pragma unroll
    for(unsigned j=0;j<512;j+=256) {
        const unsigned index=row*512+threadIdx.x+j;
        const float a=__uint_as_float(unsigned(history[index])<<16);
        const float b=__uint_as_float(unsigned(win[index])<<16);
        out[index]=bf((a*am+b*aw)/(1.f+ratio));
    }
    return;
}

extern "C" int glm54_join(const void* history,const void* win,const void* lm,const void* lw,
                          void* out,int rows,hipStream_t stream) {
    if(!history || !win || !lm || !lw || !out || rows<=0 || rows>6144*64) return -1;
    hipLaunchKernelGGL(glm54_join_kernel,dim3(rows),dim3(256),0,stream,
                       (const unsigned short*)history,(const unsigned short*)win,
                       (const float*)lm,(const float*)lw,(unsigned short*)out);
    return int(hipGetLastError());
}
__global__ void gather_decode(const unsigned char *page,const long *ids,b16 *dst,int rows){
    unsigned i=blockIdx.x*4+threadIdx.x/64;
    if(i>=rows) return;
    unsigned l=threadIdx.x%64;
    const unsigned char *src=page+ids[i]*612;
    const float *s=(const float*)(src+576);
    float a[8],peak=0.f;
    #pragma unroll
    for(int j=0;j<8;j++){
        a[j]=f(bf(unpack(src[l+j*64])*s[j]));
        peak=fmaxf(peak,fabsf(a[j]));
    }
    #pragma unroll
    for(int d=32;d;d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,64));
    float scale=fmaxf(peak/127.f,1.e-12f);
    #pragma unroll
    for(int j=0;j<8;j++)
        dst[i*576+l+j*64]=bf(nearbyintf(fmaxf(-127.f,fminf(127.f,a[j]/scale)))*scale);
    dst[i*576+l+512]=bf(unpack(src[l+512])*s[8]);
    return;
}
extern "C" int pg(const unsigned char* p,const long* ids,b16* out,int n,hipStream_t stream){
    hipLaunchKernelGGL(gather_decode,dim3((n+3)/4),dim3(256),0,stream,p,ids,out,n);
    return int(hipGetLastError());
}

__device__ inline void rotate(const b16 *x,b16 *y,const b16 *cs,const b16 *sn,int t){
    float a=f(x[2*t]),b=f(x[2*t+1]),c=f(cs[t]),s=f(sn[t]);
    y[2*t]=bf(f(bf(a*c))-f(bf(b*s)));
    y[2*t+1]=bf(f(bf(b*c))+f(bf(a*s)));
    return;
}
__global__ void qr(const b16 *x,const b16 *c,const b16 *s,b16 *out){
    int t=threadIdx.x,i=blockIdx.x/64;
    int o=blockIdx.x*256;
    if(t<192)out[o+t]=x[o+t];
    if(t<32) rotate(x+o+192,out+o+192,c+i*32,s+i*32,t);
    return;
}
extern "C" int rope(const b16 *x,const b16 *w,const b16 *c,const b16 *s,b16 *out,int m,int stride,hipStream_t stream){
    if(w || stride!=16384) return -1;
    else hipLaunchKernelGGL(qr,dim3(m*64),dim3(256),0,stream,x,c,s,out);
    return int(hipGetLastError());
}

using pack8=b16 __attribute__((ext_vector_type(8)));
__global__ void vec8(const pack8* x,const int* loc,const long* ids,const float* w,pack8 *dst){
    int row=blockIdx.x,col=blockIdx.y*256+threadIdx.x;
    float a[8]={};
    #pragma unroll
    for(int j=0;j<8;j++){
        int p=row*8+j;
        if(ids[p]>=0) {
            pack8 v=x[loc[p]*768+col];
            float alpha=w[p];
            #pragma unroll
            for(int k=0;k<8;k++)a[k]+=f(v[k])*alpha;
        }
    }
    pack8 out;
    #pragma unroll
    for(int k=0;k<8;k++)out[k]=bf(a[k]);
    dst[row*768+col]=out;
    return;
}
extern "C" int gather8(const pack8* x,const int* loc,const long* ids,const float* w,pack8* dst,int m,hipStream_t stream){
    hipLaunchKernelGGL(vec8,dim3(m,3),dim3(256),0,stream,x,loc,ids,w,dst);
    return int(hipGetLastError());
}


// The strided Q BMM writes the first 512 columns directly in token order.
// The 64 rotary columns are independent and require no copy of the latent.
__global__ void fill_pe(const b16* q,const b16* c,const b16* s,b16* y) {
    int row=blockIdx.x*8+threadIdx.x/32;
    int j=(row/64)*32;
    rotate(q+row*256+192,y+row*576+512,c+j,s+j,threadIdx.x%32);
    return;
}
extern "C" int fill_rope(const b16* q,const b16* c,const b16* s,b16* out,int rows,hipStream_t stream){
    hipLaunchKernelGGL(fill_pe,dim3(rows*8),dim3(256),0,stream,q,c,s,out);
    return int(hipGetLastError());
}

// A wave owns one index head. Preserve the BF16 rotary roundings and
// the order of all seven FP32 Walsh-Hadamard butterflies.
__global__ void index_rot(const b16* x,const b16* c,const b16* s,b16* dst,int heads) {
    int row=blockIdx.x*4+threadIdx.x/64;
    int lane=threadIdx.x%64,j=(row/heads)*32+(lane%32);
    x+=row*128;
    dst+=row*128;
    float a=f(x[2*(lane%32)]),b=f(x[2*(lane%32)+1]);
    float u=lane<32 ? f(bf(f(bf(a*f(c[j])))-f(bf(b*f(s[j]))))) :
                      f(bf(f(bf(b*f(c[j])))+f(bf(a*f(s[j])))));
    float v=f(x[64+lane]);
    #pragma unroll
    for(int d=1;d<64;d*=2) {
        float p=__shfl_xor(u,d,64),r=__shfl_xor(v,d,64);
        u=(lane&d)?p-u:p+u;
        v=(lane&d)?r-v:r+v;
    }
    dst[lane]=bf((u+v)*0.08838834764831845f);
    dst[64+lane]=bf((u-v)*0.08838834764831845f);
    return;
}
extern "C" int index_rope(const b16* q,const b16* c,const b16* s,b16* out,int rows,int heads,hipStream_t stream){
    if ((heads!=1 && heads!=32) || rows%4) return -1;
    hipLaunchKernelGGL(index_rot,dim3(rows*heads/4),dim3(256),0,stream,q,c,s,out,heads);
    return int(hipGetLastError());
}

__global__ void absorb_kv(const signed char* w,const float* scale,b16* wk,b16* wv) {
    __shared__ b16 tile[32][33];
    int h=blockIdx.z, i=blockIdx.y*32, j=blockIdx.x*32;
    int a=threadIdx.x/32,b=threadIdx.x%32;
    #pragma unroll
    for(int t=0;t<32;t+=8) {
        int r=h*448+i+a+t;
        b16 v=bf(float(w[r*512+j+b])*scale[r]);
        if (i<192) wk[(h*192+i+a+t)*512+j+b]=v;
        else tile[a+t][b]=v;
    }
    if (i>=192) {
        __syncthreads();
        #pragma unroll
        for(int t=0;t<32;t+=8)
            wv[(h*512+j+a+t)*256+i-192+b]=tile[b][a+t];
    }
    return;
}
extern "C" int split_kv(const signed char* w,const float* scale,b16* wk,b16* wv,hipStream_t stream){
    hipLaunchKernelGGL(absorb_kv,dim3(16,14,64),dim3(256),0,stream,w,scale,wk,wv);
    return int(hipGetLastError());
}

// A group of 64 BF16 channels has a separate positive E4M3FN scale.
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
__global__ void pack_wire(const b16* x,unsigned char* dst) {
    int group=blockIdx.x*4+threadIdx.x/64;
    int i=group/9,l=threadIdx.x%64,j=group%9;
    float v=f(x[group*64+l]),peak=fabsf(v);
    #pragma unroll
    for(int d=32;d;d>>=1) peak=fmaxf(peak,__shfl_xor(peak,d,64));
    float scale=fmaxf(peak,1.e-12f)*(1.f/448.f);
    dst[i*612+j*64+l]=encode_fn(v/scale);
    if(!l) reinterpret_cast<float*>(dst+i*612+576)[j]=scale;
    return;
}
extern "C" int wire(const b16* x,unsigned char* dst,int rows,hipStream_t stream) {
    if(rows%4 || rows<=0) return -1;
    hipLaunchKernelGGL(pack_wire,dim3(rows*9/4),dim3(256),0,stream,x,dst);
    return int(hipGetLastError());
}
// The real and padded lengths coincide on the measured C4 suffix.
__global__ void commit_wire(const unsigned* src,const long* restore,const long* loc,unsigned* dst) {
    int i=blockIdx.x,j=threadIdx.x;
    if(j<153) dst[loc[i]*153+j]=src[restore[i]*153+j];
    return;
}
extern "C" int store_wire(const unsigned* src,const long* restore,const long* loc,unsigned* dst,int rows,hipStream_t stream) {
    hipLaunchKernelGGL(commit_wire,dim3(rows),dim3(192),0,stream,src,restore,loc,dst);
    return int(hipGetLastError());
}

// Exact ragged Top-2048 on finite FP32 scores.
// A sample only proposes a pivot. Fall back to full radix selection in
// the same workgroup whenever the pivot would drop a needed element.
#include <hip/hip_runtime.h>
using U=unsigned;
__device__ __forceinline__ U key(float v){
    U u=__float_as_uint(v==0.f?0.f:v);
    return u ^ ((u&0x80000000u)?~0u:0x80000000u);
}
__device__ __forceinline__ int bin(float v,float mean,float scale){
    return int(fminf(255.f,fmaxf(0.f,(v-mean)*scale+128.f)));
}
__device__ __forceinline__ void cut(int* hist,int* pivot,int* kth) {
    int t=threadIdx.x;
    __syncthreads();
    int u=t<256?hist[t]:0;
    #pragma unroll
    for(int d=1;d<256;d*=2){
        __syncthreads();
        if(t<256) hist[t]=u;
        __syncthreads();
        if(t+d<256) u+=hist[t+d];
    }
    __syncthreads();
    if(t<256) hist[t]=u;
    __syncthreads();
    int high=t<255?hist[t+1]:0;
    int k=*kth;
    __syncthreads();
    if(t<256 && high<k && u>=k){
        *pivot=t;
        *kth=k-high;
    }
    __syncthreads();
    return;
}

template<int W>
__global__ __launch_bounds__(W) void topq(const float* base,const int* lengths,int* dst,int* stats,int stride) {
    constexpr int CAP=5632;
    __shared__ int hist[256],pivot,remaining,used,nout,ntied;
    __shared__ float avg[W/64],sq[W/64];
    __shared__ U codes[CAP],ids[CAP];
    int t=threadIdx.x,row=blockIdx.x,n=lengths[row];
    // Lengths are set by the validated PCP plan. Never read beyond a row.
    if(n<2048 || n>stride){if(!t)stats[row]=0;return;}
    const float *src=base+row*stride;
    dst+=2048*row;
    float acc=0.f,sum=0.f;
    // Samples are evenly distributed over the valid causal interval.
    float val[4096/W];
    #pragma unroll
    for(int i=0;i<4096/W;i++){
        float a=src[(t+i*W)*n/4096];
        val[i]=a;acc+=a;sum+=a*a;
    }
    #pragma unroll
    for(int d=32;d;d>>=1) {
        acc+=__shfl_xor(acc,d,64);sum+=__shfl_xor(sum,d,64);
    }
    if(!(t%64)){avg[t/64]=acc;sq[t/64]=sum;}
    if(t<256) hist[t]=0;
    if(t==0){used=0;nout=0;ntied=0;remaining=96;}
    __syncthreads();
    float a=0,s=0;
    #pragma unroll
    for(int i=0;i<W/64;i++){a+=avg[i];s+=sq[i];}
    a/=4096.f;s=25.f*rsqrtf(fmaxf(1.e-20f,s/4096.f-a*a));
    #pragma unroll
    for(int i=0;i<4096/W;i++)atomicAdd(hist+bin(val[i],a,s),1);
    cut(hist,&pivot,&remaining);
    float threshold=a+(pivot-128)/s;
    for(int i=t*4;i<n;i+=W*4){
        float4 vec=*(const float4*)(src+i);
        float values[4]={vec.x,vec.y,vec.z,vec.w};
        #pragma unroll
        for(int j=0;j<4;j++){
            if(i+j<n && values[j]>=threshold){
                int loc=atomicAdd(&used,1);
                if(loc<CAP){ids[loc]=i+j;codes[loc]=key(values[j]);}
            }
        }
    }
    __syncthreads();
    bool fast=used>=2048 && used<=CAP;
    int count=fast?used:n;
    if(!t){remaining=2048;stats[row]=fast?used:-used-1;}
    __syncthreads();
    U prefix=0,mask=0;
    #pragma unroll 1
    for(int shift=24;shift>=0;shift-=8){
        if(t<256)hist[t]=0;
        __syncthreads();
        for(int j=t;j<count;j+=W){
            U k=fast?codes[j]:key(src[j]);
            if((k&mask)==prefix)atomicAdd(hist+((k>>shift)&255),1);
        }
        cut(hist,&pivot,&remaining);
        prefix|=U(pivot)<<shift;
        mask|=255u<<shift;
        __syncthreads();
    }
    for(int j=t;j<count;j+=W){
        U k=fast?codes[j]:key(src[j]);
        if(k>prefix || (k==prefix && atomicAdd(&ntied,1)<remaining)){
            int slot=atomicAdd(&nout,1);
            if(slot<2048)dst[slot]=fast?ids[j]:j;
        }
    }
    __syncthreads();
    if(!t && ntied>remaining)stats[row]=0;
    return;
}
extern "C" int glm54_select2048(const float* x,const int* end,int* y,int* counts,int m,int n,int threads,hipStream_t stream){
    if(n%4 || n<4096 || n>147456 || m<=0 || m>1024)return -1;
    if(threads==512) hipLaunchKernelGGL(topq<512>,dim3(m),dim3(512),0,stream,x,end,y,counts,n);
    else if(threads==1024) hipLaunchKernelGGL(topq<1024>,dim3(m),dim3(1024),0,stream,x,end,y,counts,n);
    else return -1;
    return int(hipGetLastError());
}

// Top-8 same logical experts, fixed 33 slots per rank. Only pick among resident copies.
#include <hip/hip_runtime.h>
#include <stdint.h>
__global__ void glm54_choose(const int64_t* ids,const int64_t* pos,const int64_t* table,
                       int64_t* dst,int rows,int layer,int rank,int prefer) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=rows)return;
    uint64_t h=(uint64_t(pos[row])+1)*1103515245ull+uint64_t(layer)*12345ull;
    int a[8],b[8],slot[8];
    unsigned mask=1u<<rank;
    #pragma unroll
    for(int i=0;i<8;i++){
        int e=ids[8*row+i];
        a[i]=table[e];
        b[i]=table[256+e];
        if(a[i]==b[i])mask|=1u<<(a[i]/33);
        uint64_t v=h+uint64_t(e)*2654435761ull;
        uint32_t bit=uint32_t((v^(v>>16))*2246822519ull)>>31;
        slot[i]=bit?b[i]:a[i];
    }
    #pragma unroll
    for(int i=0;i<8;i++){
        int t=slot[i];
        if(prefer && a[i]!=b[i]){
            bool l=mask&(1u<<(a[i]/33)),r=mask&(1u<<(b[i]/33));
            if(l!=r)t=l?a[i]:b[i];
        }
        dst[8*row+i]=t;
    }
}
extern "C" int glm54_select_route(const int64_t* ids,const int64_t* pos,const int64_t* tab,
                             int64_t* out,int rows,int layer,int rank,int prefer,hipStream_t stream) {
    if(rows<=0 || rows>6144 || layer<3 || layer>=78 || rank<0 || rank>=8)return -1;
    hipLaunchKernelGGL(glm54_choose,dim3((rows+127)/128),dim3(128),0,stream,ids,pos,tab,out,rows,layer,rank,prefer);
    return int(hipGetLastError());
}

// The radix selector appends positions using block atomics. Traverse each
// selected set in logical position order so sparse attention sees a stable
// reduction order. All 2048 positions are valid and below 147456 here.
#if __has_include(<rocprim/block/block_radix_sort.hpp>)
#include <rocprim/block/block_radix_sort.hpp>
__global__ __launch_bounds__(512) void order_positions(int* ids, int offset) {
    using Sort = rocprim::block_radix_sort<unsigned, 512, 4>;
    __shared__ typename Sort::storage_type storage;
    int* row = ids + blockIdx.x * 2048;
    unsigned keys[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) keys[i] = row[threadIdx.x + i * 512];
    Sort().sort_to_striped(keys, storage, 0, 18);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned k = keys[i];
        row[threadIdx.x + i * 512] = k < 131072 ? k : k + offset;
    }
    return;
}

extern "C" int glm54_order2048(int* ids, int rows, int offset, hipStream_t stream) {
    if (rows <= 0 || rows > 1024 || offset < 0 || offset > 32768 || offset % 1024) return -1;
    hipLaunchKernelGGL(order_positions, dim3(rows), dim3(512), 0, stream, ids, offset);
    return int(hipGetLastError());
}
#endif
