#include <hip/hip_runtime.h>
#include <stdint.h>
using I=int64_t;
template<int L,int B,bool JOIN>
__global__ void hsread(const uint4*const* host, const uint4* tail,uint4* hot,const I* owner,const bool* first,const int* side,const I* ids,const int* match,uint4* out,const uint4* window,const I* rows,int stride){
    int q=blockIdx.y,i=blockIdx.x*(B/L)+threadIdx.x/L,c=threadIdx.x%L;
    constexpr int W=JOIN?2176:2048;
    int lane=owner[q];
    const uint4* ptr=nullptr;
    int target=-1;
    if(lane>=0){
        if(JOIN&&i>=2048)ptr=window+36*rows[q*128+i-2048];
        else{
            int s=side[lane],m=match[q*2048+i];
            I at=ids[q*2048+i];
            if(at>=0&&at<(stride-1))ptr=m>=0?hot+36*((lane*2+s)*2048+m):*host+36*(lane*stride+at);
            else if(at>=(stride-1)&&at<(stride+1027))ptr=tail+36*(lane*1028+at-(stride-1));
            if(!JOIN&&first[q])target=36*((lane*2+1-s)*2048+i);
        }
    }
    uint4 v[(36+L-1)/L];
    #pragma unroll
    for(int j=0;j<(36+L-1)/L;j++)v[j]=ptr&&c+j*L<36?ptr[c+j*L]:uint4{};
    #pragma unroll
    for(int j=0;j<(36+L-1)/L;j++)if(c+j*L<36){
        out[(q*W+i)*36+c+j*L]=v[j];
        if(!JOIN&&target>=0)hot[target+c+j*L]=v[j];
    }
    return;
}
extern "C" int hs_read_v2(int stride,int l,int b,int join,int n, const uint4*const* host,const uint4* tail,uint4* hot,const I* owner,const bool* first,const int* side,const I* ids,const int* match,uint4* out,const uint4* window,const I* rows,hipStream_t st){
#define RUN(L,B) if(l==L&&b==B){if(join)hsread<L,B,true><<<dim3(2176*L/B,n),B,0,st>>>(host,tail,hot,owner,first,side,ids,match,out,window,rows,stride);else hsread<L,B,false><<<dim3(2048*L/B,n),B,0,st>>>(host,tail,hot,owner,first,side,ids,match,out,window,rows,stride);return hipGetLastError();}
#define AB(L) RUN(L,64) RUN(L,128) RUN(L,256)
    AB(4) AB(8) AB(16) AB(32)
    return -1;
}

// Short device-resident histories need neither a reverse lookup nor a hot copy.
template<int L,bool SWA>
__global__ void direct(const uint4*const* bank,const uint4* tail,const I* owners,const I* ids,
                       uint4* out,const uint4* window,const I* rows,int stride) {
    constexpr int W=SWA?2176:2048;
    int q=blockIdx.y,i=blockIdx.x*(256/L)+threadIdx.x/L,c=threadIdx.x%L;
    int lane=owners[q];
    const uint4* src=nullptr;
    if(lane>=0) {
        if(SWA && i>=2048)src=window+36*rows[128*q+i-2048];
        else {
            I x=ids[q*2048+i];
            if(x>=0 && x<stride-1)src=(*bank)+36*(lane*stride+x);
            else if(x>=stride-1 && x<stride+1027)src=tail+36*(lane*1028+x-stride+1);
        }
    }
    uint4 v[(36+L-1)/L];
    #pragma unroll
    for(int j=0;j<(36+L-1)/L;j++)v[j]=(src && c+j*L<36)?src[c+j*L]:uint4{};
    #pragma unroll
    for(int j=0;j<(36+L-1)/L;j++)if(c+j*L<36)out[36*(q*W+i)+c+j*L]=v[j];
}
extern "C" int hs_device(int stride,int l,int join,int n,const uint4*const* bank,const uint4* tail,
    const I* owners,const I* ids,uint4* out,const uint4* window,const I* rows,hipStream_t st){
#define DIRECT(L) if(l==L){if(join)direct<L,true><<<dim3(2176*L/256,n),256,0,st>>>(bank,tail,owners,ids,out,window,rows,stride);else direct<L,false><<<dim3(2048*L/256,n),256,0,st>>>(bank,tail,owners,ids,out,window,rows,stride);return hipGetLastError();}
    DIRECT(4) DIRECT(8) DIRECT(16) DIRECT(32)
    return -1;
}

extern "C" int glm54_hsread_abi() { return 1; }
