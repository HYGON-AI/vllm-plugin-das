// DTK 26.10 gfx938. BF16 K page [4,4,16,2,4], BF16 Q uses 16 heads as a page.
// Lane = 16 * k_quartet + token. The LIT accumulator holds four adjacent heads.
#include <hip/hip_runtime.h>
using F = float __attribute__((ext_vector_type(4)));
using Pair = float __attribute__((ext_vector_type(2)));
using H = short __attribute__((ext_vector_type(4)));
struct alignas(16) V { H a,b; };
struct Tile { V v[4]; };

#define U _Pragma("unroll")
#define D __device__ __forceinline__

D Tile load(const V* p, int i, int x) {
    Tile t;
    U for(int j=0;j<4;++j) t.v[j]=p[256LL*i+64*j+x];
    return t;
}
D float relu(float x) {
    float y;
    asm("v_max_f32 %0, 0, %1":"=v"(y):"v"(x));
    return y;
}
D F dot(H a,H b,F c) {
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a,b,c,true,false);
}
D F init(H a,H b) {
    // All first MMACs may read the same zero vector independently.
    F c, zero={};
    asm("v_mmac_f32_16x16x16_bf16 %0, %1, %2, %3 lit" : "=v"(c):"v"(a),"v"(b),"v"(zero));
    return c;
}
D Pair pair(F a,F u) {
    // Preserve the reference's rounded mul followed by FMA for (0,2) and (1,3).
    Pair z;
    asm("v_pk_mul_f32 %0, %1, %2" : "=v"(z):"v"(a.zw),"v"(u.zw));
    asm("v_pk_fma_f32 %0, %1, %2, %0" : "+v"(z):"v"(a.xy),"v"(u.xy));
    return z;
}
D float reduce(F a,F b,F u,F v) {
    U for(int j=0;j<4;++j) {a[j]=relu(a[j]); b[j]=relu(b[j]);}
    Pair z=pair(a,u)+pair(b,v);
    float s=z.x+z.y;
    return s+__shfl_xor(s,32);
}

// The original single-row Triton path contracts the first head XOR differently.
D float single(F a,F w) {
    U for(int j=0;j<4;j++){
        float y=relu(a[j]);
        float z=__shfl_xor(fmaf(y,w[j],__shfl_xor(y*w[j],32)),32);
        a[j]=z+__shfl_xor(z,16);
    }
    return (a.x+a.z)+(a.y+a.w);
}

#define ARGS const V* __restrict__ q, const V* __restrict__ p, const F* __restrict__ w, \
    const int* __restrict__ t, const long* __restrict__ pos, float* __restrict__ out, \
    const long* __restrict__ owner, int stride
template<int N, int S> __global__ __launch_bounds__(64) void dsa10(ARGS) {
    static_assert(N%(16*S)==0);
    int g=blockIdx.y, x=threadIdx.x;
    int start=blockIdx.x*S;
    t+=g*4*stride; pos+=g*4; out+=g*4*N; owner+=g*4;
    if(owner[0]<0 || owner[0]!=owner[1] || owner[0]!=owner[2] || owner[0]!=owner[3]) {
        // Independent histories, including padded rows. No host decision during replay.
        #pragma unroll 1
        for(int row=0;row<4;row++) {
            int head=g*8+row*2;
            Tile qa=load(q,head,x), qb=load(q,head+1,x);
            F u=w[4*head+x/16], v=w[4*head+4+x/16];
            int last=pos[row];
            #pragma unroll 1
            for(int i=0;i<S;i++){
                int id=(start+i)*16+x%16;
                float z=-INFINITY;
                if((start+i)*16<=last){
                    Tile k=load(p,t[row*stride+start+i],x);
                    F a={},b={};
                    U for(int j=0;j<4;j++){
                        a=dot(k.v[j].a,qa.v[j].a,a);
                        b=dot(k.v[j].a,qb.v[j].a,b);
                        a=dot(k.v[j].b,qa.v[j].b,a);
                        b=dot(k.v[j].b,qb.v[j].b,b);
                    }
                    z=single(a,u)+single(b,v);
                }
                if(x<16) out[row*N+id]=id<=last?z:-INFINITY;
            }
        }
        return;
    }
    int last=pos[x/16];
    int end=max(max(pos[0],pos[1]),max(pos[2],pos[3]));
    int limit=(end>>4)-start;
    int bl[S];
    U for(int j=0;j<S;j++) bl[j]=t[start+j];
    if(limit<S-1){
        U for(int j=0;j<S;j++) if(j>limit) bl[j]=0;
    }
    Tile Q[8]; F W[8];
    U for(int h=0;h<8;h++){
        Q[h]=load(q,g*8+h,x);
        W[h]=w[g*32+4*h+x/16];
    }
    Tile next=load(p,bl[0],x);
    U for(int i=0;i<S;i++){
        Tile k=next;
        if(i+1<S) next=load(p,bl[i+1],x);
        F a[8];
        U for(int j=0;j<4;j++){
            U for(int h=0;h<8;h++) a[h]=j?dot(k.v[j].a,Q[h].v[j].a,a[h]):init(k.v[j].a,Q[h].v[j].a);
            U for(int h=0;h<8;h++) a[h]=dot(k.v[j].b,Q[h].v[j].b,a[h]);
        }
        int id=(start+i)*16+x%16;
        float y[4];
        U for(int h=0;h<4;h++) y[h]=reduce(a[h*2],a[h*2+1],W[h*2],W[h*2+1]);
        float e=x<32?y[0]:y[2],o=x<32?y[1]:y[3];
        e+=__shfl_xor(e,16); o+=__shfl_xor(o,16);
        float z=x&16?o:e;
        out[(x/16)*N+id]=id<=last?z:-INFINITY;
        __builtin_amdgcn_sched_barrier(0);
    }
    return;
}
extern "C" int launch_v2(ARGS,int n,int m,hipStream_t stream) {
    if(m<4 || m>64 || m%4) return -2;
#define RUN(N,S) case N: dsa10<N,S><<<dim3(N/(16*S),m/4),64,0,stream>>>(q,p,w,t,pos,out,owner,stride);break
    if(n==5120 && m==4){
        dsa10<5120,2><<<dim3(160,1),64,0,stream>>>(q,p,w,t,pos,out,owner,stride);
        return hipGetLastError();
    }
    switch(n){ RUN(5120, 4); RUN(66560, 10); RUN(132096, 8); RUN(148480, 10); default: return -1; }
#undef RUN
    return hipGetLastError();
}

// Only the new keys and current query heads are rearranged.
extern "C" __global__ void prepare(const H* __restrict__ query, const H* __restrict__ key,
                                     const long* __restrict__ slot, V* qp, V* kp, int m) {
    int id=blockIdx.x*64+threadIdx.x;
    bool is_q=id<m*32*16;
    int row=(is_q?id:id-m*32*16)/16;
    int phase=id%16/4, quartet=id%4;
    const H* src=(is_q?query:key)+row*32+phase*8+quartet;
    long tok=is_q?row:slot[row];
    long off=(tok/16)*256+phase*64+quartet*16+tok%16;
    (is_q?qp:kp)[off]=V{src[0],src[4]};
    return;
}
extern "C" int update_v2(int m,const H* query,const H* key,const long* slot,V* qp,V* kp,hipStream_t stream) {
    if(m<4 || m>64 || m%4) return -2;
    prepare<<<m*33/4,64,0,stream>>>(query,key,slot,qp,kp,m);
    return hipGetLastError();
}

extern "C" int glm54_hs_dsa10_abi() { return 1; }
