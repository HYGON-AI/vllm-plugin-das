#include <hip/hip_runtime.h>
#include <stdint.h>
// A dedicated mailbox per source, no cross-device read-modify-write.
// Two disjoint phases: round r+1 cannot reuse a phase before all ranks passed r.
extern "C" __global__ void handshake(const uint64_t* peers,int rank,int phase,unsigned* seq){
    int i=threadIdx.x;
    unsigned expect=seq[phase]+1;
    __syncthreads();
    if(i==0) seq[phase]=expect;
    __threadfence_system();
    if(i<8) {
        auto dst=reinterpret_cast<unsigned*>(peers[i])+phase*16+rank;
        __hip_atomic_store(dst,expect,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
    }
    auto local=reinterpret_cast<unsigned*>(peers[rank])+phase*16+i;
    for(int j=0;j<200000000;j++){
        bool ready=i>=8 || __hip_atomic_load(local,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)==expect;
        if(__all(ready)){__threadfence_system();return;}
        __builtin_amdgcn_s_sleep(1);
    }
    __builtin_trap();
}
extern "C" int gate(const uint64_t* peers,int rank,int phase,unsigned* seq,hipStream_t stream){
    handshake<<<1,64,0,stream>>>(peers,rank,phase,seq);
    return hipGetLastError();
}

extern "C" int glm54_fence_abi() { return 1; }
