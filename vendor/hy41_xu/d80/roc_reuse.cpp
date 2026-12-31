#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#include <algorithm>
#include <vector>
#include <new>
struct Plan {
    rocblas_handle h{};
    int N=1,K=1,m=1; rocblas_datatype elt=rocblas_datatype_bf16_r;
    static constexpr auto bf=rocblas_datatype_bf16_r, fp=rocblas_datatype_f32_r;
    float alpha=1, beta=0; rocblas_operation op=rocblas_operation_none;
    ~Plan(){if(h)rocblas_destroy_handle(h);}
    void configure(int rows,int pack,int n,int k,int kind){m=rows;N=n;K=k;elt=kind?fp:bf;op=pack?rocblas_operation_none:rocblas_operation_transpose;}
#define GEMM_ARGS h,op,rocblas_operation_none,N,m,K,&alpha,w,elt,lda,x,elt,K,&beta,y,elt,N,y,elt,N,fp
    int query(void*w,void*x,void*y,int*lst,int*len){int lda=op==rocblas_operation_none?N:K;return rocblas_gemm_ex_get_solutions(GEMM_ARGS,rocblas_gemm_algo_standard,0,lst,len);}
    int launch(void*w,void*x,void*y,int idx){int lda=op==rocblas_operation_none?N:K;return (rocblas_gemm_ex)(GEMM_ARGS,idx<0?rocblas_gemm_algo_standard:rocblas_gemm_algo_solution_index,idx<0?0:idx,0);}
#undef GEMM_ARGS
};
extern "C" int d74_create(void **p,int rows,int pack,int N,int K,int kind,void*workspace,size_t bytes,hipStream_t st){
 auto q=new(std::nothrow)Plan();if(!q)return -2; int err=rocblas_create_handle(&q->h); if(!err)err=rocblas_set_stream(q->h,st); if(!err)err=rocblas_set_workspace(q->h,workspace,bytes); if(err){delete q;return err;} q->configure(rows,pack,N,K,kind);*p=q;return 0;
}
extern "C" int d74_reconfigure(Plan*q,int rows,int pack,int N,int K,int kind){if(!q)return 1;q->configure(rows,pack,N,K,kind);return 0;}
extern "C" int d74_query(Plan*q,void*w,void*x,void*y,int*lst,int*len){return q->query(w,x,y,lst,len);}
extern "C" int d74_run(Plan*q,void*w,void*x,void*y,int idx){return q->launch(w,x,y,idx);}
extern "C" void d74_close(Plan*q){delete q;}
