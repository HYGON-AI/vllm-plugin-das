#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#include <algorithm>
#include <vector>
#include <new>

struct Plan {
    rocblas_handle h{};
    int N, K; rocblas_datatype elt;
    static constexpr auto bf=rocblas_datatype_bf16_r, fp=rocblas_datatype_f32_r;
    int m=0, lda=0;
    float alpha=1, beta=0;
    rocblas_operation op;
    ~Plan(){if(h)rocblas_destroy_handle(h);}
#define GEMM_ARGS h,op,rocblas_operation_none,N,m,K,&alpha,w,elt,lda,x,elt,K,&beta,y,elt,N,y,elt,N,fp
    int query(void*w,void*x,void*y,int*lst,int*len){
        return rocblas_gemm_ex_get_solutions(GEMM_ARGS,rocblas_gemm_algo_standard,0,lst,len);
    }
    int launch(void*w,void*x,void*y,int idx){
        return (rocblas_gemm_ex)(GEMM_ARGS,idx<0?rocblas_gemm_algo_standard:rocblas_gemm_algo_solution_index,idx<0?0:idx,0);
    }
#undef GEMM_ARGS
};
extern "C" int d74_create(void **p,int rows,int pack,int N,int K,int kind,void*workspace,size_t bytes,hipStream_t st){
    if(rows<1||rows>128||N<1||K<1)return -1;
    auto q=new(std::nothrow)Plan();if(!q)return -2;
    int err=rocblas_create_handle(&q->h);
    if(!err)err=rocblas_set_stream(q->h,st);
    if(!err)err=rocblas_set_workspace(q->h,workspace,bytes);
    if(err){delete q;return err;}
    q->N=N;q->K=K;q->elt=kind?Plan::fp:Plan::bf;q->m=rows;q->op=pack?rocblas_operation_none:rocblas_operation_transpose;q->lda=pack?N:K;
    *p=q;return 0;
}
extern "C" int d74_query(Plan*q,void*w,void*x,void*y,int*lst,int*len){return q->query(w,x,y,lst,len);}
extern "C" int d74_run(Plan*q,void*w,void*x,void*y,int idx){return q->launch(w,x,y,idx);}
extern "C" void d74_close(Plan*q){delete q;}
