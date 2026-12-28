// Private diagnostic bridge. Preserve the observed head-interleaved strides.
// No package patch, tensor conversion, custom arithmetic, or global override.
#include <rocblas/rocblas.h>
#include <rocblas/internal/rocblas-beta.h>

extern "C" int bbh_create(void** out) {
    return static_cast<int>(rocblas_create_handle(reinterpret_cast<rocblas_handle*>(out)));
}

extern "C" int bbh_destroy(void* handle) {
    return static_cast<int>(rocblas_destroy_handle(reinterpret_cast<rocblas_handle>(handle)));
}

extern "C" int bbh_stream(void* handle, void* stream) {
    return static_cast<int>(rocblas_set_stream(reinterpret_cast<rocblas_handle>(handle),
                                              reinterpret_cast<hipStream_t>(stream)));
}

extern "C" int bbh_solutions(void* handle, void* weight, void* input, void* output,
                              int queries, int heads, int* solutions, int* count) {
    if (queries <= 0 || (heads != 32 && heads != 64)) return -1;
    const float alpha=1.0f, beta=0.0f;
    return static_cast<int>(rocblas_gemm_strided_batched_ex_get_solutions(
        reinterpret_cast<rocblas_handle>(handle), rocblas_operation_transpose,
        rocblas_operation_none, 256, queries, 512, &alpha,
        weight, rocblas_datatype_bf16_r, 512, 229376,
        input, rocblas_datatype_bf16_r, heads*512, 512,
        &beta, output, rocblas_datatype_bf16_r, heads*256, 256,
        output, rocblas_datatype_bf16_r, heads*256, 256,
        heads, rocblas_datatype_f32_r, rocblas_gemm_algo_standard,
        rocblas_gemm_flags_none, solutions, count));
}

extern "C" int bbh_run(void* handle, void* weight, void* input, void* output,
                        int queries, int heads, int solution, int explicit_index) {
    if (queries <= 0 || (heads != 32 && heads != 64)) return -1;
    const float alpha=1.0f, beta=0.0f;
    return static_cast<int>(rocblas_gemm_strided_batched_ex(
        reinterpret_cast<rocblas_handle>(handle), rocblas_operation_transpose,
        rocblas_operation_none, 256, queries, 512, &alpha,
        weight, rocblas_datatype_bf16_r, 512, 229376,
        input, rocblas_datatype_bf16_r, heads*512, 512,
        &beta, output, rocblas_datatype_bf16_r, heads*256, 256,
        output, rocblas_datatype_bf16_r, heads*256, 256,
        heads, rocblas_datatype_f32_r,
        explicit_index ? rocblas_gemm_algo_solution_index : rocblas_gemm_algo_standard,
        solution, rocblas_gemm_flags_none));
}

// MLA Query-side absorption: [H,Q,192] * [H,192,512]. Input
// keeps the 64 RoPE columns, output keeps 64 reserved RoPE columns.
extern "C" int bbh_query_solutions(void* handle, void* weight, void* input, void* output,
                                   int queries, int heads, int* solutions, int* count) {
    if (queries <= 0 || (heads != 32 && heads != 64)) return -1;
    const float alpha=1.0f, beta=0.0f;
    return static_cast<int>(rocblas_gemm_strided_batched_ex_get_solutions(
        reinterpret_cast<rocblas_handle>(handle), rocblas_operation_none,
        rocblas_operation_none, 512, queries, 192, &alpha,
        weight, rocblas_datatype_bf16_r, 512, 229376,
        input, rocblas_datatype_bf16_r, heads*256, 256,
        &beta, output, rocblas_datatype_bf16_r, heads*576, 576,
        output, rocblas_datatype_bf16_r, heads*576, 576,
        heads, rocblas_datatype_f32_r, rocblas_gemm_algo_standard,
        rocblas_gemm_flags_none, solutions, count));
}

extern "C" int bbh_query_run(void* handle, void* weight, void* input, void* output,
                             int queries, int heads, int solution, int explicit_index) {
    if (queries <= 0 || (heads != 32 && heads != 64)) return -1;
    const float alpha=1.0f, beta=0.0f;
    return static_cast<int>(rocblas_gemm_strided_batched_ex(
        reinterpret_cast<rocblas_handle>(handle), rocblas_operation_none,
        rocblas_operation_none, 512, queries, 192, &alpha,
        weight, rocblas_datatype_bf16_r, 512, 229376,
        input, rocblas_datatype_bf16_r, heads*256, 256,
        &beta, output, rocblas_datatype_bf16_r, heads*576, 576,
        output, rocblas_datatype_bf16_r, heads*576, 576,
        heads, rocblas_datatype_f32_r,
        explicit_index ? rocblas_gemm_algo_solution_index : rocblas_gemm_algo_standard,
        solution, rocblas_gemm_flags_none));
}
