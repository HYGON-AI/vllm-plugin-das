// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include <cstdio>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <new>
#include <vector>
namespace e = hipblaslt_ext;
using Result = hipblasLtMatmulHeuristicResult_t;
static const size_t ws = 128 * 1024 * 1024;
struct Plan {
  hipblasLtHandle_t h = nullptr;
  hipblasLtMatmulDesc_t op = nullptr;
  hipblasLtMatrixLayout_t A = nullptr, B = nullptr, C = nullptr;
  std::vector<Result> pool;
  float alpha = 1, beta = 0;

#define CHECK(x)                                                               \
  do {                                                                         \
    int rc = (x);                                                              \
    if (rc) {                                                                  \
      fprintf(stderr, "line %d rc=%d\n", __LINE__, rc);                        \
      return -__LINE__;                                                        \
    }                                                                          \
  } while (0)
  int init(int m, int n, int k, int head, void *sa, void *sb, int index,
           int ldc) {
    CHECK(hipblasLtCreate(&h));
    hipDataType ti = head ? HIP_R_16BF : HIP_R_8F_E4M3, to = HIP_R_16BF;
    CHECK(hipblasLtMatrixLayoutCreate(&A, ti, k, n, k));
    CHECK(hipblasLtMatrixLayoutCreate(&B, ti, k, m, k));
    CHECK(hipblasLtMatrixLayoutCreate(&C, to, n, m, ldc));
    CHECK(hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
#define ATTR(name, v)                                                          \
  CHECK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_##name, &v,  \
                                        sizeof(v)))
    ATTR(TRANSA, ta);
    ATTR(TRANSB, tb);
    if (!head) {
      auto mode = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
      ATTR(A_SCALE_MODE, mode);
      ATTR(B_SCALE_MODE, mode);
      ATTR(A_SCALE_POINTER, sb);
      ATTR(B_SCALE_POINTER, sa);
    }
    pool.clear();
    std::vector<Result> r;
    std::vector<int> ids{index};
    CHECK(e::getAlgosFromIndex(h, ids, r));
    for (auto &a : r) {
      size_t size = 0;
      if (e::matmulIsAlgoSupported(h, op, &alpha, A, B, &beta, C, C, a.algo,
                                   size) == HIPBLAS_STATUS_SUCCESS &&
          size <= ws && e::getIndexFromAlgo(a.algo) == index) {
        pool.push_back(a);
        need = size;
      }
    }
    return pool.size();
  }
  size_t need = 0;
  ~Plan() {
    if (op)
      hipblasLtMatmulDescDestroy(op);
    if (A)
      hipblasLtMatrixLayoutDestroy(A);
    if (B)
      hipblasLtMatrixLayoutDestroy(B);
    if (C)
      hipblasLtMatrixLayoutDestroy(C);
    if (h)
      hipblasLtDestroy(h);
  }
};
extern "C" Plan *make_plan(int m, int n, int k, int head, void *sa, void *sb,
                           int index, int ldc) {
  Plan *p = new (std::nothrow) Plan;
  if (!p)
    return nullptr;
  try {
    if (p->init(m, n, k, head, sa, sb, index, ldc) != 1) {
      delete p;
      return nullptr;
    }
    return p;
  } catch (...) {
    delete p;
    return nullptr;
  }
}
extern "C" void free_plan(Plan *p) { delete p; }
extern "C" size_t mem_plan(Plan *p) { return p->need; }
extern "C" int q27_run(Plan *p, void *x, void *w, void *y, void *scratch,
                       hipStream_t stream, void *sa, void *sb) {
  if (sa) {
    CHECK(hipblasLtMatmulDescSetAttribute(
        p->op, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb, sizeof(sb)));
    CHECK(hipblasLtMatmulDescSetAttribute(
        p->op, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa, sizeof(sa)));
  }
  return hipblasLtMatmul(p->h, p->op, &p->alpha, w, p->A, x, p->B, &p->beta, y,
                         p->C, y, p->C, &p->pool[0].algo, scratch, p->need,
                         stream);
}
