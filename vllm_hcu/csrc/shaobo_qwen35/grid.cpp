// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "q4.h"
extern "C" int q27_compute4(int id, const float *norm, const float *gate,
                            const U *v, const int *ix, const int *acc,
                            const int *cu, float *st, U *out, int pitch,
                            int stride, int batch, int slots,
                            hipStream_t stream) {
  switch (id) {
  case 7:
    return launch_q4<16, 2, true>(norm, gate, v, ix, acc, cu, st, out, pitch,
                                  stride, batch, slots, stream);
  default:
    return -1;
  }
}
