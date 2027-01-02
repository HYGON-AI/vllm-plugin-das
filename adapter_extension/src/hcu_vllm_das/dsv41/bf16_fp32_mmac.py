# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Small-M BF16xBF16 -> FP32 NT GEMM on HCU MMAC.

DeepSeek-V4 / V4.1 compressor projections run with small decode token counts
(M <= 64) per rank, where rocBLAS/hipBLASLt selects a large tile (~48-152 us).
This inline HIP MMAC kernel covers hardware-verified winning decode shapes on
gfx938 (1.26x-10.90x) and gfx936/gfx928 (1.58x-3.77x) with cos=1.0000000 and
full HIP Graph replay compatibility.
"""

from __future__ import annotations

import functools
from typing import Any

import torch

SUPPORTED_N = frozenset((256, 512, 1024, 2048))
_MMAC_ARCHES = ("gfx928", "gfx936", "gfx938")
# Hardware-verified max M per (arch_group, N) where MMAC beats torch.mm:
#   gfx938: N=256 (8.10x-10.90x), N=512 (2.42x-4.30x), N=1024 (1.26x-3.28x),
#           N=2048 M<=32 (1.27x-2.97x; M=64 regresses at 0.64x).
#   gfx936: N=256 (2.86x-3.77x), N=512 (1.58x-3.41x), N=1024 M<=32 (1.91x-2.75x;
#           M=64 regresses at 0.96x), N=2048 M<=16 (2.18x-2.90x; M>=32 regresses).
_MAX_M_BY_ARCH: dict[str, dict[int, int]] = {
    "gfx938": {256: 64, 512: 64, 1024: 64, 2048: 32},
    "gfx936": {256: 64, 512: 64, 1024: 32, 2048: 16},
    "gfx928": {256: 64, 512: 64, 1024: 32, 2048: 16},
}
MAX_M = 64
_BF16_BYTES = 2
_BUFFER_RESOURCE_RANGE_BYTES = 0x80000000

_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_bf16.h>
#include <cstdint>

typedef __hip_bfloat16 bf16_t;
typedef _Float16 hcu_half4_t __attribute__((__vector_size__(8)));
typedef short hcu_bf16_mfma_t __attribute__((__vector_size__(8)));
typedef float hcu_float4_t __attribute__((__vector_size__(16)));

struct HcuBf16x8 {
  hcu_half4_t data[2];
};

__device__ __forceinline__ void hcu_mmac_bf16(
    const hcu_half4_t& reg_a, const hcu_half4_t& reg_b, hcu_float4_t& reg_c) {
#if defined(__gfx936__) || defined(__gfx928__)
  reg_c = __builtin_amdgcn_mmac_f32_16x16x16bf16(
      *reinterpret_cast<const hcu_bf16_mfma_t*>(&reg_a),
      *reinterpret_cast<const hcu_bf16_mfma_t*>(&reg_b), reg_c);
#elif defined(__gfx938__)
  reg_c = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
      *reinterpret_cast<const hcu_bf16_mfma_t*>(&reg_a),
      *reinterpret_cast<const hcu_bf16_mfma_t*>(&reg_b), reg_c, false, false);
#elif defined(__HIP_DEVICE_COMPILE__)
  __builtin_trap();
#endif
}

// One 16-row x kNPerBlock-col tile per block; waves split K and reduce in LDS.
template <int kWarps, int kNPerBlock>
__global__ void gemm_nt_bf16_fp32(
    const bf16_t* __restrict__ a, const bf16_t* __restrict__ b,
    float* __restrict__ out, std::int32_t m, std::int32_t n, std::int32_t k) {
  constexpr std::int32_t kWaveSize = 64;
  const std::int32_t block_x = blockIdx.x;
  const std::int32_t block_y = blockIdx.y;
  const std::int32_t thread = threadIdx.x;
  const std::int32_t wave = __builtin_amdgcn_readfirstlane(thread / kWaveSize);
  const std::int32_t lane = thread % kWaveSize;
  const std::int32_t row_in_tile = lane % 16;
  const std::int32_t row_group = lane / 16;
  const std::int32_t row = block_y * 16 + row_in_tile;
  const std::int32_t col = block_x * kNPerBlock + row_in_tile;
  const std::int32_t k_offset = wave * 16 * 2 + row_group * 4 * 2;

  HcuBf16x8 a_vec = {};
  HcuBf16x8 b_vec;
  hcu_float4_t accumulator = {0, 0, 0, 0};
  const bf16_t* a_row = row < m ? a + row * k + k_offset : a;
  const bf16_t* b_row = b + col * k + k_offset;

  for (std::int32_t i = 0; i + 16 * 2 * wave < k; i += 16 * 2 * kWarps) {
    if (row < m) {
      a_vec = *reinterpret_cast<const HcuBf16x8*>(a_row + i);
    }
    b_vec = *reinterpret_cast<const HcuBf16x8*>(b_row + i);
    hcu_mmac_bf16(a_vec.data[0], b_vec.data[0], accumulator);
    hcu_mmac_bf16(a_vec.data[1], b_vec.data[1], accumulator);
  }

  extern __shared__ hcu_float4_t reduction[];
#pragma unroll
  for (std::int32_t groups = kWarps; groups > 1; groups /= 2) {
    const std::int32_t midpoint = groups / 2;
    if (row < m && wave >= midpoint && wave < groups) {
      reduction[(wave - midpoint) * 4 * 16 + row_in_tile * 4 + row_group] =
          accumulator;
    }
    __syncthreads();
    if (row < m && wave < midpoint) {
      const hcu_float4_t partial =
          reduction[wave * 4 * 16 + row_in_tile * 4 + row_group];
#pragma unroll
      for (std::int32_t i = 0; i < 4; ++i) {
        accumulator[i] += partial[i];
      }
    }
    __syncthreads();
  }

  if (row < m && wave == 0) {
    float* output = out + block_x * kNPerBlock + row * n + row_group;
#pragma unroll
    for (std::int32_t i = 0; i < 4; ++i) {
      output[i * 4] = accumulator[i];
    }
  }
}

torch::Tensor linear_bf16_fp32_mmac(torch::Tensor x, torch::Tensor w) {
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "x and w must be 2-D");
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "x and w must be CUDA tensors");
  TORCH_CHECK(x.device() == w.device(), "x and w must be on the same device");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 &&
                  w.scalar_type() == torch::kBFloat16,
              "x and w must be BF16");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(),
              "x and w must be contiguous");
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(w.size(1) == k, "x and w have incompatible K dimensions");
  TORCH_CHECK(m > 0 && m <= 64, "M must be in [1, 64], got ", m);
  TORCH_CHECK(n == 256 || n == 512 || n == 1024 || n == 2048,
              "unsupported N ", n);
  TORCH_CHECK(k > 0 && k % 128 == 0, "K must be a multiple of 128, got ", k);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto out = torch::empty({m, n}, x.options().dtype(torch::kFloat32));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const auto* a = reinterpret_cast<const bf16_t*>(x.data_ptr());
  const auto* b = reinterpret_cast<const bf16_t*>(w.data_ptr());
  auto* o = out.data_ptr<float>();
  const int mi = static_cast<int>(m), ni = static_cast<int>(n),
            ki = static_cast<int>(k);
  const unsigned blocks_y = static_cast<unsigned>((m + 15) / 16);
  const dim3 grid(static_cast<unsigned>(n / 16), blocks_y);
  hipLaunchKernelGGL((gemm_nt_bf16_fp32<4, 16>), grid, dim3(256),
                     2 * 16 * 16 * sizeof(float), stream, a, b, o, mi, ni, ki);
  C10_HIP_CHECK(hipGetLastError());
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("linear_bf16_fp32_mmac", &linear_bf16_fp32_mmac,
        "HCU MMAC small-M BF16xBF16 -> FP32 NT GEMM");
}
"""


_COMPILED_ARCHES: set[str] = set()


@functools.lru_cache(maxsize=8)
def _jit_module(arch: str = "") -> Any:
    import torch.utils.cpp_extension

    suffix = f"_{arch}" if arch else ""
    mod = torch.utils.cpp_extension.load_inline(
        name=f"hcu_vllm_linear_bf16_fp32_mmac{suffix}",
        cpp_sources="",
        cuda_sources=_SOURCE,
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )
    if arch:
        _COMPILED_ARCHES.add(arch)
    return mod


def _is_compiled(arch: str | None = None) -> bool:
    if arch:
        return arch in _COMPILED_ARCHES
    return _jit_module.cache_info().currsize > 0


def warmup(device: torch.device) -> bool:
    """Pre-compile the arch-scoped MMAC extension outside stream capture."""
    if not isinstance(device, torch.device) or device.type != "cuda":
        return False
    arch = _device_arch(device.index or 0)
    if arch not in _MAX_M_BY_ARCH:
        return False
    if _is_compiled(arch):
        return True
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return False
    _jit_module(arch)
    return True


@functools.lru_cache(maxsize=None)
def _device_arch(device_index: int) -> str:
    try:
        if not torch.cuda.is_available() or not getattr(torch.version, "hip", None):
            return ""
        props = torch.cuda.get_device_properties(device_index)
        return getattr(props, "gcnArchName", "").split(":")[0]
    except Exception:
        return ""


def supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Return whether ``x @ weight.T`` fits the hardware-verified MMAC contract."""
    if x.dim() != 2 or weight.dim() != 2 or not x.is_cuda:
        return False
    arch = _device_arch(x.device.index or 0)
    arch_limits = _MAX_M_BY_ARCH.get(arch)
    if arch_limits is None:
        return False
    m, k = x.shape
    n, weight_k = weight.shape
    max_m = arch_limits.get(n)
    if max_m is None or not (0 < m <= max_m):
        return False
    return (
        k == weight_k
        and k > 0
        and k % 128 == 0
        and m * k * _BF16_BYTES <= _BUFFER_RESOURCE_RANGE_BYTES
        and n * k * _BF16_BYTES <= _BUFFER_RESOURCE_RANGE_BYTES
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    )


def linear_bf16_fp32_mmac(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``x @ weight.T`` for BF16 [M, K] x [N, K] -> FP32 [M, N]."""
    if not supported(x, weight):
        raise ValueError("MMAC BF16-to-FP32 GEMM does not support these tensors")
    arch = _device_arch(x.device.index or 0)
    return _jit_module(arch).linear_bf16_fp32_mmac(x, weight)


__all__ = [
    "MAX_M",
    "SUPPORTED_N",
    "linear_bf16_fp32_mmac",
    "supported",
    "warmup",
]
