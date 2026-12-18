# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 CT dense INT8 projection for concrete decode rows 1..4.

Retain native activation quantization, loaded INT8 weights/channel scales and
native scaled-MM fallback. Dispatch lives inside an opaque op so broad symbolic
prefill ranges cannot freeze a decode-only implementation.
"""
import os
from collections import Counter
import torch
import triton
import triton.language as tl
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel
from vllm.utils.torch_utils import direct_register_custom_op
from .low_latency_int8_packed import _dot4

_calls = Counter()


@triton.jit
def _gfx936_dense_packed(Q, W, QS, WS, Y, N: tl.constexpr, K: tl.constexpr,
                         M: tl.constexpr, BN: tl.constexpr,
                         NATIVE_EPILOGUE: tl.constexpr = False):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, K // 4)
    w = tl.load(W + n[:, None] * (K // 4) + k[None, :], n[:, None] < N, 0)
    ws = tl.load(WS + n, n < N, 0)
    for m in tl.static_range(M):
        q = tl.load(Q + m * (K // 4) + k)
        acc = tl.sum(_dot4(w, q[None, :]), axis=1).to(tl.float32)
        qs = tl.load(QS + m)
        if NATIVE_EPILOGUE:
            value = acc * (qs * ws)
        else:
            value = (acc * qs) * ws
        tl.store(Y + m * N + n, value, n < N)


@triton.jit
def _gfx936_dense_mmac(Q, W, QS, WS, Y, M: tl.constexpr, N: tl.constexpr,
                       K: tl.constexpr, BN: tl.constexpr,
                       NATIVE_EPILOGUE: tl.constexpr = False):
    rows = tl.arange(0, 16)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    kk = tl.arange(0, 256)
    acc = tl.zeros((16, BN), tl.int32)
    for base in range(0, K, 256):
        q = tl.load(Q + rows[:, None] * K + base + kk[None, :], rows[:, None] < M, 0)
        w = tl.load(W + cols[None, :] * K + base + kk[:, None], cols[None, :] < N, 0)
        acc += tl.dot(q, w)
    qs = tl.load(QS + rows, rows < M, 0)
    ws = tl.load(WS + cols, cols < N, 0)
    if NATIVE_EPILOGUE:
        value = acc.to(tl.float32) * (qs[:, None] * ws[None, :])
    else:
        value = (acc.to(tl.float32) * qs[:, None]) * ws[None, :]
    tl.store(Y + rows[:, None] * N + cols[None, :], value,
             (rows[:, None] < M) & (cols[None, :] < N))


def _profile(m, k, n):
    if not 1 <= m <= 4:
        return None
    if k == 2048 and n in (9216, 12288):
        return ('packed', 4, 2) if m == 1 else ('mmac', 64 if n == 9216 else 32, 4)
    if k == 2048 and n == 1024 and m <= 2:
        return ('packed', 4, 2)
    if k == 512 and n == 2048:
        return ('packed', 8, 1) if m == 1 else ('mmac', 32, 4)
    return None


def dense_mm(q: torch.Tensor, w: torch.Tensor, qs: torch.Tensor,
             ws: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    valid = (q.ndim == w.ndim == 2 and q.dtype == w.dtype == torch.int8
             and q.is_cuda and q.is_contiguous() and w.stride() == (1, w.shape[0])
             and q.shape[1] == w.shape[0] and dtype == torch.bfloat16
             and qs.dtype == ws.dtype == torch.float32
             and qs.shape == (q.shape[0], 1) and ws.shape == (w.shape[1], 1)
             and qs.is_contiguous() and ws.is_contiguous()
             and q.device == w.device == qs.device == ws.device)
    selected = _profile(q.shape[0], q.shape[1], w.shape[1]) if valid else None
    mode = 'capture' if q.is_cuda and torch.cuda.is_current_stream_capturing() else 'eager'
    if selected is None:
        _calls[(mode, 'native', int(q.shape[0]), int(q.shape[1]), int(w.shape[1]))] += 1
        return torch.ops.vllm.int8_scaled_mm_func(q, w, qs, ws, dtype, None)
    kind, bn, warps = selected
    m, k = q.shape
    n = w.shape[1]
    out = torch.empty((m, n), device=q.device, dtype=dtype)
    _calls[(mode, kind, m, k, n)] += 1
    native_epilogue = os.getenv('HCU_QWEN4_GFX936_INT8_DENSE_NATIVE_EPILOGUE', '0') == '1'
    if kind == 'packed':
        _gfx936_dense_packed[(triton.cdiv(n, bn),)](
            q.view(torch.int32), w.t().view(torch.int32), qs, ws, out,
            n, k, m, bn, NATIVE_EPILOGUE=native_epilogue,
            num_warps=warps, enable_fp_fusion=False)
    else:
        _gfx936_dense_mmac[(triton.cdiv(n, bn),)](
            q, w, qs, ws, out, m, n, k, bn,
            NATIVE_EPILOGUE=native_epilogue, num_warps=warps,
            num_stages=2, enable_fp_fusion=False)
    return out


def _fake(q, w, qs, ws, dtype):
    return torch.empty((q.shape[0], w.shape[1]), device=q.device, dtype=dtype)


direct_register_custom_op('hcu_qwen4_gfx936_int8_dense', dense_mm, fake_impl=_fake)


class Gfx936DecodeInt8Kernel(TritonInt8ScaledMMLinearKernel):
    def apply_weights(self, layer, x, bias=None):
        w, ws, ins, izp, azp = self._get_layer_params(layer)
        if (x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda
                or bias is not None or ins is not None or izp is not None or azp is not None
                or w.dtype != torch.int8 or w.ndim != 2
                or tuple(w.shape) not in ((2048, 12288), (2048, 9216), (2048, 1024), (512, 2048))
                or w.stride() != (1, w.shape[0]) or x.shape[1] != w.shape[0]
                or ws.dtype != torch.float32 or ws.shape != (w.shape[1], 1)
                or not ws.is_contiguous() or w.device != ws.device or w.device != x.device):
            return super().apply_weights(layer, x, bias)
        q, qs, zp = ops.scaled_int8_quant(x.contiguous(), None, None, symmetric=True)
        if zp is not None:
            raise RuntimeError('Unexpected asymmetric gfx936 CT dense quantization')
        return torch.ops.vllm.hcu_qwen4_gfx936_int8_dense(q, w, qs, ws, x.dtype)


def admitted(context, dtype, arch, batch_invariant=False):
    if (os.getenv('HCU_QWEN4_GFX936_INT8_DENSE', '0') != '1'
            or dtype != torch.bfloat16 or arch != 'gfx936' or batch_invariant
            or context is None or context.lora_config is not None):
        return False
    from .ct_w4a8 import Qwen4CTW4A8Config
    p = context.parallel_config
    arches = getattr(context.model_config.hf_config, 'architectures', ()) or ()
    return (type(context.quant_config) is Qwen4CTW4A8Config
            and p.tensor_parallel_size == p.pipeline_parallel_size == p.data_parallel_size == 1
            and not p.enable_expert_parallel
            and getattr(p, 'prefill_context_parallel_size', 1) == 1
            and getattr(p, 'decode_context_parallel_size', 1) == 1
            and not getattr(p, 'use_ubatching', False)
            and any(a in arches for a in ('Qwen4ExpForConditionalGeneration', 'Qwen4ExpMTP')))


def enable_dense(module, dtype):
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import CompressedTensorsW8A8Int8
    if not admitted(get_current_vllm_config_or_none(), dtype,
                    torch.cuda.get_device_properties(0).gcnArchName.split(':', 1)[0],
                    envs.VLLM_BATCH_INVARIANT):
        return
    count = 0
    for layer in module.modules():
        scheme = getattr(layer, 'scheme', None)
        kernel = getattr(scheme, 'kernel', None)
        if (type(scheme) is CompressedTensorsW8A8Int8
                and type(kernel) is TritonInt8ScaledMMLinearKernel
                and not kernel.config.is_static_input_scheme
                and kernel.config.is_channelwise and kernel.config.input_symmetric):
            w, ws, ins, izp, azp = kernel._get_layer_params(layer)
            # This model hook runs before process_weights_after_loading in
            # Core0.33. Admit the checkpoint NK allocation as well as an
            # already finalized KN view; inherited loading owns its transpose.
            shape = ()
            if w.ndim == 2:
                if w.is_contiguous():
                    shape = (w.shape[1], w.shape[0])
                elif w.stride() == (1, w.shape[0]):
                    shape = tuple(w.shape)
            if (shape in ((2048, 12288), (2048, 9216), (2048, 1024), (512, 2048))
                    and w.dtype == torch.int8 and w.is_cuda
                    and ws.dtype == torch.float32 and ws.shape == (shape[1], 1)
                    and ws.is_contiguous() and w.device == ws.device
                    and ins is izp is azp is None):
                scheme.kernel = Gfx936DecodeInt8Kernel(kernel.config, kernel.layer_param_names)
                count += 1
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info('Enabled opt-in gfx936 CT dense INT8 on %d layers', count)


def audit():
    return {'native_epilogue': os.getenv('HCU_QWEN4_GFX936_INT8_DENSE_NATIVE_EPILOGUE', '0') == '1',
            'calls': [dict(mode=k[0], profile=k[1], rows=k[2], k=k[3], n=k[4], count=v)
                      for k, v in sorted(_calls.items())],
            'scope': 'Eager/capture dispatch counters; CUDA graph replay does not execute Python.'}
