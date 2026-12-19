# SPDX-License-Identifier: Apache-2.0
"""Bounded prefill quantizers, called only inside existing Qwen4 opaque ops.

Dense preserves the captured reciprocal-product contract. Native preserves the
direct-division FP8 result using a compensated reciprocal. No activation fusion,
global mathematical API patch, tensor retention, or cross-invocation reuse.
"""
import atexit
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

DENSE_FLAG = 'HCU_QWEN4_FP8_PREFILL_DENSE_QUANT_V2'
NATIVE_FLAG = 'HCU_QWEN4_FP8_PREFILL_NATIVE_QUANT_V2'
AUDIT_FLAG = 'HCU_QWEN4_FP8_PREFILL_QUANT_V2_AUDIT'
DENSE_ROWS = frozenset((1820, 6432, 7860, 8192, 8397, 14243, 14248, 14264,
                        14272, 14284, 14624, 14630, 14664, 16384))
NATIVE_SHAPES = frozenset(((16384, 2048), (8397, 2048), (131072, 512), (67176, 512)))
_calls = {}
_resources = {}


@triton.jit
def hcu_qwen4_dense_quant_v2_kernel(X, Q, S, M: tl.constexpr, K: tl.constexpr,
                                   R: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, K)
    v = tl.load(X + r[:, None] * K + c[None, :], r[:, None] < M, 0).to(tl.float32)
    scale = tl.maximum(tl.div_rn(tl.max(tl.abs(v), 1), 448.0), 1.0 / (448.0 * 512.0))
    q = v * tl.div_rn(1.0, scale[:, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    tl.store(Q + r[:, None] * K + c[None, :], q, r[:, None] < M)
    tl.store(S + r, scale, r < M)


@triton.jit
def hcu_qwen4_native_quant_v2_kernel(X, Q, S, M: tl.constexpr, K: tl.constexpr,
                                    R: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, K)
    v = tl.load(X + r[:, None] * K + c[None, :], r[:, None] < M, 0).to(tl.float32)
    scale = tl.maximum(tl.div_rn(tl.max(tl.abs(v), 1), 448.0), 1.0 / (448.0 * 512.0))
    inv = tl.div_rn(1.0, scale[:, None])
    initial = v * inv
    remainder = tl.fma(-initial, scale[:, None], v)
    q = tl.fma(remainder, inv, initial)
    q = tl.where(v == 0, v, q)
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    tl.store(Q + r[:, None] * K + c[None, :], q, r[:, None] < M)
    tl.store(S + r, scale, r < M)


def _layout_ok(x):
    return (x.ndim == 2 and x.is_cuda and x.dtype == torch.bfloat16
            and x.stride() == (x.shape[1], 1)
            and getattr(torch.cuda.get_device_properties(x.device), 'gcnArchName', '').split(':')[0] == 'gfx938')


def dense_contract_ok(native):
    group = getattr(native, 'group_shape', None)
    return (getattr(native, 'static', None) is False
            and getattr(native, 'use_per_token_if_dynamic', None) is True
            and group is not None and group.is_per_token()
            and getattr(native, 'num_token_padding', None) is None)


def _launch(x, kind):
    m, k = x.shape
    rows = (8 if kind == 'dense' else 16) if k == 512 else 4
    q = x.new_empty((m, k), dtype=torch.float8_e4m3fn)
    s = x.new_empty((m, 1), dtype=torch.float32)
    kernel = hcu_qwen4_dense_quant_v2_kernel if kind == 'dense' else hcu_qwen4_native_quant_v2_kernel
    compiled = kernel[(triton.cdiv(m, rows),)](x, q, s, m, k, rows,
        num_warps=4, num_stages=1, enable_fp_fusion=False)
    if os.getenv(AUDIT_FLAG, '0') == '1':
        key = f'{kind}:{m}:{k}'
        phase = 'capture' if torch.cuda.is_current_stream_capturing() else 'eager'
        count_key = key + ':' + phase
        _calls[count_key] = _calls.get(count_key, 0) + 1
        if key not in _resources:
            _resources[key] = dict(kernel=kernel.__name__, shape=[m, k], stride=list(x.stride()),
                                   rows=rows, warps=4, registers=compiled.n_regs,
                                   spills=compiled.n_spills, shared=compiled.metadata.shared,
                                   compiled_hash=compiled.hash)
            print('QWEN4_QUANT_V2_HIT ' + json.dumps(dict(pid=os.getpid(), phase=phase,
                  **_resources[key])), flush=True)
    return q, s


def try_quant_prefill(x, *, native, scale=None, scale_ub=None,
                      num_token_padding=None, activation=False):
    if (os.getenv(DENSE_FLAG, '0') != '1' or activation or scale is not None
            or scale_ub is not None or num_token_padding is not None
            or not dense_contract_ok(native)):
        return None
    if (x.ndim != 2 or x.shape[0] not in DENSE_ROWS or x.shape[1] not in (512, 2048)
            or not _layout_ok(x)):
        return None
    return _launch(x, 'dense')


def try_native_quant(x, *, A_scale=None, per_act_token=False, block_shape=None,
                     is_scale_transposed=False, scale_ub=None,
                     num_token_padding=None, output=None):
    if (os.getenv(NATIVE_FLAG, '0') != '1' or A_scale is not None or not per_act_token
            or block_shape is not None or is_scale_transposed or scale_ub is not None
            or num_token_padding is not None or output is not None):
        return None
    if x.ndim != 2 or tuple(x.shape) not in NATIVE_SHAPES or not _layout_ok(x):
        return None
    return _launch(x, 'native')


def audit():
    return dict(pid=os.getpid(), module=__file__, dense_enabled=os.getenv(DENSE_FLAG, '0') == '1',
                native_enabled=os.getenv(NATIVE_FLAG, '0') == '1',
                audit_enabled=os.getenv(AUDIT_FLAG, '0') == '1',
                python_dispatch_calls=dict(_calls), resources=dict(_resources),
                scope='Python eager/capture calls only, NOT graph replay kernel counts. Use GPU trace.',
                activation_fusion=False, tensor_cache=False, finite_bf16_supported=True,
                nonfinite_equivalence_supported=False)


def _dump_audit():
    directory = os.getenv('HCU_QWEN4_FP8_PREFILL_QUANT_V2_AUDIT_DIR')
    if directory and os.getenv(AUDIT_FLAG, '0') == '1':
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / f'quant-v2-{os.getpid()}.json').write_text(json.dumps(audit(), indent=2))


atexit.register(_dump_audit)
