# SPDX-License-Identifier: Apache-2.0
"""Default-OFF exact BF16 rounded SiLU LUT for qualified Qwen4 prefill shapes.

Cold-start prepare() required BEFORE graph capture. No request-dependent cache.
Only M8192/16384 expert activation rows are qualified; other shapes fall back.
"""
import os
import torch
from vllm.triton_utils import triton, tl
from triton.language.extra import libdevice

FLAG = 'HCU_QWEN4_FP8_PREFILL_SILU_ROUNDED_LUT'
_tables = {}
_calls = {}


def enabled():
    return os.getenv(FLAG, '0') == '1'



@triton.jit
def _build_rounded_lut(LUT, B: tl.constexpr):
    bits = tl.program_id(0) * B + tl.arange(0, B)
    gate = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    value = tl.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(tl.bfloat16)
    tl.store(LUT + bits, value)


@triton.jit(do_not_specialize=['M'])
def _silu_quant_rounded_lut(X, Q, S, LUT, M, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, 512)
    gate = tl.load(X + rows[:, None] * 1024 + cols[None, :], rows[:, None] < M, other=0)
    up = tl.load(X + rows[:, None] * 1024 + 512 + cols[None, :], rows[:, None] < M, other=0).to(tl.float32)
    index = gate.to(tl.uint16, bitcast=True).to(tl.int32)
    activated = tl.load(LUT + index).to(tl.float32)
    value = (activated * up).to(tl.bfloat16).to(tl.float32)
    maximum = tl.max(tl.abs(value), 1)
    scale = tl.maximum(tl.div_rn(maximum, 448.0), 1.0 / (448.0 * 512.0))
    quant = tl.div_rn(value, scale[:, None])
    quant = tl.minimum(tl.maximum(quant, -448.0), 448.0)
    tl.store(Q + rows[:, None] * 512 + cols[None, :], quant, rows[:, None] < M)
    tl.store(S + rows, scale, rows < M)

def prepare(device):
    """Main cold-start caller owns this explicit opt-in, before any capture."""
    if not enabled():
        return audit()
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('Rounded SiLU LUT requires a CUDA/HIP device')
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    if device not in _tables:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('Prepare rounded SiLU LUT before graph capture')
            props = torch.cuda.get_device_properties(device)
            if not getattr(props, 'gcnArchName', '').startswith('gfx938'):
                raise RuntimeError('Only gfx938 qualified')
            table = torch.empty((65536,), dtype=torch.bfloat16, device=device)
            _build_rounded_lut[(256,)](table, 256, num_warps=4, num_stages=1)
        torch.cuda.synchronize(device)
        _tables[device] = table
    return audit()


def try_silu_quant(x):
    """Return None for OFF/unsupported; never allocate/build a table here."""
    if not enabled():
        return None
    if (not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2
            or x.shape[1] != 1024 or x.shape[0] not in ((65536, 65560, 131072) if os.getenv('HCU_QWEN4_FP8_MIXED8195_MOE', '0') == '1' else (65536, 131072))
            or not x.is_contiguous()):
        return None
    table = _tables.get(x.device)
    if table is None:
        raise RuntimeError('Rounded SiLU LUT enabled without cold-start prepare(weight.device)')
    m = x.shape[0]
    q = x.new_empty((m, 512), dtype=torch.float8_e4m3fn)
    scale = x.new_empty((m, 1), dtype=torch.float32)
    _silu_quant_rounded_lut[(triton.cdiv(m, 8),)](x, q, scale, table, m, 8, num_warps=4, num_stages=1)
    key = str(m)
    _calls[key] = _calls.get(key, 0) + 1
    return q, scale


def audit():
    return dict(enabled=enabled(), default_off=True, bytes_per_device=131072,
                calls=dict(_calls), calls_scope="Python dispatch, not graph replay",
                prepared_devices=[str(d) for d in _tables], prepared_tables=len(_tables),
                total_constant_bytes=sum(t.numel()*t.element_size() for t in _tables.values()),
                qualified_activation_rows=[65536, 131072], expert_M=[8192, 16384],
                request_cache=False, BF16_activation_rounding=True, BF16_product_rounding=True,
                R=8, warps=4, stages=1)


def audit_mixed8195_candidate():
    return dict(flag="HCU_QWEN4_FP8_MIXED8195_MOE", enabled=os.getenv("HCU_QWEN4_FP8_MIXED8195_MOE", "0") == "1", candidate_rows=[8195], numeric_qualified=False, model_qualified=False, default_off=True)
