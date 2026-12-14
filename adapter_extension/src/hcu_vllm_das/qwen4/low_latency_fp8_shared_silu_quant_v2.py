# SPDX-License-Identifier: Apache-2.0
"""Default-OFF, cold-init-bound compiled-native shared SiLU/denseV2 producer.

Qualified consumer q/scales samples, NOT universal BF16/intermediate equality.
No tensor, weight, output, request, or LUT cache. Only immutable contract metadata.
"""
import os
import weakref
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from .low_latency_fp8_quant_v2 import dense_contract_ok

FLAG = 'HCU_QWEN4_FP8_PREFILL_SHARED_SILU_QUANT_V2'
_contracts = {}
_compiled_contracts = {}
_warm_devices = set()

@triton.jit
def _native_shared_value(gate, up):
    # Exact actual Inductor forward_native source: ordinary /, no intermediate
    # BF16 cast. The old two-round assumption is archived, NOT reused from MoE.
    silu = gate / (1.0 + libdevice.exp(-gate))
    return (silu * up).to(tl.bfloat16).to(tl.float32)


@triton.jit
def hcu_qwen4_shared_silu_dense_quant_v2_kernel(X, Q, S, M: tl.constexpr,
                                               K: tl.constexpr, R: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, K)
    gate = tl.load(X + r[:, None] * (2*K) + c[None, :], r[:, None] < M, 0).to(tl.float32)
    up = tl.load(X + r[:, None] * (2*K) + K + c[None, :], r[:, None] < M, 0).to(tl.float32)
    v = _native_shared_value(gate, up)
    scale = tl.maximum(tl.div_rn(tl.max(tl.abs(v), 1), 448.0), 1.0/(448.0*512.0))
    q = v * tl.div_rn(1.0, scale[:, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    tl.store(Q + r[:, None]*K + c[None, :], q, r[:, None] < M)
    tl.store(S + r, scale, r < M)




def _compiled_identity_ok(activation, forward):
    if (type(activation).__name__ != 'SiluAndMul'
            or type(activation).__module__ != 'vllm.model_executor.layers.activation'
            or getattr(activation, 'op', None) is not torch.ops._C.silu_and_mul
            or getattr(activation, '_forward_method', None) is not forward):
        return False
    original = getattr(forward, '_torchdynamo_orig_callable', None)
    return (original is not None
            and getattr(original, '__func__', original) is type(activation).forward_native)


def _compiled_contract_ok(activation):
    # COLD ONLY. try_quant/layer_contract_ok never call the compiler getter.
    forward = getattr(activation, '_forward_method', None)
    if not _compiled_identity_ok(activation, forward):
        return False
    if forward in _compiled_contracts:
        return _compiled_contracts[forward]
    getter = getattr(forward, 'get_compiler_config', None)
    try:
        cfg = getter() if callable(getter) else None
    except Exception:
        cfg = None
    ok = (isinstance(cfg, dict) and cfg.get('emulate_precision_casts') is False
          and cfg.get('use_fast_math') is False
          and cfg.get('eager_numerics.division_rounding') is False
          and cfg.get('eager_numerics.disable_ftz') is False
          and cfg.get('eager_numerics.use_pytorch_libdevice') is False)
    _compiled_contracts[forward] = ok
    return ok


def _geometry_ok(layer):
    if (type(layer).__name__ != 'Qwen2MoeMLP'
            or type(layer).__module__ != 'vllm.model_executor.models.qwen2_moe'):
        return False
    for name, shape, stride, scales in (
            ('gate_up_proj', (2048, 1024), (1, 2048), (1024, 1)),
            ('down_proj', (512, 2048), (1, 512), (2048, 1))):
        proj = getattr(layer, name, None)
        weight = getattr(proj, 'weight', None)
        scale = getattr(proj, 'weight_scale', None)
        kernel = getattr(getattr(proj, 'scheme', None), 'fp8_linear', None)
        if (weight is None or scale is None or kernel is None
                or type(kernel).__name__ != 'Qwen4DecodeFp8Kernel'
                or type(kernel).__module__ != 'hcu_vllm_das.qwen4.low_latency_fp8'
                or tuple(weight.shape) != shape or weight.stride() != stride
                or weight.dtype != torch.float8_e4m3fn or not weight.is_cuda
                or tuple(scale.shape) != scales or scale.dtype != torch.float32
                or not scale.is_contiguous() or scale.device != weight.device
                or getattr(proj, 'bias', None) is not None):
            return False
    gate = getattr(getattr(layer, 'expert_gate', None), 'weight', None)
    return (gate is not None and tuple(gate.shape) == (1, 2048)
            and gate.dtype == torch.bfloat16 and gate.is_contiguous()
            and gate.device == layer.down_proj.weight.device
            and layer.gate_up_proj.weight.device == layer.down_proj.weight.device)


def _launch(x):
    m = x.shape[0]
    q = x.new_empty((m, 512), dtype=torch.float8_e4m3fn)
    s = x.new_empty((m, 1), dtype=torch.float32)
    hcu_qwen4_shared_silu_dense_quant_v2_kernel[(triton.cdiv(m, 8),)](
        x, q, s, m, 512, 8, num_warps=4, num_stages=1, enable_fp_fusion=False)
    return q, s


def prepare_shared_contract(layer, *, native, activation):
    if (os.getenv(FLAG, '0') != '1'
            or os.getenv('HCU_QWEN4_FP8_PREFILL_DENSE_QUANT_V2', '0') != '1'):
        return 0
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('shared SiLU/denseV2 preparation must run in cold init, never graph capture')
    if (not _geometry_ok(layer) or not dense_contract_ok(native)
            or not _compiled_contract_ok(activation)
            or not _compiled_contract_ok(layer.act_fn)):
        return 0
    device = layer.down_proj.weight.device
    if getattr(torch.cuda.get_device_properties(device), 'gcnArchName', '').split(':')[0] != 'gfx938':
        return 0
    key = str(device)
    if key not in _warm_devices:
        # Two bounded disposable warmups during the existing postload installer.
        # No tensors persist, and graph-first never imports/prepares/JITs here.
        with torch.cuda.device(device):
            for m in (8192, 16384):
                x = torch.zeros((m, 1024), dtype=torch.bfloat16, device=device)
                q, s = _launch(x)
            torch.cuda.synchronize(device)
        del x, q, s
        _warm_devices.add(key)
    token = len(_contracts) + 1
    _contracts[token] = (weakref.ref(native), weakref.ref(activation), activation._forward_method,
                         weakref.ref(layer.act_fn), layer.act_fn._forward_method, key)
    return token


def layer_contract_ok(layer, contract):
    binding = _contracts.get(contract)
    if binding is None or not _geometry_ok(layer):
        return False
    _, _, _, actref, forward, device = binding
    return (actref() is layer.act_fn and _compiled_identity_ok(layer.act_fn, forward)
            and str(layer.down_proj.weight.device) == device)


def try_quant(x, *, contract, native, activation):
    if (os.getenv(FLAG, '0') != '1'
            or os.getenv('HCU_QWEN4_FP8_PREFILL_DENSE_QUANT_V2', '0') != '1'):
        return None
    binding = _contracts.get(contract)
    if (binding is None or x.ndim != 2
            or tuple(x.shape) not in ((8192, 1024), (16384, 1024))
            or not x.is_cuda or x.dtype != torch.bfloat16 or x.stride() != (1024, 1)):
        return None
    nref, aref, forward, layer_aref, layer_forward, device = binding
    layer_act = layer_aref()
    if (nref() is not native or aref() is not activation or not dense_contract_ok(native)
            or not _compiled_identity_ok(activation, forward) or layer_act is None
            or not _compiled_identity_ok(layer_act, layer_forward)
            or str(x.device) != device or device not in _warm_devices):
        return None
    return _launch(x)
