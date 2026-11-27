# SPDX-License-Identifier: Apache-2.0
"""Default-on K3 producer/INT8 fusion with native RMS operation ordering."""
from __future__ import annotations

import math
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import torch
from vllm.triton_utils import tl, triton

_SOURCE_PAIR = ContextVar("kimi_k3_source_quant_pair", default=None)

# These are provider geometries, independent of batch size, layer count and
# parallel groups. Other native RMS layouts retain the original producer.
_LIGHTOP_RMS_LAYOUTS = {1536: (8, 256), 3584: (4, 1024),
                       6144: (8, 1024), 7168: (8, 1024)}
_LIGHTOP_RMS_VERSION = "0.6.0+dtk2604.torch2110.2609301833.g9d6ed8"
_OPTIMIZED_TRITON_VERSION = "3.6.0+dtk2604.torch2110.2610081825.gf5f0a4"
_OPTIMIZED_BOLTOPS_VERSION = "0.1.0+dtk2604.torch2110.2610081830.gc0f3c9"


@lru_cache(maxsize=None)
def _lightop_rms_provider_supported(device):
    from importlib.metadata import version
    if version("lightop") != _LIGHTOP_RMS_VERSION or device.type != "cuda":
        return False
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx938"


@lru_cache(maxsize=None)
def _optimized_producer_supported(device):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return (_lightop_rms_provider_supported(device)
                and version("triton") == _OPTIMIZED_TRITON_VERSION
                and version("boltops") == _OPTIMIZED_BOLTOPS_VERSION)
    except PackageNotFoundError:
        return False


def _version(x):
    # Inference tensors have no version counter. Admission below is limited
    # to read-only K3 linear consumers; no value is retained after the call.
    return None if x.is_inference() else x._version


@contextmanager
def source_scope(x, pair):
    token = _SOURCE_PAIR.set((x, _version(x), pair))
    try:
        yield
    finally:
        _SOURCE_PAIR.reset(token)


def source_pair(x):
    scope = _SOURCE_PAIR.get()
    if scope is None or scope[0] is not x or scope[1] != _version(x):
        return None
    return scope[2]


def enabled():
    if os.environ.get("VLLM_HCU_K3_FUSED_ACT_QUANT", "1") != "1":
        return False
    from vllm_hcu.platforms import envs as henvs
    # apply_int8_linear must consume the explicit pair instead of quantizing
    # the metadata-only activation argument again.
    return henvs.fused_rms_quant_enabled() and not torch.compiler.is_compiling()


def _tensor_supported(x):
    return (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2
            and x.shape[0] > 0 and 0 < x.shape[1] <= 16384 and x.stride(1) == 1)


def can_consume_pair(linear):
    method = getattr(linear, "quant_method", None)
    supports = getattr(method, "supports_quanted_inputs", None)
    weight = getattr(linear, "weight", None)
    return (callable(getattr(linear, "_forward_with_hcu_quanted", None))
            and callable(supports) and supports()
            and weight is not None and weight.dtype == torch.int8
            and getattr(linear, "return_bias", True)
            and getattr(linear, "input_is_parallel", True))


@triton.jit
def _bf16_round_fp32(value):
    # Explicit round-to-nearest-even also avoids the CPU interpreter's
    # truncating BF16 downcast. Values remain FP32 until an optional store.
    bits = value.to(tl.int32, bitcast=True)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & -65536
    return rounded.to(tl.float32, bitcast=True)


@triton.jit
def _lightop_rms_rstd(x, row, STRIDE, N: tl.constexpr, EPS: tl.constexpr,
                      VEC: tl.constexpr, THREADS: tl.constexpr):
    # Match rmsnorm_forward_kernel_fast's FP32 operation order: sequential
    # vector accumulation, shuffle-down within each wave64, then the same
    # shuffle-down tree over wave leaders. A flat tl.sum has different bits.
    thread = tl.arange(0, THREADS)
    total = tl.full((THREADS,), 0, tl.float32)
    for j in tl.static_range(VEC):
        col = thread * VEC + j
        v = tl.load(x + row * STRIDE + col, col < N, other=0).to(tl.float32)
        total = total + v * v
    lane = thread % 64
    for j in tl.static_range(6):
        offset = 32 >> j
        peer = tl.where(lane + offset < 64, thread + offset, thread)
        total = total + tl.gather(total, peer, 0)
    wave = tl.arange(0, THREADS // 64)
    total = tl.gather(total, wave * 64, 0)
    for j in tl.static_range(6):
        offset = 32 >> j
        if offset < THREADS // 64:
            wave_peer = tl.where(wave + offset < THREADS // 64, wave + offset, wave)
            total = total + tl.gather(total, wave_peer, 0)
    total = tl.sum(tl.where(wave == 0, total, 0), 0)
    # The installed native ABI takes epsilon in the activation dtype.
    epsilon = _bf16_round_fp32(tl.full((), EPS, tl.float32))
    variance = tl.div_rn(total, tl.full((), N, tl.float32)) + epsilon
    # Preserve the native rsqrt handling of very small positive variances.
    small = variance < 7.888609052210118e-31  # 2**-100
    scaled = variance * tl.where(small, 1.2676506002282294e30, 1.0)  # 2**100
    return tl.rsqrt(scaled) * tl.where(small, 1125899906842624.0, 1.0)  # 2**50


@triton.jit
def _producer_quant(x, weight, y_out, q_out, scale_out, STRIDE, N: tl.constexpr,
                    EPS: tl.constexpr, KIND: tl.constexpr, BETA: tl.constexpr,
                    LINEAR_BETA: tl.constexpr, HAS_LINEAR_BETA: tl.constexpr,
                    WRITE_Y: tl.constexpr, ROUND_NORM: tl.constexpr,
                    BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    value = tl.load(x + row * STRIDE + col, col < N, other=0).to(tl.float32)
    if KIND == 0:
        gamma = tl.load(weight + col, col < N, other=0)
        if not ROUND_NORM:
            VEC: tl.constexpr = 4 if N == 3584 else 8
            THREADS: tl.constexpr = 256 if N == 1536 else 1024
            inv = _lightop_rms_rstd(x, row, STRIDE, N, EPS, VEC, THREADS)
            produced = (value * gamma.to(tl.float32)) * inv
        else:
            variance = tl.sum(value * value, 0) / N
            normalized = value * tl.rsqrt(variance + EPS)
            if gamma.dtype == tl.bfloat16:
                normalized = _bf16_round_fp32(normalized)
            produced = normalized * gamma.to(tl.float32)
    else:
        up = tl.load(x + row * STRIDE + N + col, col < N, other=0).to(tl.float32)
        # Same tanh expression as BoltOPs' triton_situ_and_mul producer.
        capped = 2 * tl.sigmoid(2 * (value / BETA)) - 1
        produced = BETA * capped * tl.sigmoid(value)
        if HAS_LINEAR_BETA:
            up = LINEAR_BETA * (2 * tl.sigmoid(2 * (up / LINEAR_BETA)) - 1)
        produced = produced * up
    # The original producer stores BF16 before the standalone quant reads it.
    rounded = _bf16_round_fp32(produced)
    fp = rounded
    maximum = tl.maximum(tl.max(tl.abs(fp), 0), 1.0e-10)
    # Match LightOp's _per_token_quant_int8 arithmetic and nearbyint exactly.
    scale = maximum / 127
    scaled = fp * (127 / maximum)
    lower = tl.floor(scaled)
    fraction = scaled - lower
    # Keep the same ties-to-even arithmetic in the GPU and CPU interpreter.
    increment = (fraction > 0.5) | ((fraction == 0.5) & ((lower.to(tl.int32) & 1) != 0))
    quantized = (lower + increment.to(tl.float32)).to(tl.int8)
    tl.store(q_out + row * N + col, quantized, col < N)
    tl.store(scale_out + row, scale)
    if WRITE_Y:
        tl.store(y_out + row * N + col, rounded, col < N)


def _launch(x, weight, width, *, epsilon=0.0, kind=0, beta=1.0,
            linear_beta=None, keep_output=True, round_norm=True):
    if (kind == 0 and width % 4 == 0
            and os.environ.get("VLLM_HCU_K3_SP_SHARED_QUANT_GATHER", "1") == "1"):
        # Two contiguous, disjoint views of one wire-ready allocation. Local
        # routed GEMMs retain their contiguous input and the shared AG can
        # send the buffer directly, without a separate packing kernel.
        size = x.shape[0] * width
        packet = torch.empty(size + x.shape[0] * 4, dtype=torch.int8, device=x.device)
        q = packet[:size].view(x.shape[0], width)
        scale = packet[size:].view(torch.float32).view(x.shape[0], 1)
    else:
        q = torch.empty((x.shape[0], width), dtype=torch.int8, device=x.device)
        scale = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    y = torch.empty_like(q, dtype=x.dtype) if keep_output else None
    warps = max(4, _LIGHTOP_RMS_LAYOUTS[width][1] // 64) if kind == 0 and not round_norm else 8
    if (x.is_cuda and x.dtype == torch.bfloat16
            and _optimized_producer_supported(x.device)):
        from . import _kimi_k3_activation_quant_kernels as kernels
        if (kind == 0 and not round_norm and width in _LIGHTOP_RMS_LAYOUTS
                and weight is not None and weight.dtype == torch.bfloat16):
            kernels.rms_quant(x, weight, y, q, scale, width, epsilon, warps)
            return y, (q, scale)
        if kind == 1:
            kernels.situ_quant(x, y, q, scale, width, beta, linear_beta)
            return y, (q, scale)
    _producer_quant[(x.shape[0],)](
        x, weight if weight is not None else x, y if y is not None else q,
        q, scale, x.stride(0), N=width, EPS=float(epsilon), KIND=kind,
        BETA=float(beta), LINEAR_BETA=float(linear_beta or 1.0),
        HAS_LINEAR_BETA=linear_beta is not None, WRITE_Y=keep_output,
        ROUND_NORM=round_norm,
        BLOCK=triton.next_power_of_2(width), num_warps=warps, enable_fp_fusion=False,
    )
    return y, (q, scale)


def try_rms(norm, x, *, keep_output=True):
    if not enabled() or not _tensor_supported(x):
        return None
    weight = getattr(norm, "weight", None)
    epsilon = getattr(norm, "variance_epsilon", None)
    norm_name = type(norm).__name__
    if (norm_name not in ("RMSNorm", "HcuRMSNorm")
            or getattr(norm, "variance_size_override", None) is not None
            or not getattr(norm, "has_weight", True)
            or weight is None or weight.ndim != 1 or weight.numel() != x.shape[1]
            or weight.device != x.device or not weight.is_contiguous()
            or weight.dtype not in (torch.bfloat16, torch.float32)
            or epsilon is None or not math.isfinite(epsilon) or epsilon <= 0):
        return None
    round_norm = True
    if norm_name == "HcuRMSNorm":
        dispatch = getattr(getattr(norm, "_forward_method", None), "__name__", None)
        if dispatch not in ("forward_hip", "forward_native", "forward_cuda", "forward_oot"):
            return None
        from vllm_hcu.platforms import envs as henvs
        custom_rms = henvs.optional_custom_op_enabled(henvs.VLLM_HCU_USE_CUSTOM_RMS_NORM)
        round_norm = not (dispatch == "forward_hip" and custom_rms and x.shape[1] >= 64)
        if not round_norm and (weight.dtype != torch.bfloat16
                               or x.shape[1] not in _LIGHTOP_RMS_LAYOUTS
                               or not _lightop_rms_provider_supported(x.device)):
            return None
    return _launch(x, weight, x.shape[1], epsilon=epsilon,
                   keep_output=keep_output, round_norm=round_norm)


def try_norm_linear(norm, linear, x):
    if not enabled() or not can_consume_pair(linear):
        return None
    prepared = try_rms(norm, x, keep_output=False)
    if prepared is None:
        return None
    _, pair = prepared
    # x supplies shape only; the audited INT8 method consumes the explicit pair.
    return linear._forward_with_hcu_quanted(x, pair)[0]


def _mlp_width(layer, x):
    """Admit the producer/consumer contract before any GEMM or collective."""
    if not enabled() or not can_consume_pair(layer.down_proj):
        return None
    act = layer.act_fn
    if type(act).__name__ != "SituAndMul" or not hasattr(act, "beta"):
        return None
    if (not math.isfinite(act.beta) or act.beta <= 0
            or (act.linear_beta is not None
                and (not math.isfinite(act.linear_beta) or act.linear_beta <= 0))):
        return None
    # Validate before the gate/up GEMM so a declined call is never duplicated.
    if not _tensor_supported(x):
        return None
    width = getattr(layer.down_proj, "input_size_per_partition", None)
    if width is None:
        width = layer.down_proj.weight.shape[1]
    if not (0 < width <= 16384):
        return None
    return width


def try_mlp(layer, x):
    width = _mlp_width(layer, x)
    if width is None:
        return None
    act = layer.act_fn
    pair = source_pair(x)
    if pair is not None and can_consume_pair(layer.gate_up_proj):
        if x.is_cuda:
            # Shared experts may consume the pair on an auxiliary stream.
            for tensor in pair:
                tensor.record_stream(torch.cuda.current_stream())
        gate_up = layer.gate_up_proj._forward_with_hcu_quanted(x, pair)[0]
    else:
        gate_up = layer.gate_up_proj(x)[0]
    if gate_up.shape != (x.shape[0], 2 * width) or not gate_up.is_contiguous():
        # Shape drift after an executed GEMM is an error, not a second forward.
        raise RuntimeError("K3 fused SiTU/quant gate-up layout changed")
    _, pair = _launch(gate_up, None, width, kind=1, beta=act.beta,
                      linear_beta=act.linear_beta, keep_output=False)
    return layer.down_proj._forward_with_hcu_quanted(gate_up[:, :width], pair)[0]


def try_kda_input(layer, x):
    if not enabled():
        return None
    attention = getattr(layer, "self_attn", None)
    projection = getattr(attention, "in_proj_qkvgfab", None)
    if (not getattr(attention, "_hcu_accepts_kda_quanted", False)
            or not getattr(projection, "_hcu_mixed_kda", False)
            or getattr(projection, "_hcu_fused_qkv", None) is None):
        return None
    from vllm_hcu.platforms.envs import k3_kda_fused_inproj_enabled
    if not k3_kda_fused_inproj_enabled():
        return None
    return try_rms(layer.input_layernorm, x)


def try_moe_input(layer, x):
    if not enabled():
        return None
    moe = layer.mlp
    down = getattr(moe, "routed_expert_down_proj", None)
    shared = getattr(moe, "shared_experts", None)
    runner = getattr(moe, "experts", None)
    if (not getattr(runner, "_hcu_consumes_source_quant", False)
            or getattr(runner, "routed_input_transform", None) is not down
            or shared is None or type(shared.act_fn).__name__ != "SituAndMul"
            or not can_consume_pair(down)
            or not can_consume_pair(shared.gate_up_proj)
            or not can_consume_pair(shared.down_proj)
            or down.weight.shape[1] != x.shape[-1]
            or shared.gate_up_proj.weight.shape[1] != x.shape[-1]):
        return None
    return try_rms(layer.post_attention_layernorm, x)


def call_mlp(module, x, pair=None):
    if pair is None:
        return module(x)
    with source_scope(x, pair):
        return module(x)


def try_moe_forward(moe, hidden_states):
    if not enabled() or source_pair(hidden_states) is None:
        return None
    # Keep the exact Tensor object across inference-mode call boundaries.
    # The native redundant view has identical data but loses view provenance.
    rows, width = hidden_states.shape
    router_logits = moe.gate(hidden_states)[0]
    result = moe.experts(hidden_states=hidden_states, router_logits=router_logits)
    return result.view(rows, width)


def install_source_transform(runner_cls):
    """Borrow an explicit call-scoped pair across the opaque MoE boundary.

    The scope holds strong tensor references, checks object identity/version,
    and always resets. It never caches results by storage address or step.
    Graph capture records producer/consumer nodes; replay updates the pair.
    """
    if getattr(runner_cls, "_hcu_consumes_source_quant", False):
        return
    from functools import wraps
    original = getattr(runner_cls, "apply_routed_input_transform", None)
    if not callable(original):
        return

    @wraps(original)
    def apply_transform(self, hidden_states):
        pair = source_pair(hidden_states) if enabled() else None
        transform = self.routed_input_transform
        if pair is not None and can_consume_pair(transform):
            return transform._forward_with_hcu_quanted(hidden_states, pair)[0], hidden_states
        return original(self, hidden_states)

    runner_cls.apply_routed_input_transform = apply_transform
    runner_cls._hcu_consumes_source_quant = True
