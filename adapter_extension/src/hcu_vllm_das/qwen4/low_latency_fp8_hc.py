# SPDX-License-Identifier: Apache-2.0
"""Opt-in exact BF16 HC up/mix for the Qwen4 compressed-tensors FP8 path."""
import os
from types import MethodType

import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear, ReplicatedLinear, UnquantizedLinearMethod,
)
from vllm.models.qwen4_exp.amd.ops.hc import (
    grouped_gemma_rmsnorm, hc_silu,
)
from vllm.utils.torch_utils import direct_register_custom_op
from .low_latency_fp8_hc_prefill_norm import hc_combine_norm

_selected_m = {}

_silu_tables = {}
_lut_selected_m = {}
_raw_fallback_m = {}


def _prepare_silu_table(weight):
    """One immutable 128 KiB table per device, shared by all HC modules."""
    key = weight.device
    if key not in _silu_tables:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("HC SiLU table preparation must precede graph capture")
        from vllm.models.qwen4_exp.amd.ops.hc import _hc_silu
        domain = torch.arange(65536, device=key, dtype=torch.int32)
        domain = domain.to(torch.int16).view(torch.bfloat16).reshape(256, 256)
        _silu_tables[key] = _hc_silu(domain, 4).reshape(-1).contiguous()
    return _silu_tables[key]




def pack(weight):
    assert weight.shape == (8192, 256) and weight.dtype == torch.bfloat16
    return weight.reshape(4, 2048, 256).permute(1, 0, 2).contiguous().reshape(8192, 256)


@triton.jit
def _packed_up_mix(DOWN,W,X,OUT,GATE,M:tl.constexpr,SD:tl.constexpr,
                   SX:tl.constexpr,BN:tl.constexpr,DEBUG:tl.constexpr):
    rows=tl.arange(0,16)
    local=tl.arange(0,4*BN)
    packed_col=tl.program_id(0)*(4*BN)+local
    original_col=(local%4)*2048+tl.program_id(0)*BN+local//4
    inner=tl.arange(0,256)
    low=tl.load(DOWN+rows[:,None]*SD+inner[None,:],rows[:,None]<M,other=0)
    weight=tl.load(W+packed_col[None,:]*256+inner[:,None])
    acc=tl.dot(low,weight)
    rounded=acc.to(tl.bfloat16)
    if DEBUG:
        tl.store(GATE+rows[:,None]*8192+original_col[None,:],rounded,rows[:,None]<M)
    gates=tl.reshape(rounded.to(tl.float32),(16,BN,4))
    x=tl.load(X+rows[:,None]*SX+original_col[None,:],rows[:,None]<M,other=0).to(tl.float32)
    values=tl.reshape(x,(16,BN,4))
    total=tl.zeros((16,BN),tl.float32)
    for h in tl.static_range(4):
        index=tl.full((16,BN,1),h,tl.int32)
        gate=tl.reshape(tl.gather(gates,index,2),(16,BN))
        value=tl.reshape(tl.gather(values,index,2),(16,BN))
        total=tl.fma(tl.sigmoid(gate),value,total)
    col=tl.program_id(0)*BN+tl.arange(0,BN)
    tl.store(OUT+rows[:,None]*2048+col[None,:],total*0.25,rows[:,None]<M)


@triton.jit
def _packed_silu_up_mix(DOWN, W, X, OUT, GATE, LUT, M: tl.constexpr, SD: tl.constexpr, SX: tl.constexpr, BN: tl.constexpr, DEBUG: tl.constexpr):
    rows = tl.arange(0, 16)
    local = tl.arange(0, 4 * BN)
    packed_col = tl.program_id(0) * (4 * BN) + local
    original_col = local % 4 * 2048 + tl.program_id(0) * BN + local // 4
    inner = tl.arange(0, 256)
    low = tl.load(DOWN + rows[:, None] * SD + inner[None, :], rows[:, None] < M, other=0)
    low = tl.load(LUT + low.to(tl.uint16, bitcast=True).to(tl.int32))
    weight = tl.load(W + packed_col[None, :] * 256 + inner[:, None])
    acc = tl.dot(low, weight)
    rounded = acc.to(tl.bfloat16)
    if DEBUG:
        tl.store(GATE + rows[:, None] * 8192 + original_col[None, :], rounded, rows[:, None] < M)
    gates = tl.reshape(rounded.to(tl.float32), (16, BN, 4))
    x = tl.load(X + rows[:, None] * SX + original_col[None, :], rows[:, None] < M, other=0).to(tl.float32)
    values = tl.reshape(x, (16, BN, 4))
    total = tl.zeros((16, BN), tl.float32)
    for h in tl.static_range(4):
        index = tl.full((16, BN, 1), h, tl.int32)
        gate = tl.reshape(tl.gather(gates, index, 2), (16, BN))
        value = tl.reshape(tl.gather(values, index, 2), (16, BN))
        total = tl.fma(tl.sigmoid(gate), value, total)
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    tl.store(OUT + rows[:, None] * 2048 + col[None, :], total * 0.25, rows[:, None] < M)


def projection_mix(low: torch.Tensor, packed: torch.Tensor, weight: torch.Tensor,
                   x: torch.Tensor) -> torch.Tensor:
    # Shape dispatch belongs inside this opaque op. A Python shape branch in
    # mix() would be fixed by the initial large prefill torch.compile trace.
    if not 1 <= x.shape[0] <= 16:
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
        from .low_latency_fp8_prefill_pointwise import hc_gate_mix
        gates = None
        if 2048 <= low.shape[0] <= 8192:
            from .low_latency_fp8_hc_prefill_blas import try_project
            gates = try_project(low, weight)
        if gates is None:
            gates = rocm_unquantized_gemm_impl(low, weight)
        return hc_gate_mix(x, gates)
    output = x.new_empty((x.shape[0], 2048))
    _packed_up_mix[(128,)](
        low, packed, x, output, output, x.shape[0], low.stride(0), x.stride(0),
        16, False, num_warps=4, num_stages=1,
    )
    _selected_m[str(x.shape[0])] = _selected_m.get(str(x.shape[0]), 0) + 1
    return output


def _fake(low: torch.Tensor, packed: torch.Tensor, weight: torch.Tensor, x: torch.Tensor):
    return x.new_empty((x.shape[0], 2048))


direct_register_custom_op(
    op_name="hcu_qwen4_fp8_hc_packed_up_mix_v2", op_func=projection_mix, fake_impl=_fake,
)



def projection_mix_raw(low: torch.Tensor, packed: torch.Tensor, weight: torch.Tensor,
                       x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    # Keep row dispatch inside this opaque op: the first compile trace is prefill.
    m = x.shape[0]
    if (os.getenv("HCU_QWEN4_FP8_HC_UPGATE_COMPACT16384", "0") == "1"
            and m == 16384):
        from .low_latency_fp8_hc_compact import try_projection_mix
        compact = try_projection_mix(low, weight, x, hc_silu)
        if compact is not None:
            return compact
    if (os.getenv("HCU_QWEN4_FP8_HC_SILU_LUT", "0") == "1"
            and 1 <= m <= 8):
        output = x.new_empty((m, 2048))
        _packed_silu_up_mix[(128,)](
            low, packed, x, output, output, table, m,
            low.stride(0), x.stride(0), 16, False,
            num_warps=4, num_stages=1,
        )
        _lut_selected_m[str(m)] = _lut_selected_m.get(str(m), 0) + 1
        return output
    _raw_fallback_m[str(m)] = _raw_fallback_m.get(str(m), 0) + 1
    return projection_mix(hc_silu(low, 4), packed, weight, x)


def _fake_raw(low: torch.Tensor, packed: torch.Tensor, weight: torch.Tensor,
              x: torch.Tensor, table: torch.Tensor):
    return x.new_empty((x.shape[0], 2048))


direct_register_custom_op(
    op_name="hcu_qwen4_fp8_hc_raw_up_mix", op_func=projection_mix_raw,
    fake_impl=_fake_raw,
)


def audit():
    import sys
    compact = sys.modules.get(__package__ + ".low_latency_fp8_hc_compact")
    compact_rows = {} if compact is None else compact.audit()["compact16384_rows"]
    return dict(lut_enabled=os.getenv("HCU_QWEN4_FP8_HC_SILU_LUT", "0") == "1",
                lut_rows=[1, 8], selected_rows=dict(_lut_selected_m),
                fallback_rows=dict(_raw_fallback_m),
                table_count=len(_silu_tables),
                table_bytes=sum(t.numel() * t.element_size() for t in _silu_tables.values()),
                persistent_request_cache_bytes=0,
                compact16384_enabled=os.getenv("HCU_QWEN4_FP8_HC_UPGATE_COMPACT16384", "0") == "1",
                compact16384_rows=compact_rows)


class PackedUpMethod(UnquantizedLinearMethod):
    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        # The loader invokes this after all checkpoint shards, before profiling
        # and capture. Never pack from a forward/captured operation.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("HC weight preparation must precede graph capture")
        layer.register_buffer("_hcu_fp8_hc_packed", pack(layer.weight), persistent=False)
        layer.register_buffer("_hcu_fp8_hc_silu_table",
                              _prepare_silu_table(layer.weight), persistent=False)
        layer._hcu_fp8_hc_prepared_after_loading = True
        if os.getenv("HCU_QWEN4_FP8_HC_PREFILL_BLAS_PREPARE", "0") == "1":
            from .low_latency_fp8_hc_prefill_blas import prepare
            prepare(layer.weight)


def compatible(hc, installed=False):
    up = hc.input_mix_weight_up
    down = (hc.input_mix_weight_down_block_inject if hc.use_combine
            else hc.input_mix_weight_down)
    return (
        type(up) is ReplicatedLinear
        and type(down) is (MergedColumnParallelLinear if hc.use_combine else ReplicatedLinear)
        and type(up.quant_method) is (PackedUpMethod if installed else UnquantizedLinearMethod)
        and type(down.quant_method) is UnquantizedLinearMethod
        and up.weight.shape == (8192, 256)
        and down.weight.shape == ((272 if hc.use_combine else 256), 8192)
        and up.weight.dtype == down.weight.dtype == torch.bfloat16
        and up.weight.is_contiguous() and down.weight.is_contiguous()
        and hc.hc_count == 4 and hc.hidden_size == 2048 and hc.hc_lowrank == 256
        and getattr(hc, "hc_two_stage_max_tokens", 0) == 0
        and (not hc.use_combine or hc.pad_size == 12)
        and getattr(up, "bias", None) is None and getattr(down, "bias", None) is None
    )


def _ready(hc, hidden):
    return (
        compatible(hc, installed=True)
        and hidden.ndim == 2 and hidden.shape[1] == 8192
        and hidden.dtype == torch.bfloat16 and hidden.stride(1) == 1
        and getattr(hc.input_mix_weight_up, "_hcu_fp8_hc_prepared_after_loading", False)
    )


def _project(hc, normalized):
    if hc.use_combine:
        down = hc.input_mix_weight_down_block_inject(normalized)
        low, injection, _ = down.split([256, 4, 12], dim=-1)
    else:
        low = hc.input_mix_weight_down(normalized)
        injection = None
    output = torch.ops.vllm.hcu_qwen4_fp8_hc_raw_up_mix(
        low, hc.input_mix_weight_up._hcu_fp8_hc_packed,
        hc.input_mix_weight_up.weight, normalized,
        hc.input_mix_weight_up._hcu_fp8_hc_silu_table,
    )
    return output, injection


def mix(hc, hidden_states):
    if not _ready(hc, hidden_states):
        return hc._hcu_fp8_hc_original_mix(hidden_states)
    normalized = grouped_gemma_rmsnorm(
        hidden_states, hc.hc_norm.weight, hc.config.rms_norm_eps, 4,
    )
    output, injection = _project(hc, normalized)
    return hidden_states, output, injection


def combine_and_mix(hc, hidden_states, prev_block_output, prev_injection):
    if not _ready(hc, hidden_states):
        return hc._hcu_fp8_hc_original_combine_and_mix(
            hidden_states, prev_block_output, prev_injection,
        )
    hidden_states, normalized = hc_combine_norm(
        hidden_states, prev_block_output, prev_injection, hc.hc_norm.weight,
        hc.config.rms_norm_eps, 4,
    )
    output, injection = _project(hc, normalized)
    return hidden_states, output, injection


def bind(hc):
    if hasattr(hc, "_hcu_fp8_hc_original_mix") or not compatible(hc):
        return False
    hc._hcu_fp8_hc_original_mix = hc.mix
    hc._hcu_fp8_hc_original_combine_and_mix = hc.combine_and_mix
    hc.input_mix_weight_up.quant_method = PackedUpMethod()
    hc.mix = MethodType(mix, hc)
    hc.combine_and_mix = MethodType(combine_and_mix, hc)
    return True


def enable(module):
    if os.getenv("HCU_QWEN4_FP8_HC_PACKED_UP", "0") != "1":
        return
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import CompressedTensorsW8A8Fp8
    from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual
    context = get_current_vllm_config_or_none()
    if (envs.VLLM_BATCH_INVARIANT or context is None
            or not isinstance(context.quant_config, CompressedTensorsConfig)
            or getattr(context, "lora_config", None) is not None
            or "Qwen4ExpForConditionalGeneration" not in
            (getattr(context.model_config.hf_config, "architectures", None) or [])
            or torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx938"):
        return
    if not any(type(getattr(layer, "scheme", None)) is CompressedTensorsW8A8Fp8
               for layer in module.modules()):
        return
    count = sum(bind(hc) for hc in module.modules() if isinstance(hc, GatedResidual))
    from vllm.logger import init_logger
    init_logger("vllm.hcu_qwen4").info(
        "Enabled FP8 HC packed up/mix on %d mixers; prepare private weights after loading", count,
    )
