# SPDX-License-Identifier: Apache-2.0
"""Large Qwen4 FP8 prefill: fuse BF16 SiLU/Mul and per-token quantization."""

import os

import torch
from triton.language.extra import libdevice
from vllm.triton_utils import tl, triton

_calls = {}
_configs = {}


@triton.jit(do_not_specialize=["M"])
def _silu_quant(X, Q, S, M, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, 512)
    gate = tl.load(X + rows[:, None] * 1024 + cols[None, :],
                   rows[:, None] < M, other=0).to(tl.float32)
    up = tl.load(X + rows[:, None] * 1024 + 512 + cols[None, :],
                 rows[:, None] < M, other=0).to(tl.float32)
    # The installed packed SiLU rounds both the activation and its product.
    activated = tl.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(tl.bfloat16).to(tl.float32)
    value = (activated * up).to(tl.bfloat16).to(tl.float32)
    maximum = tl.max(tl.abs(value), 1)
    scale = tl.maximum(tl.div_rn(maximum, 448.0), 1.0 / (448.0 * 512.0))
    quant = tl.div_rn(value, scale[:, None])
    quant = tl.minimum(tl.maximum(quant, -448.0), 448.0)
    tl.store(Q + rows[:, None] * 512 + cols[None, :], quant, rows[:, None] < M)
    tl.store(S + rows, scale, rows < M)


def silu_quant(x):
    if os.getenv('HCU_QWEN4_FP8_PREFILL_SILU_ROUNDED_LUT', '0') == '1':
        from .low_latency_fp8_prefill_silu_rounded_lut import try_silu_quant
        rounded = try_silu_quant(x)
        if rounded is not None:
            return rounded
    m = x.shape[0]
    q = x.new_empty((m, 512), dtype=torch.float8_e4m3fn)
    scale = x.new_empty((m, 1), dtype=torch.float32)
    _silu_quant[(triton.cdiv(m, 8),)](x, q, scale, m, 8,
                                    num_warps=4, num_stages=1)
    return q, scale


def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_FP8_PREFILL_SILU_QUANT', '1') == '1',
                calls=dict(_calls), effective_configs=dict(_configs), min_rows=4096, max_rows=8192,
                mixed_enabled=os.getenv('HCU_QWEN4_FP8_MIXED_MOE', '0') == '1',
                mixed_qualified_rows=[8397, 16384],
                runtime_M=True, decode_native=True, extra_persistent_gpu_bytes=0,
                bf16_activation_and_product_rounding=True)


def _supported(self, output, q, w1, w2, weights, ids, activation,
               global_num_experts, expert_map, qs, a2_scale,
               workspace13, workspace2, expert_tokens_meta,
               apply_router_weight_on_input):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    m = q.shape[0]
    return (
        type(self) is TritonExperts
        and (4096 <= m <= 8192 or
             (m in ((8195, 8397, 16384) if os.getenv('HCU_QWEN4_FP8_MIXED8195_MOE', '0') == '1' else (8397, 16384)) and os.getenv('HCU_QWEN4_FP8_MIXED_MOE', '0') == '1'))
        and q.shape == (m, 2048)
        and q.dtype == w1.dtype == w2.dtype == torch.float8_e4m3fn
        and output.shape == (m, 2048) and output.dtype == torch.bfloat16
        and w1.shape == (256, 1024, 2048) and w2.shape == (256, 2048, 512)
        and weights.shape == ids.shape == (m, 8)
        and weights.dtype == torch.float32 and ids.dtype in (torch.int32, torch.int64)
        and qs is not None and qs.dtype == torch.float32 and qs.numel() == m
        and self.w1_scale is not None and self.w1_scale.shape == (256, 1024, 1)
        and self.w2_scale is not None and self.w2_scale.shape == (256, 2048, 1)
        and self.w1_scale.dtype == self.w2_scale.dtype == torch.float32
        and self.quant_config.use_fp8_w8a8 and self.per_act_token_quant
        and self.quant_dtype == torch.float8_e4m3fn
        and self.block_shape is None and not self.expects_unquantized_inputs
        and not self.quantization_emulation
        and self.w1_bias is None and self.w2_bias is None
        and self.activation_config.clamp_limit is None
        and getattr(self, '_lora_context', None) is None
        and not self._uses_post_gemm2_hook(m)
        and activation == MoEActivation.SILU and global_num_experts in (-1, 256)
        and expert_map is None and a2_scale is None and expert_tokens_meta is None
        and not apply_router_weight_on_input and q.is_cuda
        and workspace2.dtype == torch.bfloat16
        and workspace2.numel() >= m * 8 * 2048
        and all(t.device == q.device and t.is_contiguous() for t in
                (q, output, w1, w2, weights, ids, qs, self.w1_scale,
                 self.w2_scale, workspace2))
    )


def apply_prefill(self, output, q, w1, w2, weights, ids, activation,
                  global_num_experts, expert_map, qs, a2_scale,
                  workspace13, workspace2, expert_tokens_meta,
                  apply_router_weight_on_input):
    """Return False without launches for unsupported inputs; use native primitives."""
    if os.getenv('HCU_QWEN4_FP8_PREFILL_BOLTOPS', '0') == '1':
        from .low_latency_fp8_prefill_boltops import apply_prefill as apply_sorted
        if apply_sorted(
            self, output, q, w1, w2, weights, ids, activation,
            global_num_experts, expert_map, qs, a2_scale,
            workspace13, workspace2, expert_tokens_meta,
            apply_router_weight_on_input,
        ):
            return True
    if (os.getenv('HCU_QWEN4_FP8_PREFILL_SILU_QUANT', '1') != '1'
            or not _supported(self, output, q, w1, w2, weights, ids, activation,
                              global_num_experts, expert_map, qs, a2_scale,
                              workspace13, workspace2, expert_tokens_meta,
                              apply_router_weight_on_input)):
        return False
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _prepare_expert_assignment,
        invoke_fused_moe_triton_kernel,
        try_get_optimal_moe_config,
    )
    from vllm.model_executor.layers.fused_moe.utils import _resize_cache

    m = q.shape[0]
    config = try_get_optimal_moe_config(
        w1.size(), w2.size(), 8, self.quant_config.config_name(q.dtype), m,
        block_shape=None,
    )
    sorted_ids, expert_ids, padded = _prepare_expert_assignment(
        ids, config, m, 8, 256, None,
        use_int8_w8a16=False, use_int4_w4a16=False, block_shape=None,
        ignore_invalid_experts=False, weights_host_resident=False,
    )
    gate_up = _resize_cache(workspace2, (m, 8, 1024))
    down = _resize_cache(workspace2, (m, 8, 2048))
    invoke_fused_moe_triton_kernel(
        q, w1, gate_up, qs, self.w1_scale, None,
        sorted_ids, expert_ids, padded, False, 8, config,
        compute_type=tl.bfloat16, use_fp8_w8a8=True,
        use_int8_w8a8=False, use_int8_w8a16=False, use_int4_w4a16=False,
        per_channel_quant=True, block_shape=None, B_bias=None,
    )
    intermediate, scale = silu_quant(gate_up.view(-1, 1024))
    used_bolt_gemm2 = False
    if os.getenv('HCU_QWEN4_FP8_PREFILL_MOE_BOLT_GEMM2', '0') == '1':
        from .low_latency_fp8_prefill_moe_bolt_gemm2 import try_gemm2
        used_bolt_gemm2 = try_gemm2(
            intermediate, w2, down, scale, self.w2_scale, weights, ids,
            sorted_ids, expert_ids, padded, config,
        )
    if not used_bolt_gemm2:
        invoke_fused_moe_triton_kernel(
            intermediate, w2, down, scale, self.w2_scale, weights,
            sorted_ids, expert_ids, padded, True, 1, config,
            compute_type=tl.bfloat16, use_fp8_w8a8=True,
            use_int8_w8a8=False, use_int8_w8a16=False, use_int4_w4a16=False,
            per_channel_quant=True, block_shape=None, B_bias=None,
        )
    self._finalize_expert_output(down, output, ids, None)
    _configs[str(m)] = dict(config)
    _calls[str(m)] = _calls.get(str(m), 0) + 1
    return True


def audit_mixed8195_candidate():
    return dict(flag="HCU_QWEN4_FP8_MIXED8195_MOE", enabled=os.getenv("HCU_QWEN4_FP8_MIXED8195_MOE", "0") == "1", candidate_rows=[8195], numeric_qualified=False, model_qualified=False, default_off=True)
