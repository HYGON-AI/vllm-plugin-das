# SPDX-License-Identifier: Apache-2.0
"""Bounded unsorted FP8 experts for Qwen4 decode on gfx938."""

import functools
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_up(Q, W, AS, WS, IDS, Y, BN: tl.constexpr):
    route = tl.program_id(0)
    row = route // 8
    expert = tl.load(IDS + route).to(tl.int64)
    valid = (expert >= 0) & (expert < 256)
    expert = tl.where(valid, expert, 0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, 2048)
    q = tl.load(Q + row * 2048 + k).to(tl.float32)
    gate = tl.load(
        W + expert * (1024 * 2048) + n[:, None] * 2048 + k[None, :],
        valid, other=0.0,
    ).to(tl.float32)
    up = tl.load(
        W + expert * (1024 * 2048) + (n[:, None] + 512) * 2048 + k[None, :],
        valid, other=0.0,
    ).to(tl.float32)
    scale = tl.load(AS + row)
    gs = tl.load(WS + expert * 1024 + n, valid, other=0.0)
    us = tl.load(WS + expert * 1024 + n + 512, valid, other=0.0)
    tl.store(Y + route * 1024 + n, (tl.sum(gate * q[None, :], 1) * scale) * gs)
    tl.store(Y + route * 1024 + n + 512, (tl.sum(up * q[None, :], 1) * scale) * us)


@triton.jit
def _down(Q, W, AS, WS, IDS, P, Y, BN: tl.constexpr):
    route = tl.program_id(0)
    expert = tl.load(IDS + route).to(tl.int64)
    valid = (expert >= 0) & (expert < 256)
    expert = tl.where(valid, expert, 0)
    k = tl.program_id(1) * BN + tl.arange(0, BN)
    n = tl.arange(0, 512)
    q = tl.load(Q + route * 512 + n).to(tl.float32)
    weight = tl.load(
        W + expert * 2048 * 512 + k[:, None] * 512 + n[None, :],
        valid, other=0.0,
    ).to(tl.float32)
    scale = tl.load(AS + route)
    ws = tl.load(WS + expert * 2048 + k, valid, other=0.0)
    probability = tl.load(P + route)
    value = ((tl.sum(weight * q[None, :], 1) * scale) * ws) * probability
    # Match Core's BF16 rounding before its reduction across top-k routes.
    tl.store(Y + route * 2048 + k, value)


@triton.jit
def _combine(Y, O, B: tl.constexpr):
    row = tl.program_id(0)
    k = tl.program_id(1) * B + tl.arange(0, B)
    routes = tl.arange(0, 8)
    values = tl.load(Y + (row * 8 + routes[:, None]) * 2048 + k[None, :]).to(tl.float32)
    tl.store(O + row * 2048 + k, tl.sum(values, 0))


@triton.jit
def _expert_mmac(Q, W, AS, WS, IDS, P, Y,
                 N: tl.constexpr, K: tl.constexpr, FIRST: tl.constexpr,
                 BN: tl.constexpr, BK: tl.constexpr, CACHE: tl.constexpr = ""):
    route = tl.program_id(0)
    expert = tl.load(IDS + route).to(tl.int64)
    valid = (expert >= 0) & (expert < 256)
    expert = tl.where(valid, expert, 0)
    row = route // 8 if FIRST else route
    lane = tl.arange(0, 16)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + inner
        q = tl.load(Q + row * K + k[None, :] + tl.zeros((16, 1), tl.int32),
                    (lane[:, None] == 0) & (k[None, :] < K), other=0.0)
        w = tl.load(W + expert * (N * K) + cols[None, :] * K + k[:, None],
                    valid & (cols[None, :] < N) & (k[:, None] < K), other=0.0,
                    cache_modifier=CACHE)
        acc += tl.dot(q, w)
    scale = tl.load(AS + row)
    ws = tl.load(WS + expert * N + cols, valid & (cols < N), other=0.0)
    value = (acc * scale) * ws[None, :]
    if not FIRST:
        value *= tl.load(P + route)
    tl.store(Y + route * N + cols[None, :] + tl.zeros((16, 1), tl.int32), value,
             (lane[:, None] == 0) & (cols[None, :] < N))


def quantized_experts(q, qs, w1, w2, s1, s2, weights, ids, output):
    from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
    from vllm.platforms import current_platform

    m = q.shape[0]
    first = output.new_empty((m * 8, 1024))
    _expert_mmac[(m * 8, 16)](
        q, w1, qs, s1, ids, weights, first, 1024, 2048, True, 64, 256,
        num_warps=4, num_stages=2)
    if os.getenv('HCU_QWEN4_FP8_MOE_ACT_QUANT', '0') == '1':
        from .low_latency_fp8_pointwise import moe_act_quant
        qh, hs = moe_act_quant(first)
    else:
        activated = output.new_empty((m * 8, 512))
        torch.ops._C.silu_and_mul(activated, first)
        qh, hs = moe_kernel_quantize_input(
            activated, None, current_platform.fp8_dtype(), True, None
        )
    second = output.new_empty((m * 8, 2048))
    _expert_mmac[(m * 8, 32)](
        qh, w2, hs, s2, ids, weights, second, 2048, 512, False, 64, 128,
        num_warps=4, num_stages=2)
    _combine[(m, 8)](second, output, 256, num_warps=4)


def _supported(self, output, q, w1, w2, weights, ids, activation,
               global_num_experts, expert_map, qs, a2_scale,
               expert_tokens_meta, apply_router_weight_on_input):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    m = q.shape[0] if q.ndim == 2 else 0
    return (
        1 <= m <= 4 and q.shape == (m, 2048)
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
        and self.block_shape is None and not self.expects_unquantized_inputs
        and not self.quantization_emulation and self.w1_bias is None and self.w2_bias is None
        and self.activation_config.clamp_limit is None
        and getattr(self, '_lora_context', None) is None
        and not self._uses_post_gemm2_hook(m)
        and activation == MoEActivation.SILU and global_num_experts in (-1, 256)
        and expert_map is None and a2_scale is None and expert_tokens_meta is None
        and not apply_router_weight_on_input and q.is_cuda
        and all(t.device == q.device and t.is_contiguous() for t in
                (q, output, w1, w2, weights, ids, qs, self.w1_scale, self.w2_scale))
    )


def enable_qwen4_fp8_experts():
    if os.getenv('HCU_QWEN4_FP8_EXPERTS', '0') != '1':
        return
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

    context = get_current_vllm_config_or_none()
    if envs.VLLM_BATCH_INVARIANT or not isinstance(getattr(context, 'quant_config', None), CompressedTensorsConfig):
        return
    if 'Qwen4ExpForConditionalGeneration' not in (getattr(context.model_config.hf_config, 'architectures', None) or []):
        return
    parallel = context.parallel_config
    if any(getattr(parallel, name) != 1 for name in ('tensor_parallel_size', 'pipeline_parallel_size', 'data_parallel_size')) or parallel.enable_expert_parallel:
        return
    if torch.cuda.get_device_properties(0).gcnArchName.split(':', 1)[0] != 'gfx938':
        return
    from .low_latency_fp8_prefill_pointwise import enable_moe_quantization
    enable_moe_quantization()
    original = TritonExperts.apply
    if getattr(original, '_hcu_qwen4_fp8', False):
        return

    @functools.wraps(original)
    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        if _supported(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                      activation, global_num_experts, expert_map, a1q_scale,
                      a2_scale, expert_tokens_meta, apply_router_weight_on_input):
            return quantized_experts(hidden_states, a1q_scale, w1, w2,
                                     self.w1_scale, self.w2_scale,
                                     topk_weights, topk_ids, output)
        # Large prefill only: keep the qualified decode configuration intact.
        if (((hidden_states.shape[0] in ((8195, 8397, 16384) if os.getenv('HCU_QWEN4_FP8_MIXED8195_MOE', '0') == '1' else (8397, 16384))
                  and os.getenv('HCU_QWEN4_FP8_MIXED_MOE', '0') == '1')
                 or hidden_states.shape[0] in (6432, 8192)
                 or (4096 <= hidden_states.shape[0] <= 8192
                     and os.getenv('HCU_QWEN4_FP8_PREFILL_MOE_RANGE', '0') == '1'))
                and os.getenv('HCU_QWEN4_FP8_PREFILL_MOE', '1') == '1'):
            from vllm.model_executor.layers.fused_moe import get_config, override_config
            from .low_latency_fp8_prefill_moe import prefill_config
            config = prefill_config(
                self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                activation, global_num_experts, expert_map, a1q_scale,
                a2_scale, expert_tokens_meta, apply_router_weight_on_input,
            )
            if config is not None and not get_config():
                with override_config(config):
                    from .low_latency_fp8_prefill_silu import apply_prefill
                    if apply_prefill(
                        self, output, hidden_states, w1, w2, topk_weights,
                        topk_ids, activation, global_num_experts, expert_map,
                        a1q_scale, a2_scale, workspace13, workspace2,
                        expert_tokens_meta, apply_router_weight_on_input,
                    ):
                        return
                    return original(
                        self, output, hidden_states, w1, w2, topk_weights,
                        topk_ids, activation, global_num_experts, expert_map,
                        a1q_scale, a2_scale, workspace13, workspace2,
                        expert_tokens_meta, apply_router_weight_on_input,
                    )
        if (4096 <= hidden_states.shape[0] <= 8192
                or (hidden_states.shape[0] in ((8195, 8397, 16384) if os.getenv('HCU_QWEN4_FP8_MIXED8195_MOE', '0') == '1' else (8397, 16384))
                    and os.getenv('HCU_QWEN4_FP8_MIXED_MOE', '0') == '1')):
            from .low_latency_fp8_prefill_silu import apply_prefill
            if apply_prefill(
                self, output, hidden_states, w1, w2, topk_weights,
                topk_ids, activation, global_num_experts, expert_map,
                a1q_scale, a2_scale, workspace13, workspace2,
                expert_tokens_meta, apply_router_weight_on_input,
            ):
                return
        return original(self, output, hidden_states, w1, w2, topk_weights,
                        topk_ids, activation, global_num_experts, expert_map,
                        a1q_scale, a2_scale, workspace13, workspace2,
                        expert_tokens_meta, apply_router_weight_on_input)

    apply._hcu_qwen4_fp8 = True
    TritonExperts.apply = apply
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info('Enabled bounded Qwen4 FP8 unsorted experts')


def audit_mixed8195_candidate():
    return dict(flag="HCU_QWEN4_FP8_MIXED8195_MOE", enabled=os.getenv("HCU_QWEN4_FP8_MIXED8195_MOE", "0") == "1", candidate_rows=[8195], numeric_qualified=False, model_qualified=False, default_off=True)
