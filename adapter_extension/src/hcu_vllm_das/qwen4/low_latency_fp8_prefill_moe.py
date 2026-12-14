# SPDX-License-Identifier: Apache-2.0
"""Qualified large-prefill tiles for native Qwen4 FP8 Triton experts."""

import os
import torch

_calls = {}


def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_FP8_PREFILL_MOE', '1') == '1',
                mixed_enabled=os.getenv('HCU_QWEN4_FP8_MIXED_MOE', '0') == '1',
                mixed_qualified_rows=[8397, 16384],
                calls=dict(_calls), qualified_rows=[6432, 8192],
                large_enabled=os.getenv('HCU_QWEN4_FP8_LARGE_PREFILL', '0') == '1',
                large_qualified_rows=[12864, 14512, 16384],
                range_enabled=os.getenv('HCU_QWEN4_FP8_PREFILL_MOE_RANGE', '0') == '1',
                variable_rows=[4096, 8192],
                extended_calls={m: n for m, n in _calls.items() if int(m) not in (6432, 8192)},
                extra_persistent_gpu_bytes=0, decode_tiles_unchanged=True,
                scope='Python dispatch calls; no GPU input/output retention')


def prefill_config(self, output, q, w1, w2, weights, ids, activation,
                   global_num_experts, expert_map, qs, a2_scale,
                   expert_tokens_meta, apply_router_weight_on_input):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    m = q.shape[0]
    if not (
        ((m in ((8195, 8397, 16384) if os.getenv('HCU_QWEN4_FP8_MIXED8195_MOE', '0') == '1' else (8397, 16384)) and os.getenv('HCU_QWEN4_FP8_MIXED_MOE', '0') == '1') or (m in (6432, 8192)) or (m in (12864, 14512, 16384) and os.getenv('HCU_QWEN4_FP8_LARGE_PREFILL', '0') == '1') or (4096 <= m <= 8192 and os.getenv('HCU_QWEN4_FP8_PREFILL_MOE_RANGE', '0') == '1')) and q.shape == (m, 2048)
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
        and not self.quantization_emulation
        and self.w1_bias is None and self.w2_bias is None
        and self.activation_config.clamp_limit is None
        and getattr(self, '_lora_context', None) is None
        and not self._uses_post_gemm2_hook(m)
        and activation == MoEActivation.SILU and global_num_experts in (-1, 256)
        and expert_map is None and a2_scale is None and expert_tokens_meta is None
        and not apply_router_weight_on_input and q.is_cuda
        and all(t.device == q.device and t.is_contiguous() for t in
                (q, output, w1, w2, weights, ids, qs, self.w1_scale, self.w2_scale))
    ):
        return None
    _calls[str(m)] = _calls.get(str(m), 0) + 1
    return dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128,
                GROUP_SIZE_M=1, SPLIT_K=1, num_warps=4, num_stages=1)


def audit_mixed8195_candidate():
    return dict(flag="HCU_QWEN4_FP8_MIXED8195_MOE", enabled=os.getenv("HCU_QWEN4_FP8_MIXED8195_MOE", "0") == "1", candidate_rows=[8195], numeric_qualified=False, model_qualified=False, default_off=True)
