# SPDX-License-Identifier: Apache-2.0
"""Large FP8 prefill using the installed sorted MoE kernels and native rounding."""
import os

import torch

_calls = {}
_warmups = {}
_WARMUP_ROWS = (4096, 4097, 4104, 6145, 6152, 6160)


def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_FP8_PREFILL_BOLTOPS', '0') == '1',
                calls=dict(_calls), rows=[4096, 8192], kpack=1,
                extra_persistent_gpu_bytes=0, uses_existing_expert_workspace=True,
                warmups={str(k): v for k, v in _warmups.items()},
                scope='CPU dispatch counters; no retained GPU tensors')


def _configs(q, w1, w2, ids):
    # The installed HIPC sorter accepts int32 routes only.
    if ids.dtype != torch.int32:
        return None
    from boltops.fused_moe.triton.moe_config_utils import get_optimal_moe_config_func
    m = q.shape[0]
    first = get_optimal_moe_config_func(q, w1, ids, use_fp8_w8a8=True)(m).copy()
    second, _ = get_optimal_moe_config_func(q, w2, ids, use_fp8_w8a8=True, is_bottom=True)(m)
    second = second.copy()
    if (first['BLOCK_SIZE_M'] != second['BLOCK_SIZE_M']
            or first['BLOCK_SIZE_M'] > 128
            or not second.get('a_sorted', second.get('bottom_a_use_mls_load', False))):
        return None
    second.pop('a_sorted', None)
    second.pop('bottom_a_use_mls_load', None)
    first['kpack'] = second['kpack'] = 1
    return first, second


def experts(q, qs, w1, w2, s1, s2, weights, ids, output, workspace, configs):
    from boltops.fused_moe.triton.moe_op import fused_moe
    from boltops.fused_moe.triton.moe_sorting_hipc import moe_sorting_fwd
    from vllm import _custom_ops as ops
    from vllm.triton_utils import tl, triton
    from .low_latency_fp8_prefill_silu import silu_quant

    m = q.shape[0]
    first, second = configs
    block = first['BLOCK_SIZE_M']
    capacity = m * 8 + 256 * block - 8
    assert workspace.dtype == torch.bfloat16 and workspace.numel() >= max(capacity * 1024, m * 8 * 2048)
    sorted_ids = torch.empty((capacity,), dtype=torch.int32, device=q.device)
    sorted_weights = torch.empty((capacity,), dtype=torch.float32, device=q.device)
    expert_ids = torch.empty((triton.cdiv(capacity, block),), dtype=torch.int32, device=q.device)
    positions = torch.empty((512,), dtype=torch.int32, device=q.device)
    padded = torch.empty((1,), dtype=torch.int32, device=q.device)
    moe_sorting_fwd(ids, weights, sorted_ids, sorted_weights, expert_ids,
                    positions, padded, output, 256, block, None)
    gate_up = workspace.view(-1)[:capacity * 1024].view(capacity, 1024)
    down = workspace.view(-1)[:m * 8 * 2048].view(m, 8, 2048)
    common = dict(compute_type=tl.bfloat16, use_fp8_w8a8=True,
                  use_int8_w8a8=False, use_int8_w8a16=False,
                  use_int4_w4a16=False, use_int4_w4a8=False,
                  per_channel_quant=True, block_shape=None, ck_sorting=True,
                  ck_topk=8, naive_block_assignment=False, B_bias=None)
    fused_moe(q, w1, gate_up, qs, s1, None, weights, ids,
              sorted_ids, sorted_weights, expert_ids, padded, False, 8,
              c_sorted=True, config=first.copy(), **common)
    middle, scale = silu_quant(gate_up)
    fused_moe(middle, w2, down, scale, s2, None, weights, ids,
              sorted_ids, sorted_weights, expert_ids, padded, True, 1,
              a_sorted=True, bottom_a_use_mls_load=False,
              scale_bias_with_routed_weight=True, config=second.copy(), **common)
    ops.moe_sum(down, output)
    _calls[str(m)] = _calls.get(str(m), 0) + 1



def prepare(q, qs, w1, w2, s1, s2, weights, ids, output, workspace):
    """Compile six prefill specializations using the caller's temporary buffers."""
    if (os.getenv('HCU_QWEN4_FP8_PREFILL_BOLTOPS_WARMUP', '1') != '1'
            or ids.dtype != torch.int32
            or q.shape[0] < _WARMUP_ROWS[-1]
            or torch.cuda.is_current_stream_capturing()):
        return
    key = (q.device.index, str(ids.dtype), tuple(qs.stride()))
    if key in _warmups:
        return
    count = 0
    for rows in _WARMUP_ROWS:
        configs = _configs(q[:rows], w1, w2, ids[:rows])
        if configs is None:
            return
        experts(q[:rows], qs[:rows], w1, w2, s1, s2,
                weights[:rows], ids[:rows], output[:rows], workspace, configs)
        count += 1
    _warmups[key] = count


def apply_prefill(self, output, q, w1, w2, weights, ids, activation,
                  global_num_experts, expert_map, qs, a2_scale,
                  workspace13, workspace2, expert_tokens_meta,
                  apply_router_weight_on_input):
    if os.getenv('HCU_QWEN4_FP8_PREFILL_BOLTOPS', '0') != '1':
        return False
    from .low_latency_fp8_prefill_silu import _supported
    if not _supported(self, output, q, w1, w2, weights, ids, activation,
                      global_num_experts, expert_map, qs, a2_scale,
                      workspace13, workspace2, expert_tokens_meta,
                      apply_router_weight_on_input):
        return False
    configs = _configs(q, w1, w2, ids)
    if configs is None:
        return False
    prepare(q, qs, w1, w2, self.w1_scale, self.w2_scale,
            weights, ids, output, workspace2)
    experts(q, qs, w1, w2, self.w1_scale, self.w2_scale,
            weights, ids, output, workspace2, configs)
    return True
