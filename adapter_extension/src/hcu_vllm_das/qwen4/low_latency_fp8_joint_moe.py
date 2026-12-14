# SPDX-License-Identifier: Apache-2.0
"""Joint shared/routed FP8 MoE retaining native routing and BF16 boundaries.

Only model modules enter the registry. Every activation is a per-call value,
including both FP8 inputs: native MoE division and linear reciprocal multiply
can round differently, and must not share a quantized tensor.
"""
import os
from collections import Counter
from types import MethodType

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from vllm.utils.torch_utils import direct_register_custom_op
from .low_latency_fp8_moe import _expert_mmac

_layers = {}
_stats = {}


@triton.jit
def _pair_quant(X, QC, QL, S):
    row = tl.program_id(0)
    col = tl.arange(0, 2048)
    x = tl.load(X + row * 2048 + col).to(tl.float32)
    scale = tl.maximum(tl.div_rn(tl.max(tl.abs(x), 0), 448.0),
                       4.359654017857143e-06)
    c = tl.div_rn(x, scale)
    linear = x * tl.div_rn(1.0, scale)
    tl.store(QC + row * 2048 + col, tl.minimum(tl.maximum(c, -448.0), 448.0))
    tl.store(QL + row * 2048 + col,
             tl.minimum(tl.maximum(linear, -448.0), 448.0))
    tl.store(S + row, scale)


def pair_quant(x):
    c = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    linear = torch.empty_like(c)
    scale = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    _pair_quant[(x.shape[0],)](x, c, linear, scale, num_warps=4,
                              enable_fp_fusion=False)
    return c, linear, scale


@triton.jit
def _finish(ROUTED, SHARED, GATE, OUT, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    route = tl.arange(0, 8)
    values = tl.load(ROUTED + (row * 8 + route[:, None]) * 2048
                     + col[None, :]).to(tl.float32)
    routed = tl.sum(values, 0).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(GATE + row).to(tl.float32)
    sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-gate))
    sigmoid = sigmoid.to(tl.bfloat16).to(tl.float32)
    shared = tl.load(SHARED + row * 2048 + col).to(tl.float32)
    shared = (shared * sigmoid).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + row * 2048 + col, shared + routed)


def finish(routed, shared, gate):
    out = torch.empty_like(shared)
    _finish[(shared.shape[0], 8)](routed, shared, gate, out, 256,
                                 num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _joint(Q, W, AS, WS, IDS, P, Y, SQ, SW, SAS, SWS, SY,
           M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
           FIRST: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
           CACHE: tl.constexpr = ""):
    if tl.program_id(0) < M * 8:
        _expert_mmac(Q, W, AS, WS, IDS, P, Y, N, K, FIRST, BN, BK, CACHE)
    else:
        rows = (tl.program_id(0) - M * 8) * 16 + tl.arange(0, 16)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        inner = tl.arange(0, BK)
        acc = tl.zeros((16, BN), tl.float32)
        for start in range(tl.cdiv(K, BK)):
            k = start * BK + inner
            q = tl.load(SQ + rows[:, None] * K + k[None, :],
                        (rows[:, None] < M) & (k[None, :] < K), other=0.0)
            w = tl.load(SW + cols[None, :] * K + k[:, None],
                        (cols[None, :] < N) & (k[:, None] < K), other=0.0)
            acc += tl.dot(q, w)
        qs = tl.load(SAS + rows, rows < M, other=0.0)
        ws = tl.load(SWS + cols, cols < N, other=0.0)
        tl.store(SY + rows[:, None] * N + cols[None, :],
                 (acc * qs[:, None]) * ws[None, :],
                 (rows[:, None] < M) & (cols[None, :] < N))


def moe(block, x, bn=64, stages=2):
    from .low_latency_fp8_quant import small_quant
    from .low_latency_fp8_pointwise import moe_act_quant
    m = x.shape[0]
    shared = block.shared_expert
    re = block.experts.routed_experts
    logits = block.gate(x)[0]
    prepared = False
    if os.getenv('HCU_QWEN4_FP8_MOE_PREPARE', '0') == '1':
        from .low_latency_fp8_prepare import prepare, routing_supported
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import _get_padding_mask
        indices_dtype = re.quant_method.topk_indices_dtype
        prepared = (routing_supported(block.experts.router, indices_dtype)
                    and logits.shape == (m, 256)
                    and logits.dtype == torch.bfloat16 and logits.is_contiguous())
        if prepared:
            weights, ids, qc, ql, scale = prepare(
                logits, x, block.experts.router.renormalize,
                indices_dtype == torch.int64, _get_padding_mask(m), warps=1)
    if not prepared:
        weights, ids = block.experts.router.select_experts(
            hidden_states=x, router_logits=logits,
            topk_indices_dtype=re.quant_method.topk_indices_dtype)
        qc, ql, scale = pair_quant(x)
    joint_kernel, joint_extra, joint_warps = _joint, (), 4
    up_bn = down_bn = bn
    joint_stages = stages
    if prepared and m >= 8:
        from .low_latency_fp8_batch_plan import make_plan, _grouped
        joint_kernel, joint_extra, joint_warps = _grouped, make_plan(ids), 2
        up_bn = down_bn = 32 if m <= 8 else 64
        joint_stages = 1
    if (prepared and m in (2, 3, 4)
            and os.getenv('HCU_QWEN4_FP8_PLANNED_MOE', '0') == '1'):
        from .low_latency_fp8_planned_moe import make_plan, _planned_joint
        joint_kernel, joint_extra, joint_warps = _planned_joint, make_plan(ids), 2
        if (os.getenv('HCU_QWEN4_FP8_PLANNED_STAGE1', '0') == '1'
                and bn == 64 and stages == 2):
            down_bn, joint_stages = 32, 1
            if m == 2:
                up_bn = 32
    kernel_options = ({"CACHE": ".cg"}
                      if m <= 4 and os.getenv("HCU_QWEN4_FP8_MOE_CACHE_CG", "0") == "1"
                      else {})
    first = x.new_empty((m * 8, 1024))
    gate_up = x.new_empty((m, 1024))
    up = shared.gate_up_proj
    joint_kernel[(m * 8 + triton.cdiv(m, 16), triton.cdiv(1024, up_bn))](
        qc, re.w13_weight, scale, re.w13_weight_scale, ids, weights, first,
        ql, up.weight, scale, up.weight_scale, gate_up,
        *joint_extra, m, 1024, 2048, True, up_bn, 256,
        num_warps=joint_warps, num_stages=joint_stages, **kernel_options)
    if os.getenv('HCU_QWEN4_FP8_MOE_PREPARE', '0') == '1':
        from .low_latency_fp8_prepare import joint_act_quant
        aq, asc, qh, hs = joint_act_quant(first, gate_up)
    else:
        aq, asc = moe_act_quant(first)
        qh, hs = small_quant(gate_up, True)
    second = x.new_empty((m * 8, 2048))
    shared_out = x.new_empty((m, 2048))
    down = shared.down_proj
    joint_kernel[(m * 8 + triton.cdiv(m, 16), triton.cdiv(2048, down_bn))](
        aq, re.w2_weight, asc, re.w2_weight_scale, ids, weights, second,
        qh, down.weight, hs, down.weight_scale, shared_out,
        *joint_extra, m, 2048, 512, False, down_bn, 128,
        num_warps=joint_warps, num_stages=joint_stages, **kernel_options)
    gate = shared.expert_gate(x)[0]
    return finish(second, shared_out, gate)


def _parameters_supported(block, x):
    from .low_latency_fp8 import Qwen4DecodeFp8Kernel
    shared = block.shared_expert
    re = block.experts.routed_experts
    up, down = shared.gate_up_proj, shared.down_proj
    if any(type(getattr(getattr(layer, 'scheme', None), 'fp8_linear', None))
           is not Qwen4DecodeFp8Kernel for layer in (up, down)):
        return False
    tensors = (block.gate.weight, re.w13_weight, re.w2_weight,
               re.w13_weight_scale, re.w2_weight_scale, up.weight,
               up.weight_scale, down.weight, down.weight_scale,
               shared.expert_gate.weight)
    specs = (((256, 2048), torch.bfloat16),
             ((256, 1024, 2048), torch.float8_e4m3fn),
             ((256, 2048, 512), torch.float8_e4m3fn),
             ((256, 1024, 1), torch.float32), ((256, 2048, 1), torch.float32),
             ((2048, 1024), torch.float8_e4m3fn), ((1024, 1), torch.float32),
             ((512, 2048), torch.float8_e4m3fn), ((2048, 1), torch.float32),
             ((1, 2048), torch.bfloat16))
    return (all(t.shape == shape and t.dtype == dtype and t.device == x.device
                for t, (shape, dtype) in zip(tensors, specs))
            and all(t.is_contiguous() for i, t in enumerate(tensors) if i not in (5, 7))
            and up.weight.stride() == (1, 2048)
            and down.weight.stride() == (1, 512))


def forward(x: torch.Tensor, layer_key: str,
            already_sequence_parallel: bool) -> torch.Tensor:
    block = _layers[layer_key]
    stats = _stats[layer_key]
    supported = (x.ndim == 2 and 1 <= x.shape[0] <= 16 and x.shape[1] == 2048
                 and x.dtype == torch.bfloat16 and x.is_cuda
                 and x.is_contiguous() and _parameters_supported(block, x)
                 and (x.shape[0] <= 4
                      or os.getenv("HCU_QWEN4_FP8_MOE_PREPARE", "0") == "1"))
    if supported:
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
        kernel = block.experts.routed_experts.quant_method.moe_kernel
        impl = None if kernel is None else kernel.fused_experts
        supported = (type(impl) is TritonExperts and impl.quant_config.use_fp8_w8a8
                     and impl.per_act_token_quant and impl.block_shape is None
                     and not impl.expects_unquantized_inputs and not impl.quantization_emulation
                     and impl.w1_bias is None and impl.w2_bias is None
                     and impl.activation_config.clamp_limit is None
                     and getattr(impl, '_lora_context', None) is None
                     and not impl._uses_post_gemm2_hook(x.shape[0]))
    if not supported:
        stats['fallback_eager_or_capture_calls'] += 1
        return block._hcu_fp8_joint_original_forward(x, already_sequence_parallel)
    stats['selected_eager_or_capture_calls'] += 1
    stats['selected_m'][str(x.shape[0])] += 1
    return moe(block, x)


def _fake(x, layer_key, already_sequence_parallel):
    return torch.empty_like(x)


direct_register_custom_op('hcu_qwen4_fp8_joint_moe', forward, fake_impl=_fake)


def audit():
    return {'enabled': os.getenv('HCU_QWEN4_FP8_JOINT_MOE', '0') == '1',
            'prepare_enabled': os.getenv('HCU_QWEN4_FP8_MOE_PREPARE', '0') == '1',
            'planned_stage1_requested': os.getenv('HCU_QWEN4_FP8_PLANNED_STAGE1', '0') == '1',
            'registry_kind': 'Model modules only; no request tensor cache',
            'counts_scope': 'Eager/graph capture; graph replay does not update Python counters',
            'layers': [{**v, 'selected_m': dict(v['selected_m'])} for v in _stats.values()]}


def enable_qwen4_fp8_joint_moe(module):
    required = ('HCU_QWEN4_FP8_JOINT_MOE', 'HCU_QWEN4_FP8_SMALL_QUANT',
                'HCU_QWEN4_FP8_EXPERTS',
                'HCU_QWEN4_FP8_SHARED_ACT_QUANT', 'HCU_QWEN4_FP8_MOE_ACT_QUANT')
    if any(os.getenv(name, '0') != '1' for name in required):
        return
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpSparseMoeBlock
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import CompressedTensorsW8A8Fp8MoEMethod
    ctx = get_current_vllm_config_or_none()
    if envs.VLLM_BATCH_INVARIANT or ctx is None or not isinstance(ctx.quant_config, CompressedTensorsConfig):
        return
    p = ctx.parallel_config
    if any(getattr(p, name) != 1 for name in ('tensor_parallel_size', 'pipeline_parallel_size', 'data_parallel_size')) or p.enable_expert_parallel:
        return
    if 'Qwen4ExpForConditionalGeneration' not in (getattr(ctx.model_config.hf_config, 'architectures', None) or []):
        return
    if torch.cuda.get_device_properties(0).gcnArchName.split(':', 1)[0] != 'gfx938':
        return
    selected = 0
    for name, block in module.named_modules():
        if type(block) is not Qwen4ExpSparseMoeBlock or hasattr(block, '_hcu_fp8_joint_original_forward'):
            continue
        runner, shared = block.experts, block.shared_expert
        re, router = runner.routed_experts, runner.router
        if not (block.tp_size == block.ep_size == 1 and not block.is_sequence_parallel
                and not block.enable_eplb and not block.replicate_shared_expert
                and not block.is_fused_shared_expert_enabled and shared is not None
                and type(shared.act_fn) is SiluAndMul and shared.expert_gate is block.shared_expert_gate
                and all(getattr(layer, 'bias', None) is None for layer in
                        (block.gate, shared.expert_gate, shared.gate_up_proj, shared.down_proj))
                and type(block.gate.quant_method) is UnquantizedLinearMethod
                and type(shared.expert_gate.quant_method) is UnquantizedLinearMethod
                and type(re.quant_method) is CompressedTensorsW8A8Fp8MoEMethod
                and type(router) is FusedTopKRouter and router.top_k == 8
                and router.global_num_experts == 256 and router.scoring_func == 'softmax'
                and router.eplb_state is None and re.expert_map is None
                and runner.routed_input_transform is None and runner.routed_output_transform is None
                and runner.routed_scaling_factor == 1.0 and not runner.enable_dbo
                and not runner._fse_fuse_gate and runner.moe_config.pcp_size == 1
                and re.activation == MoEActivation.SILU):
            continue
        if re.quant_method.static_input_scales or re.quant_method.weight_block_size is not None:
            continue
        key = runner.layer_name
        if key in _layers and _layers[key] is not block:
            raise RuntimeError(f'Duplicate Qwen4 FP8 MoE layer name: {key}')
        _layers[key] = block
        _stats[key] = {'name': name, 'selected_eager_or_capture_calls': 0,
                       'fallback_eager_or_capture_calls': 0, 'selected_m': Counter()}
        block._hcu_fp8_joint_original_forward = block.forward
        block._hcu_fp8_joint_key = key
        def fused_forward(self, hidden_states, already_sequence_parallel=False):
            return torch.ops.vllm.hcu_qwen4_fp8_joint_moe(
                hidden_states, self._hcu_fp8_joint_key, already_sequence_parallel)
        block.forward = MethodType(fused_forward, block)
        selected += 1
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info('Enabled joint shared/routed FP8 matmuls on %d MoE blocks', selected)
