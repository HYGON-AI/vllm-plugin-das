# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4 TP1 decode profiles over native packed W4A8 experts."""
import os
from types import MethodType

import torch
from vllm.utils.torch_utils import direct_register_custom_op

from .. import slimquant_activation as lifecycle

_layers = {}
_stats = {}


def eligible_experts(method, layer, x):
    if not (
        os.getenv("HCU_QWEN4_W4A8_TINY_MOE", "0") == "1"
        and method._static_weight_generation
        and not method._use_ep
        and x.dtype == torch.bfloat16
        and 1 <= x.shape[0] <= 4
        and layer._slimquant_geometry == (256, 2048, 512)
        and method.moe.experts_per_token == 8
        and torch.cuda.get_device_properties(x.device).gcnArchName.split(":", 1)[0] == "gfx938"
    ):
        return False
    w1, w2, prepared = method._prepared
    return (
        w1.shape == (256, 1024, 1024)
        and w2.shape == (256, 2048, 256)
        and w1.dtype == w2.dtype == torch.uint8
        and w1.is_contiguous() and w2.is_contiguous()
        and prepared.layout == "marlin"
        and prepared.decision.family == "moe_c"
    )


def _parameters(block, x):
    from .low_latency_w8a8 import Qwen4DecodeInt8Kernel
    from .low_latency_w8a8_shared import Qwen4SharedDownKernel

    shared = block.shared_expert
    routed = block.experts.routed_experts
    method = routed.quant_method
    if not routed._slimquant_ready or not eligible_experts(method, routed, x):
        return None
    if (
        type(shared.gate_up_proj.scheme.kernel) is not Qwen4DecodeInt8Kernel
        or type(shared.down_proj.scheme.kernel) is not Qwen4SharedDownKernel
    ):
        return None
    up, ups, ins, izp, azp = shared.gate_up_proj.scheme.kernel._get_layer_params(shared.gate_up_proj)
    down, downs, dins, dizp, dazp = shared.down_proj.scheme.kernel._get_layer_params(shared.down_proj)
    if any(t is not None for t in (ins, izp, azp, dins, dizp, dazp)):
        return None
    tensors = (block.gate.weight, up, ups, down, downs, shared.expert_gate.weight)
    specs = (
        ((256, 2048), torch.bfloat16), ((2048, 1024), torch.int8),
        ((1024, 1), torch.float32), ((512, 2048), torch.int8),
        ((2048, 1), torch.float32), ((1, 2048), torch.bfloat16),
    )
    if not all(t.shape == shape and t.dtype == dtype and t.device == x.device
               for t, (shape, dtype) in zip(tensors, specs)):
        return None
    if not all(t.is_contiguous() for i, t in enumerate(tensors) if i not in (1, 3)):
        return None
    if up.stride() != (1, 2048) or down.stride() != (1, 512):
        return None
    return tensors


def _forward(x: torch.Tensor, key: str, already_sequence_parallel: bool) -> torch.Tensor:
    block = _layers[key]
    if (x.ndim != 2 or x.shape != (3, 2048) or x.dtype != torch.bfloat16
            or not x.is_cuda or not x.is_contiguous()):
        _stats[key]["fallback"] += 1
        return block._hcu_original_w4a8_forward(x, already_sequence_parallel)
    tensors = _parameters(block, x)
    if tensors is None:
        _stats[key]["unsupported_tensors"] += 1
        return block._hcu_original_w4a8_forward(x, already_sequence_parallel)
    lifecycle.check_health()
    try:
        from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
    except ImportError:
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import _get_padding_mask as get_moe_padding_mask
    from .low_latency_w4a8_fused import block as native_block
    from .ct_w4a8 import Qwen4CTPackedAiterExperts

    gate, up, ups, down, downs, shared_gate = tensors
    method = block.experts.routed_experts.quant_method
    w1, w2, prepared = method._prepared
    # The fused launch contract uses explicit BM16 slots. Preserve the
    # original module forward if a provider update selects another layout.
    import aiter.fused_moe_c as moec
    configs = [moec.try_get_optimal_moe_config_marlin(
        w1.shape, w2.shape, 8, "int8_w4a8", 3, is_bottom=bottom,
        use_moe_wna16_cuda=True,
    ) for bottom in (False, True)]
    if any(c["BLOCK_SIZE_M"] != 16 for c in configs):
        _stats[key]["unsupported_tensors"] += 1
        return block._hcu_original_w4a8_forward(x, already_sequence_parallel)
    _stats[key]["selected"] += 1
    return native_block(
        x, gate, w1, w2, prepared, up, ups, down, downs, shared_gate,
        renormalize=block.experts.router.renormalize,
        padding=get_moe_padding_mask(x.shape[0]),
        canonical_scales=type(method) is Qwen4CTPackedAiterExperts,
    )


def _fake(x, key, already_sequence_parallel):
    return torch.empty_like(x)


direct_register_custom_op("hcu_qwen4_w4a8_moe", _forward, fake_impl=_fake)


def audit():
    return dict(
        enabled=os.getenv("HCU_QWEN4_W4A8_TINY_MOE", "0") == "1",
        block_enabled=os.getenv("HCU_QWEN4_W4A8_BLOCK", "0") == "1",
        layers=[dict(key=key, **values) for key, values in _stats.items()],
        scope="Counts cover eager/graph capture; replay does not execute Python counters. Registry retains model modules only.",
    )


def enable(module):
    if (os.getenv("HCU_QWEN4_W4A8_TINY_MOE", "0") != "1"
            or os.getenv("HCU_QWEN4_W4A8_BLOCK", "0") != "1"):
        return
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpSparseMoeBlock
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from ..slimquant import SlimQuantConfig
    from ..slimquant_packed_aiter import SlimQuantPackedAiterExperts
    from .ct_w4a8 import Qwen4CTPackedAiterExperts
    from .decode_profile import is_ct_decode_config

    context = get_current_vllm_config_or_none()
    if envs.VLLM_BATCH_INVARIANT or context is None:
        return
    ct_profile = is_ct_decode_config(context.quant_config)
    if type(context.quant_config) is not SlimQuantConfig and not ct_profile:
        return
    p = context.parallel_config
    if (p.tensor_parallel_size != 1 or p.pipeline_parallel_size != 1
            or p.data_parallel_size != 1 or p.enable_expert_parallel):
        return
    if "Qwen4ExpForConditionalGeneration" not in (context.model_config.hf_config.architectures or []):
        return
    if torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx938":
        return
    # This profile changes only launch geometry for the full-vocabulary INT8
    # head after the W4A8 model/TP/architecture admission above.
    from . import low_latency_int8_head
    low_latency_int8_head._w4a8_m1_profile = True
    from . import low_latency_w8a8_hc
    low_latency_w8a8_hc._w4a8_down_2warps = (
        os.getenv("HCU_QWEN4_W4A8_HC_DOWN_2WARPS", "0") == "1"
    )
    count = 0
    for name, block in module.named_modules():
        if type(block) is not Qwen4ExpSparseMoeBlock or hasattr(block, "_hcu_original_w4a8_forward"):
            continue
        runner = block.experts
        router = runner.router
        routed = runner.routed_experts
        shared = block.shared_expert
        if not (
            block.tp_size == block.ep_size == 1
            and not block.is_sequence_parallel and not block.enable_eplb
            and not block.replicate_shared_expert and not block.is_fused_shared_expert_enabled
            and shared is not None and getattr(shared, "_hcu_shared_gate_compatible", False)
            and hasattr(shared, "_hcu_original_shared_forward")
            and type(block.gate.quant_method) is UnquantizedLinearMethod and block.gate.bias is None
            and type(routed.quant_method) is (
                Qwen4CTPackedAiterExperts if ct_profile else SlimQuantPackedAiterExperts
            )
            and routed.quant_method._static_weight_generation
            and type(router) is FusedTopKRouter and router.top_k == 8
            and router.global_num_experts == 256 and router.scoring_func == "softmax"
            and router.eplb_state is None and runner.routed_input_transform is None
            and runner.routed_output_transform is None and runner.routed_scaling_factor == 1.0
            and not runner.enable_dbo and not runner._fse_fuse_gate
        ):
            continue
        # vLLM persists custom-op string arguments in its AOT cache. Layer
        # names survive a worker restart; process-local object ids do not.
        key = runner.layer_name
        if key in _layers and _layers[key] is not block:
            raise RuntimeError(f"Duplicate Qwen4 W4A8 layer name: {key}")
        _layers[key] = block
        _stats[key] = dict(name=name, selected=0, fallback=0, unsupported_tensors=0)
        block._hcu_original_w4a8_forward = block.forward
        block._hcu_w4a8_key = key

        def forward(self, hidden_states, already_sequence_parallel=False):
            return torch.ops.vllm.hcu_qwen4_w4a8_moe(
                hidden_states, self._hcu_w4a8_key, already_sequence_parallel
            )

        block.forward = MethodType(forward, block)
        count += 1
    from vllm.logger import init_logger
    init_logger("vllm.hcu_qwen4").info("Enabled native packed W4A8 decode fusion on %d MoE blocks", count)
