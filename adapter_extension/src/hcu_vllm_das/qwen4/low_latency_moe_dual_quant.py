# SPDX-License-Identifier: Apache-2.0
"""Opt-in, single-rank tiny-MoE router/dual-quant fusion.

The registry owns model modules only. Activations and quantized inputs are
explicit per-call values; none are cached across requests or graph replays.
"""
import os
from collections import Counter
from types import MethodType
import torch
from vllm.utils.torch_utils import direct_register_custom_op

_layers = {}
_stats = {}


def _parameters(block, x):
    from .low_latency_w8a8 import Qwen4DecodeInt8Kernel
    from .low_latency_w8a8_shared import Qwen4SharedDownKernel
    shared=block.shared_expert;re=block.experts.routed_experts
    if type(shared.gate_up_proj.scheme.kernel) is not Qwen4DecodeInt8Kernel or type(shared.down_proj.scheme.kernel) is not Qwen4SharedDownKernel:
        return None
    up,ups,ins,izp,azp=shared.gate_up_proj.scheme.kernel._get_layer_params(shared.gate_up_proj)
    down,downs,dins,dizp,dazp=shared.down_proj.scheme.kernel._get_layer_params(shared.down_proj)
    if any(t is not None for t in (ins,izp,azp,dins,dizp,dazp)):return None
    tensors=(block.gate.weight,re.w13_weight,re.w2_weight,re.w13_weight_scale,re.w2_weight_scale,up,ups,down,downs,shared.expert_gate.weight)
    specs=(((256,2048),torch.bfloat16),((256,1024,2048),torch.int8),((256,2048,512),torch.int8),((256,1024,1),torch.float32),((256,2048,1),torch.float32),((2048,1024),torch.int8),((1024,1),torch.float32),((512,2048),torch.int8),((2048,1),torch.float32),((1,2048),torch.bfloat16))
    if not all(t.shape==shape and t.dtype==dtype and t.device==x.device for t,(shape,dtype) in zip(tensors,specs)):return None
    if not all(t.is_contiguous() for i,t in enumerate(tensors) if i not in (5,7)):return None
    if up.stride()!=(1,2048) or down.stride()!=(1,512):return None
    return tensors


def forward(x:torch.Tensor,layer_key:str,already_sequence_parallel:bool)->torch.Tensor:
    block=_layers[layer_key];stats=_stats[layer_key]
    if x.ndim!=2 or not 1<=x.shape[0]<=4 or x.shape[1]!=2048 or x.dtype!=torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
        stats['fallback_eager_or_capture_calls']+=1
        return block._hcu_original_dual_quant_forward(x,already_sequence_parallel)
    tensors=_parameters(block,x)
    if tensors is None:
        stats['unsupported_tensor_eager_or_capture_calls']+=1
        return block._hcu_original_dual_quant_forward(x,already_sequence_parallel)
    try:
        from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
    except ImportError:
        # vLLM 0.33 keeps the same native padding contract under this name.
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            _get_padding_mask as get_moe_padding_mask,
        )
    if os.getenv('HCU_QWEN4_MOE_JOINT_PROJ','1')=='1' and os.getenv('HCU_QWEN4_MOE_FINISH_FUSION','1')=='1' and os.getenv('HCU_QWEN4_MOE_PAIR_QUANT','1')=='1':
        from .low_latency_moe_joint_proj_candidate import moe
    elif os.getenv('HCU_QWEN4_MOE_FINISH_FUSION','1')=='1':
        from .low_latency_moe_finish_candidate import moe
    else:
        from .low_latency_moe_dual_quant_candidate import moe
    stats['selected_eager_or_capture_calls']+=1
    stats['selected_m'][str(x.shape[0])]+=1
    kwargs = {}
    if all(os.getenv(key, '1') == '1' for key in ('HCU_QWEN4_MOE_JOINT_PROJ', 'HCU_QWEN4_MOE_FINISH_FUSION', 'HCU_QWEN4_MOE_PAIR_QUANT')):
        if os.getenv('HCU_QWEN4_MOE_ROUTE_CAPTURE','0')=='1':
            kwargs['diagnostic_key']=layer_key
        tile = os.getenv('HCU_QWEN4_MOE_JOINT_DOWN_TILE', '32')
        kwargs['down_bn'] = 32 if tile == '32' else 16
    if os.getenv('HCU_QWEN4_MOE_FINISH_FUSION','1') == '1':
        kwargs['pair_quant'] = os.getenv('HCU_QWEN4_MOE_PAIR_QUANT','1') == '1'
    if (os.getenv('HCU_QWEN4_ROUTER_PROJECT_QUANT','1')=='1' and x.shape[0]==3
            and os.getenv('HCU_QWEN4_MOE_SCHEDULE_GROUP','32')=='32'
            and kwargs.get('down_bn')==32 and kwargs.get('pair_quant')
            and os.getenv('HCU_QWEN4_ROUTE_SELECT','1')=='1'
            and os.getenv('HCU_QWEN4_MOE_ROUTE_CAPTURE','0')!='1'):
        from .low_latency_router_project_quant_candidate import moe as router_moe
        stats['router_project_quant_eager_or_capture_calls']=stats.get('router_project_quant_eager_or_capture_calls',0)+1
        return router_moe(x,*tensors,renormalize=block.experts.router.renormalize,padding=get_moe_padding_mask(x.shape[0]))
    return moe(x,*tensors,renormalize=block.experts.router.renormalize,padding=get_moe_padding_mask(x.shape[0]),**kwargs)


def _fake(x,layer_key,already_sequence_parallel):return torch.empty_like(x)

direct_register_custom_op('hcu_qwen4_moe_dual_quant',forward,fake_impl=_fake)


def audit():
    return {'router_project_quant':os.getenv('HCU_QWEN4_ROUTER_PROJECT_QUANT','1')=='1',
            'tile_schedule_group':int(os.getenv('HCU_QWEN4_MOE_SCHEDULE_GROUP','32')),
            'route_quant_parallel':os.getenv('HCU_QWEN4_ROUTE_QUANT_PARALLEL','1')=='1',
            'joint_down_tile':32 if os.getenv('HCU_QWEN4_MOE_JOINT_DOWN_TILE','32')=='32' else 16,
            'joint_projection':os.getenv('HCU_QWEN4_MOE_JOINT_PROJ','1')=='1',
            'route_select':os.getenv('HCU_QWEN4_ROUTE_SELECT','1')=='1',
            'enabled':os.getenv('HCU_QWEN4_MOE_DUAL_QUANT','1')=='1',
            'finish_fusion':os.getenv('HCU_QWEN4_MOE_FINISH_FUSION','1')=='1',
            'pair_quant':os.getenv('HCU_QWEN4_MOE_PAIR_QUANT','1')=='1',
            'registry_kind':'Model module references only; no request/input tensor cache',
            'counts_scope':'Python eager/graph-capture invocations; CUDA graph replay does not rerun these counters',
            'layers':[{'key':k,**v,'selected_m':dict(v['selected_m'])} for k,v in _stats.items()]}


def enable_qwen4_moe_dual_quant(module):
    if os.getenv('HCU_QWEN4_MOE_DUAL_QUANT','1')!='1':return
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from hcu_vllm_das.slimquant import SlimQuantW8A8Config
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpSparseMoeBlock
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_int8 import CompressedTensorsW8A8Int8MoEMethod
    ctx=get_current_vllm_config_or_none()
    if envs.VLLM_BATCH_INVARIANT or ctx is None or not isinstance(ctx.quant_config,SlimQuantW8A8Config):return
    p=ctx.parallel_config
    if p.tensor_parallel_size!=1 or p.data_parallel_size!=1 or p.pipeline_parallel_size!=1 or p.enable_expert_parallel:return
    if 'Qwen4ExpForConditionalGeneration' not in (getattr(ctx.model_config.hf_config,'architectures',None) or []):return
    if torch.cuda.get_device_properties(0).gcnArchName.split(':',1)[0]!='gfx938':return
    selected=0
    for name,block in module.named_modules():
        if type(block) is not Qwen4ExpSparseMoeBlock or hasattr(block,'_hcu_original_dual_quant_forward'):continue
        runner=block.experts;shared=block.shared_expert;router=runner.router;re=runner.routed_experts
        if not (block.tp_size==block.ep_size==1 and not block.is_sequence_parallel and not block.enable_eplb
                and not block.replicate_shared_expert and not block.is_fused_shared_expert_enabled
                and shared is not None and getattr(shared,'_hcu_shared_gate_compatible',False)
                and hasattr(shared,'_hcu_original_shared_forward') and type(shared.act_fn) is SiluAndMul
                and type(block.gate.quant_method) is UnquantizedLinearMethod and block.gate.bias is None
                and type(re.quant_method) is CompressedTensorsW8A8Int8MoEMethod
                and type(router) is FusedTopKRouter and router.top_k==8 and router.global_num_experts==256
                and router.scoring_func=='softmax' and router.eplb_state is None
                and runner.routed_input_transform is None and runner.routed_output_transform is None
                and runner.routed_scaling_factor==1.0 and not runner.enable_dbo and not runner._fse_fuse_gate):continue
        # Persist the model's stable owner name in compiled custom-op calls.
        key=runner.layer_name
        if key in _layers and _layers[key] is not block:
            raise RuntimeError(f'Duplicate Qwen4 MoE layer prefix: {key}')
        _layers[key]=block
        _stats[key]={'name':name,'selected_eager_or_capture_calls':0,'fallback_eager_or_capture_calls':0,'unsupported_tensor_eager_or_capture_calls':0,'selected_m':Counter()}
        block._hcu_original_dual_quant_forward=block.forward
        block._hcu_dual_quant_key=key
        def fused_forward(self,hidden_states,already_sequence_parallel=False):
            return torch.ops.vllm.hcu_qwen4_moe_dual_quant(hidden_states,self._hcu_dual_quant_key,already_sequence_parallel)
        block.forward=MethodType(fused_forward,block);selected+=1
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info('Enabled Qwen4 explicit router/dual-quant fusion on %d single-rank MoE blocks',selected)
