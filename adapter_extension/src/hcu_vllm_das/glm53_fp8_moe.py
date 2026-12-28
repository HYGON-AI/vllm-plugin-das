# SPDX-License-Identifier: Apache-2.0
"""GLM DSA channel-FP8 experts, retaining Core models/loaders/modular MoE."""
from copy import copy, deepcopy
import torch
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import AiterFp8ChannelExperts
from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend, make_fp8_moe_kernel
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import CompressedTensorsMoEMethod
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import CompressedTensorsW8A8Fp8MoEMethod
from hcu_vllm_das.moe import aiter_fp8 as common


def is_hcu_gfx938():
    from vllm.platforms import current_platform
    return (current_platform.device_name == 'hcu' and torch.version.hip is not None
            and torch.cuda.is_available()
            and torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] == 'gfx938')


def problem(tokens):
    return common.Problem(tokens, 256, 512, 6144, 6144, 8, torch.bfloat16,
                          architecture='gfx938')


def validate_moe(moe):
    p = moe.moe_parallel_config
    if not (moe.moe_backend == 'aiter' and moe.in_dtype == torch.bfloat16
            and moe.activation == MoEActivation.SILU
            and p.tp_size == 8 and p.dp_size == 1 and not p.use_ep
            and p.pcp_size == 1 and p.sp_size == 1 and not p.enable_eplb
            and moe.num_logical_experts == 256 and moe.hidden_dim == 6144
            and moe.intermediate_size_per_partition == 256
            and moe.experts_per_token == 8 and not moe.has_bias and not moe.is_lora_enabled):
        raise ValueError('GLM channel FP8 requires ordinary TP8, H6144/I256/E256/top8, BF16 gated SiLU')


class Glm53ChannelConfig(CompressedTensorsConfig):
    @classmethod
    def for_moe(cls, source):
        if (source.kv_cache_scheme is not None or source.transform_config is not None
                or source.online_quantization_config is not None):
            raise ValueError('GLM AITER does not admit CT KV/transform/online quantization')
        result = cls(target_scheme_map=deepcopy(source.target_scheme_map),
                     ignore=deepcopy(source.ignore), quant_format=source.quant_format,
                     config=deepcopy(source.config), total_num_heads=source.total_num_heads,
                     total_num_kv_heads=source.total_num_kv_heads)
        result.packed_modules_mapping = deepcopy(source.packed_modules_mapping)
        result._add_fused_moe_to_target_scheme_map()
        return result

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        validate_moe(layer.moe_config)
        schemes = [self.get_scheme_dict(layer, f'{prefix}.{e}.{projection}')
                   for e in range(layer.moe_config.num_logical_experts)
                   for projection in (layer.ckpt_gate_proj_name,
                                      layer.ckpt_up_proj_name, layer.ckpt_down_proj_name)]
        if not schemes or schemes[0] is None or any(s != schemes[0] for s in schemes[1:]):
            raise ValueError('GLM FP8 requires identical non-ignored expert schemes')
        s = schemes[0]
        w, a = s['weights'], s['input_activations']
        if not (s['format'] == 'float-quantized' and s.get('output_activations') is None
                and w.type == 'float' and a.type == 'float'
                and w.num_bits == a.num_bits == 8
                and w.strategy == 'channel' and a.strategy == 'token'
                and w.symmetric and a.symmetric and not w.dynamic and a.dynamic
                and w.block_structure is None and a.block_structure is None):
            raise ValueError('GLM requires channel FP8 weights / dynamic token FP8 input')
        return Glm53ChannelMethod(w, a, layer.moe_config)


class Glm53ChannelExperts(AiterFp8ChannelExperts):
    @staticmethod
    def _supports_current_device():
        return is_hcu_gfx938()

    @staticmethod
    def _supports_parallel_config(p):
        return p.tp_size == 8 and p.dp_size == 1 and not p.use_ep and p.pcp_size == 1

    def __init__(self, moe_config, quant_config):
        validate_moe(moe_config)
        super().__init__(moe_config, quant_config)
        self.prepared = None

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        if (activation != MoEActivation.SILU or global_num_experts != 256
                or expert_map is not None or a1q_scale is not None or a2_scale is not None
                or expert_tokens_meta is not None or apply_router_weight_on_input):
            raise ValueError('GLM AITER input/routing mode is unsupported')
        if self.prepared is None:
            raise RuntimeError('GLM AITER weights are not prepared')
        self.prepared.validate_bindings((w1,w2,self.quant_config.w1_scale,self.quant_config.w2_scale))
        tokens = hidden_states.shape[0]
        if tokens == 0:
            return
        config = common.shared_config(problem(tokens), use_shuffle=True, solution_type=None)
        common.run(hidden_states,topk_weights,topk_ids,self.prepared,config,output=output)


class Glm53ChannelMethod(CompressedTensorsW8A8Fp8MoEMethod):
    def __init__(self, weight_quant, input_quant, moe):
        validate_moe(moe)
        CompressedTensorsMoEMethod.__init__(self,moe)
        self.weight_quant,self.input_quant = weight_quant,input_quant
        self.weight_block_size = None
        self.block_quant = self.static_input_scales = False
        self.fp8_backend = Fp8MoeBackend.AITER
        self.experts_cls = Glm53ChannelExperts
        self.prepared = None

    def process_weights_after_loading(self, layer):
        if not is_hcu_gfx938():
            raise ValueError('GLM AITER requires genuine gfx938 HCU')
        if (layer.apply_router_weight_on_input or layer.expert_map is not None
                or getattr(layer,'swiglu_limit',None) not in (None,0.0)
                or getattr(layer,'swiglu_alpha',None) not in (None,1.0)
                or getattr(layer,'swiglu_beta',None) not in (None,0.0)):
            raise ValueError('GLM AITER does not admit clamped/custom SwiGLU')
        tensors=(layer.w13_weight,layer.w2_weight,layer.w13_weight_scale,layer.w2_weight_scale)
        if self.prepared is not None and self.prepared.is_current(tensors):
            return
        selected = common.shared_config(problem(1), use_shuffle=True, solution_type=None)
        self.prepared=common.prepare_weights(*tensors,selected).copy_into(tensors)
        # Core creates raw staging parameters during checkpoint reload, then
        # restores Graph-owned kernel storage. Pack the new checkpoint first,
        # copy into those retained owners and construct quant/kernel bindings
        # against the final parameters, not the temporary staging allocation.
        from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
        info = get_layerwise_info(layer)
        if info.kernel_tensors is not None:
            names = ('w13_weight', 'w2_weight', 'w13_weight_scale', 'w2_weight_scale')
            retained = tuple(info.kernel_tensors[0][name] for name in names)
            self.prepared = self.prepared.copy_into(retained)
            for name, parameter in zip(names, retained):
                layer.register_parameter(name, parameter)
        self.moe_quant_config=self.get_fused_moe_quant_config(layer)
        self.moe_kernel=make_fp8_moe_kernel(self.moe_quant_config,self.moe,self.experts_cls,
                                          self.fp8_backend,routing_tables=layer._expert_routing_tables())
        experts=self.moe_kernel.fused_experts
        experts.prepared=self.prepared


def local_config(config):
    hf=config.model_config.hf_config
    family=getattr(hf,'model_type',None)
    if family=='deepseek_mtp':
        target=getattr(config.speculative_config,'target_model_config',None)
        family=getattr(getattr(target,'hf_config',None),'model_type',None)
    if family!='glm_moe_dsa':
        return config
    if (config.kernel_config.moe_backend != 'aiter'
            or config.model_config.quantization != 'compressed-tensors'
            or (getattr(hf,'hidden_size',None),getattr(hf,'n_routed_experts',None),
                getattr(hf,'moe_intermediate_size',None)) != (6144,256,2048)):
        return config
    if getattr(config.quant_config, 'quant_format', None) != 'float-quantized':
        return config
    if not isinstance(config.quant_config,CompressedTensorsConfig):
        raise ValueError('GLM AITER requires Core compressed-tensors config')
    if config.parallel_config.pipeline_parallel_size != 1:
        raise ValueError('GLM channel FP8 currently requires PP1')
    from .adapter_api import adapter_module
    op_disabled=adapter_module("kill_switch").op_disabled
    if op_disabled('vllm_aiter_fp8_moe'):
        raise ValueError('GLM AITER FP8 provider is disabled')
    result=copy(config)
    result.quant_config=Glm53ChannelConfig.for_moe(config.quant_config)
    return result


from vllm.models.deepseek_v32.nvidia.model import DeepseekV32ForCausalLM as CoreModel
from vllm.models.deepseek_v32.nvidia.mtp import DeepseekV32MTP as CoreMTP


def _bind_packed_sparse(model, config):
    """Use the same D576 reader for the admitted packed target and draft."""
    if getattr(config.model_config, "quantization", None) != "hcu_channel_w4a8":
        return model
    from hcu_adapter.features.dsa.glm_sparse_indexer import matches
    if matches(config):
        from .models.glm_loop.hcu.local_sparse import bind_sparse_reader
        bind_sparse_reader(model, config)
    return model


class Glm53ForCausalLM(CoreModel):
    def __new__(cls, *, vllm_config, prefix=''):
        if local_config(vllm_config) is vllm_config:
            # Preserve Core's platform entry point for every unadmitted config.
            from vllm.models.deepseek_v32 import GlmMoeDsaForCausalLM
            model = GlmMoeDsaForCausalLM(vllm_config=vllm_config, prefix=prefix)
            return _bind_packed_sparse(model, vllm_config)
        return super().__new__(cls)

    def __init__(self,*,vllm_config,prefix=''):
        super().__init__(vllm_config=local_config(vllm_config),prefix=prefix)
        bind_indexers(self,vllm_config)


class Glm53MTP(CoreMTP):
    def __new__(cls, *, vllm_config, prefix=''):
        if local_config(vllm_config) is vllm_config:
            # Preserve Core's platform entry point for every unadmitted config.
            from vllm.models.deepseek_v32 import DeepseekV32MTP
            from .quantization.channel_w4a8 import single_decoder_config

            cfg = single_decoder_config(vllm_config)
            model = DeepseekV32MTP(vllm_config=cfg, prefix=prefix)
            return _bind_packed_sparse(model, cfg)
        return super().__new__(cls)

    def __init__(self,*,vllm_config,prefix=''):
        super().__init__(vllm_config=local_config(vllm_config),prefix=prefix)
        bind_indexers(self,vllm_config)


def bind_indexers(model,config):
    if local_config(config) is config:
        return
    from hcu_adapter.bridges.vllm_dsa_indexer import bind_attention_indexer
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    for layer in model.modules():
        if isinstance(layer,DeepseekV32Attention):
            bind_attention_indexer(layer,config)
