# SPDX-License-Identifier: Apache-2.0
"""Distinct DSV4.1 CT W4A8 configuration, leaving official CT selection intact."""
from __future__ import annotations

from ..adapter_api import adapter_module as _adapter_module
import torch
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe import RoutedExperts, UnquantizedFusedMoEMethod
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig, CompressedTensorsLinearMethod
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import CompressedTensorsW8A8Fp8
from .dsv41_channel_fp8 import _is_hcu, _is_v41
from .ct_w4a8_schema import schema_matches as _schema

NAME = 'hcu_dsv41_ct_w4a8'


def use_pcp_ht_break(config, backend):
    """Only Core breakable PIECEWISE captures can replay dynamic HT eagerly."""
    if (backend != "deepep_high_throughput"
            or config.parallel_config.prefill_context_parallel_size <= 1
            or config.parallel_config.data_parallel_size != 1
            or getattr(config.parallel_config, "use_ubatching", False)
            or config.model_config.enforce_eager
            or getattr(config.model_config, "quantization", None) != "hcu_channel_w4a8"):
        return False
    from vllm.config import CUDAGraphMode

    compilation = config.compilation_config
    return (compilation.cudagraph_mode == CUDAGraphMode.PIECEWISE
            and compilation.use_breakable_cudagraph)


def validate_topology(config, moe):
    p, actual = config.parallel_config, moe.moe_parallel_config
    errors=[]
    for name in ('tensor_parallel_size','pipeline_parallel_size','decode_context_parallel_size'):
        if getattr(p,name) != 1: errors.append(name+' must be 1')
    if config.lora_config is not None or p.enable_eplb or p.enable_elastic_ep:
        errors.append('LoRA/EPLB/Elastic EP are outside the packed ownership contract')
    if (p.prefill_context_parallel_size > 1 and not config.model_config.enforce_eager
            and not use_pcp_ht_break(config, actual.all2all_backend)):
        errors.append("PCP>1 requires eager execution or breakable PIECEWISE channel HT")
    if any(type(v) is not int or v <= 0 for v in (p.data_parallel_size,p.prefill_context_parallel_size,moe.max_num_tokens)):
        errors.append('parallel widths/capacity must be positive integers')
    if actual.all2all_backend == 'allgather_reducescatter':
        from hcu_vllm_das.dspark_agrs import _capacity_from_metadata, is_owned_draft, token_capacity
        if is_owned_draft(config):
            if token_capacity(config) != _capacity_from_metadata(config):
                errors.append('DSpark query/verify capacity changed after construction')
            if not config.model_config.enforce_eager or p.prefill_context_parallel_size != 1:
                from hcu_vllm_das.dspark_graph import native_decode_dspark, validate_graph_capacity

                if not native_decode_dspark(config):
                    errors.append('DSpark AG-RS Graph requires native V41 TP1 DP/EP')
                else:
                    validate_graph_capacity(config, moe)
        else:
            from ..moe.channel_agrs import validate_target
            validate_target(config, moe)
    elif actual.all2all_backend == "deepep_auto":
        from ..moe.deepep_auto import validate_channel_auto
        validate_channel_auto(config, moe)
    elif actual.all2all_backend not in ('deepep_high_throughput','deepep_low_latency'):
        errors.append('DeepEP HT/LL/auto or Core AG-RS is required')
    if not actual.use_ep:
        errors.append('actual expert parallel ownership is required')
    from hcu_vllm_das.pcp_dspark_draft import moe_pcp_size
    expected_pcp = moe_pcp_size(config)
    if actual.tp_size != 1 or actual.dp_size != p.data_parallel_size or actual.pcp_size != expected_pcp or actual.ep_size != actual.dp_size*actual.pcp_size:
        errors.append(
            'MoE TP/DP/PCP/EP membership mismatch: '
            f'configured={(p.tensor_parallel_size, p.data_parallel_size, p.prefill_context_parallel_size)}, '
            f'actual={(actual.tp_size, actual.dp_size, actual.pcp_size, actual.ep_size)}')
    if moe.max_num_tokens != config.scheduler_config.max_num_batched_tokens:
        errors.append('MoE capacity must match scheduler budget')
    sizes=config.compilation_config.cudagraph_capture_sizes
    if sizes and max(sizes)>moe.max_num_tokens: errors.append('graph bucket exceeds token capacity')
    if type(actual.ep_size) is not int or actual.ep_size<=0:
        errors.append('EP size must be a positive integer')
    elif moe.num_experts % actual.ep_size or moe.num_local_experts != moe.num_experts//actual.ep_size:
        errors.append('expert count must match the actual EP group')
    if errors: raise ValueError('HCU CT W4A8 topology rejected: '+ '; '.join(errors))


class HcuDSV41CTW4A8Config(CompressedTensorsConfig):
    def _make_megamoe_method(self, scheme, layer, prefix):
        moe = layer.moe_config
        parallel = getattr(moe, "moe_parallel_config", None)
        cfg = get_current_vllm_config()
        pcp_ht_eager = (
            getattr(getattr(cfg, "model_config", None), "enforce_eager", False)
            and getattr(parallel, "tp_size", None) == 1
            and getattr(parallel, "dp_size", None) == 1
            and getattr(parallel, "use_deepep_ht_kernels", False)
            and not getattr(parallel, "use_deepep_ll_kernels", False)
            and getattr(moe, "pcp_size", None) in (4, 8)
            and getattr(moe, "ep_size", None) == getattr(moe, "pcp_size", None)
        )
        if pcp_ht_eager:
            from ..moe.dsv41_w4a8_megamoe import (
                HcuDSV41PCP4W4A8MegaMoEMethod, HcuDSV41W4A8MegaMoEMethod,
            )
            method = (HcuDSV41PCP4W4A8MegaMoEMethod if moe.pcp_size == 4
                      else HcuDSV41W4A8MegaMoEMethod)
            return method(
                scheme["weights"], scheme["input_activations"], moe, prefix)
        from ..moe.deepgemm_megamoe import (
            HcuDeepGemmMegaMoEMethod,
            supports_deepgemm_megamoe,
        )
        if supports_deepgemm_megamoe(moe, quant_mode="w4a8", layer=layer, config=cfg):
            return HcuDeepGemmMegaMoEMethod(
                scheme["weights"],
                scheme["input_activations"],
                moe,
                prefix,
                quant_mode="w4a8",
            )
        from ..moe.dsv41_w4a8_megamoe import (
            HcuDSV41PCP4W4A8MegaMoEMethod, HcuDSV41W4A8MegaMoEMethod,
        )
        method = (HcuDSV41PCP4W4A8MegaMoEMethod if moe.pcp_size == 4
                  else HcuDSV41W4A8MegaMoEMethod)
        return method(
            scheme["weights"], scheme["input_activations"], moe, prefix)

    @classmethod
    def get_name(cls): return NAME

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if user_quant not in (None,'compressed-tensors',NAME) or not _is_hcu() or not _is_v41(hf_config):
            return None
        if not isinstance(hf_quant_cfg,dict) or hf_quant_cfg.get('quant_method')!='compressed-tensors': return None
        groups=hf_quant_cfg.get('config_groups',{})
        if not isinstance(groups,dict): return None
        if any(isinstance(g,dict) and _schema(g.get('weights'),g.get('input_activations'))
               and g.get('format',hf_quant_cfg.get('format'))=='pack-quantized' for g in groups.values()):
            from hcu_vllm_das.ct_w4a8_activation import check_health
            check_health()
            return NAME
        return None

    @classmethod
    def from_config(cls, config):
        if not _is_hcu() or config.get('quant_method')!='compressed-tensors':
            raise ValueError('HCU CT W4A8 requires the native compressed-tensors checkpoint schema')
        from hcu_vllm_das.ct_w4a8_activation import check_health
        check_health()
        embed = config.get("engram_embed_quant")
        if embed is not None and (
            embed != "int4" or config.get("engram_embed_block_size") != 32
            or config.get("engram_embed_scale_dtype") != "bf16"
        ):
            raise ValueError("Expected INT4 Engram embeddings with BF16 scales per 32 values")
        result = super().from_config(config)
        result.engram_embed_int4 = embed == "int4"
        return result

    def _context_wkv_prefix(self, layer, prefix):
        """Use the draft WKV scheme for Core's synthetic stacked projection."""
        from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
            should_ignore_layer,
        )

        if should_ignore_layer(
            prefix, ignore=self.ignore, fused_mapping=self.packed_modules_mapping
        ) or self.get_scheme_dict(layer, prefix) is not None:
            return prefix
        config = get_current_vllm_config().model_config.hf_text_config
        base = prefix.removesuffix("context_wkv_proj")
        sources = [
            f"{base}layers.{config.num_hidden_layers + i}.attn.wkv"
            for i in range(len(layer.output_sizes))
        ]
        scheme = self.get_scheme_dict(layer, sources[0])
        if any(self.get_scheme_dict(layer, name) != scheme for name in sources[1:]):
            raise ValueError("DSpark context WKV shards require the same CT scheme")
        return sources[0] if scheme is not None else prefix

    def get_quant_method(self, layer, prefix):
        from hcu_vllm_das.ct_w4a8_activation import check_health
        check_health()
        if not isinstance(layer,RoutedExperts):
            if isinstance(layer, LinearBase) and prefix.rsplit(".", 1)[-1] == "context_wkv_proj":
                from vllm.model_executor.layers.linear import MergedColumnParallelLinear

                if isinstance(layer, MergedColumnParallelLinear):
                    prefix = self._context_wkv_prefix(layer, prefix)
            method=super().get_quant_method(layer,prefix)
            if isinstance(layer,LinearBase) and isinstance(method,CompressedTensorsLinearMethod) and isinstance(layer.scheme,CompressedTensorsW8A8Fp8):
                HcuDSV41ChannelFP8LinearMethod = _adapter_module('channel_fp8_empty_linear').HcuDSV41ChannelFP8LinearMethod
                return HcuDSV41ChannelFP8LinearMethod(self)
            if isinstance(layer,LinearBase) and type(method) is CompressedTensorsLinearMethod:
                from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import CompressedTensorsW8A8Int8
                if type(layer.scheme) is CompressedTensorsW8A8Int8:
                    from .dsv41_int8_linear import HcuDSV41Int8LinearMethod
                    return HcuDSV41Int8LinearMethod(self)
            return method
        # Update only this owned config's public parsed map, mirroring native
        # Linear target expansion without replacing a selector or calling its CPU constructor.
        if 'Linear' in self.target_scheme_map:
            self.target_scheme_map.setdefault('RoutedExperts',self.target_scheme_map['Linear'])
        schemes=[self.get_scheme_dict(layer,f'{prefix}.0.{n}') for n in
                 (layer.ckpt_gate_proj_name,layer.ckpt_up_proj_name,layer.ckpt_down_proj_name)]
        if not all(s==schemes[0] for s in schemes):
            raise ValueError('All W4A8 expert projections require the same scheme')
        s=schemes[0]
        if s is None: return UnquantizedFusedMoEMethod(layer.moe_config)
        if not _schema(s.get('weights'),s.get('input_activations')):
            return super().get_quant_method(layer,prefix)
        if s.get('format')!='pack-quantized': raise ValueError('HCU W4A8 requires pack-quantized weights')
        if layer.moe_config.moe_backend == "deep_gemm_mega_moe":
            from .dsv41_channel_fp8 import _field
            if _field(s["weights"], "actorder") or s.get("output_activations"):
                raise ValueError("DSV4.1 MegaMoE requires plain channel INT4/token INT8")
            return self._make_megamoe_method(s, layer, prefix)
        return make_packed_method(s, layer.moe_config)


def make_packed_method(scheme, moe):
    """Share the packed DeepGEMM contract across channel INT4 checkpoints."""
    from .ct_w4a8_method import HcuCTW4A8MoEMethod

    config = get_current_vllm_config()
    validate_topology(config, moe)
    return HcuCTW4A8MoEMethod(
        scheme["weights"], scheme["input_activations"], moe, config,
    )
