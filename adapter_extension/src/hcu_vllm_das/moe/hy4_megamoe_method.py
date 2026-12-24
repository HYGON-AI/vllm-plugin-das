# SPDX-License-Identifier: Apache-2.0
"""HY4 MegaMoE admission and native 0.33 compressed-tensors loading."""
import os
from collections.abc import Mapping
from types import MethodType

import torch
from vllm.config import get_current_vllm_config
from vllm.distributed import get_ep_group
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import CompressedTensorsW8A8Fp8MoEMethod

from .dsv41_megamoe import DSV41MegaMoEMethodMixin
from .dsv41_w4a8_megamoe import HcuDSV41W4A8MegaMoEMethod
from .hy4_megamoe import Hy4MegaKernel, _group_buffer, pack_hy4_mega_weights


def _unpack_ct_words(words):
    """Decode CT's low-nibble-first offset-binary weights for HY4 packing."""
    if words.dtype != torch.int32:
        raise ValueError('Expected INT32 compressed-tensors weight_packed')
    pairs = words.contiguous().view(torch.uint8)
    return torch.stack((pairs & 15, pairs >> 4), dim=-1).flatten(-2) ^ 8


def validate_config(config, moe, *, w4a8):
    from .. import static_eplb_runtime as static
    from ..quantization.hy4_ct_policy import is_hy4

    offload = getattr(config, 'offload_config', None)
    if offload is not None and (
            offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size):
        raise ValueError('HY4 MegaMoE does not support model weight offloading')
    if getattr(config.model_config, 'enable_sleep_mode', False):
        raise ValueError('HY4 MegaMoE IPC buffers do not support sleep mode')
    p = config.parallel_config
    actual = moe.moe_parallel_config
    common = (
        is_hy4(config.model_config.hf_config)
        and config.model_config.dtype == torch.bfloat16
        and p.tensor_parallel_size == p.pipeline_parallel_size == p.decode_context_parallel_size == 1
        and p.enable_expert_parallel and actual.use_ep and actual.ep_size == 16
        and (actual.tp_size, actual.dp_size, actual.pcp_size)
        == (1, p.data_parallel_size, p.prefill_context_parallel_size)
        and p.expert_placement_strategy == 'linear'
        and not any(getattr(p, name, False) for name in
                    ('enable_dbo', 'enable_eplb', 'enable_elastic_ep', 'use_ubatching'))
        and config.lora_config is None
        and moe.in_dtype == torch.bfloat16 and not moe.has_bias
        and not moe.is_lora_enabled and not moe.is_sequence_parallel
        and moe.is_act_and_mul and moe.activation.value == 'silu'
        and moe.swiglu_alpha is None and moe.swiglu_beta is None
        and moe.num_logical_experts == 256
        and (moe.hidden_dim, moe.intermediate_size_per_partition, moe.experts_per_token) == (6144, 2048, 8)
        and moe.num_local_experts * 16 == moe.num_experts
    )
    r16 = static.enabled(config)
    prefill = (
        config.model_config.enforce_eager
        and (p.prefill_context_parallel_size, p.data_parallel_size) == (16, 1)
        and p.all2all_backend == 'deepep_high_throughput'
        and ((r16 and moe.num_experts == 272)
             or (w4a8 and not r16 and moe.num_experts == 256
                 and os.getenv('W4A8_HANG_FIX') == '1'))
    )
    decode = (
        not w4a8 and not r16 and moe.num_experts == 256
        and (p.prefill_context_parallel_size, p.data_parallel_size) == (1, 16)
        and p.all2all_backend == 'deepep_low_latency'
    )
    if not common or not (prefill or decode):
        raise ValueError('HY4 MegaMoE requires BF16 TP1/PP1/DCP1 EP16: '
                         'PCP16 static R16 prefill, W4A8 hang-fix prefill without R16, '
                         'or channel FP8 DP16 low-latency decode')
    if r16:
        options = static.read_options(config)
        if options.recording or options.num_redundant_experts != 16:
            raise ValueError('HY4 MegaMoE requires a deployed static R16 map')
        static.validate_config(config)
    return decode


def provider(*, w4a8):
    import deepgemm.mega as mega
    from deepgemm.version import git_hash

    if git_hash == 'fcff57a':
        raise RuntimeError('Install a DeepGEMM build with HY4 (8,6144,2048) MegaMoE kernels')
    if w4a8:
        native = getattr(mega._C, 'w4a8_mega_moe', None)
        if not callable(native) or any(name not in (native.__doc__ or '') for name in
                                      ('l1_weights_sf_div16', 'l2_weights_sf_div16')):
            raise RuntimeError('HY4 W4A8 MegaMoE requires persistent pre-divided scales')
        if os.getenv('W4A8_HANG_FIX') == '1' and not callable(
                getattr(mega._C, 'w4a8_mega_moe_hang_fix', None)):
            raise RuntimeError('Install the DeepGEMM W4A8 hang_fix extension')
    return mega


class HY4MegaMoEMethodMixin(DSV41MegaMoEMethodMixin):
    supports_static_eplb = True
    w4a8 = False

    def __init__(self, weight_quant, input_quant, moe, prefix):
        FusedMoEMethodBase.__init__(self, moe)
        cfg = get_current_vllm_config()
        self.decode = validate_config(cfg, moe, w4a8=self.w4a8)
        self.weight_quant, self.input_quant = weight_quant, input_quant
        self._prefix = prefix
        self._processed = False
        self._failure = None
        self.mega = provider(w4a8=self.w4a8)
        if self.decode:
            self.buffer_capacity = max(cfg.scheduler_config.max_num_batched_tokens,
                                       cfg.compilation_config.max_cudagraph_capture_size or 0)
        elif self.w4a8:
            rows = (cfg.scheduler_config.max_num_batched_tokens + 15) // 16
            # Hang-fix owns two native workspaces: at 4096 rows HY4 EP16
            # consumes 29.27 GiB/rank, starving the 88K KV cache at 0.70 util.
            # Keep the default 2560-row tile. A larger tile can avoid splitting
            # a prefill step when the deployment has sufficient KV headroom.
            limit = 4096
            if os.getenv('W4A8_HANG_FIX') == '1':
                limit = 2560
                if isinstance(cfg.additional_config, Mapping):
                    limit = cfg.additional_config.get('hy4_megamoe_prefill_max_rows', limit)
                if type(limit) is not int or not 64 <= limit <= 4096 or limit % 64:
                    raise ValueError(
                        'hy4_megamoe_prefill_max_rows must be a multiple of 64 in [64, 4096]'
                    )
            self.buffer_capacity = min(limit, ((rows + 63) // 64) * 64)
        else:
            self.buffer_capacity = 2560

    def _buffer(self, layer):
        if (layer.apply_router_weight_on_input
                or layer.expert_map_manager.num_fused_shared_experts
                or layer.swiglu_limit != 10):
            raise ValueError('HY4 MegaMoE requires separate shared experts, output routing and clamp=10')
        ep = get_ep_group()
        if ep.world_size != 16:
            raise ValueError('HY4 MegaMoE requires a 16-rank EP group')
        buf = _group_buffer(self.mega, ep, layer.global_num_experts,
                            self.buffer_capacity, w4a8=self.w4a8)
        if self.w4a8 and os.getenv('W4A8_HANG_FIX') == '1' and getattr(buf, '_w4a8_hang_fix', None) is None:
            raise RuntimeError('DeepGEMM buffer did not install the W4A8 hang_fix staging protocol')
        return buf

    def _install(self, layer, packed, buffer):
        ep = get_ep_group()
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        self.moe_kernel = Hy4MegaKernel(self.mega, packed, buffer, ep,
                                       layer.swiglu_limit, decode=self.decode)
        self._processed = True


class HcuHY4FP8MegaMoEMethod(HY4MegaMoEMethodMixin, CompressedTensorsW8A8Fp8MoEMethod):
    def __init__(self, weight_quant, input_quant, moe, prefix):
        super().__init__(weight_quant, input_quant, moe, prefix)
        self.weight_block_size = None
        self.block_quant = self.static_input_scales = False

    def get_fused_moe_quant_config(self, layer):
        from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
        return FusedMoEQuantConfig.make(
            torch.float8_e4m3fn, w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale, per_act_token_quant=True,
            per_out_ch_quant=True, gemm1_clamp_limit=layer.swiglu_limit)

    @torch.inference_mode()
    def _process_weights(self, layer):
        if self._processed:
            raise RuntimeError('Restart HY4 MegaMoE before reloading packed weights')
        w1, w2 = layer.w13_weight, layer.w2_weight
        s1, s2 = layer.w13_weight_scale, layer.w2_weight_scale
        # Newer DeepGEMM uses the buffer capacity to choose FP8 weight layout.
        # Allocate it first so packing and launch select the same kernel.
        buffer = self._buffer(layer)
        packed = pack_hy4_mega_weights(self.mega, w1, w2, s1, s2)
        pairs = ((w1, packed[0][0]), (s1, packed[0][1]),
                 (w2, packed[1][0]), (s2, packed[1][1]))
        if any(p.dtype != t.dtype or p.numel() != t.numel() for p, t in pairs):
            raise ValueError('HY4 MegaMoE repacking changed checkpoint element count/dtype')
        for param, tensor in pairs:
            param.data = tensor.reshape(param.shape)
        self._install(layer, packed, buffer)


class HcuHY4W4A8MegaMoEMethod(HY4MegaMoEMethodMixin, HcuDSV41W4A8MegaMoEMethod):
    w4a8 = True

    @torch.inference_mode()
    def _process_weights(self, layer):
        if self._processed or self._packed.state != 'loaded':
            raise RuntimeError('Restart HY4 MegaMoE before reloading packed weights')
        self._packed.require_complete(self._prefix)
        h, i = self.moe.hidden_dim, self.moe.intermediate_size_per_partition
        for meta, shape in ((layer.w13_weight_shape, (i, h)), (layer.w2_weight_shape, (h, i))):
            if not torch.equal(meta, meta.new_tensor(shape).expand_as(meta)):
                raise ValueError('Unexpected HY4 compressed-tensors expert weight_shape')
        buffer = self._buffer(layer)
        self._packed.state = 'packing'
        w1, w2 = layer.w13_weight_packed, layer.w2_weight_packed
        p1, p2 = w1.data.view(torch.int8), w2.data.view(torch.int8)
        s1, s2 = layer.w13_weight_scale.data.squeeze(-1), layer.w2_weight_scale.data.squeeze(-1)
        for idx in range(w1.shape[0]):
            row = slice(idx, idx + 1)
            l1, l2 = self.mega.transform_weights_for_mega_moe(
                (_unpack_ct_words(w1[row]), s1[row]),
                (_unpack_ct_words(w2[row]), s2[row]), mode='w4a8')
            p1[row].copy_(l1[0])
            p2[row].copy_(l2[0])
            s1[row].copy_(l1[1])
            s2[row].copy_(l2[1])
        s1.div_(16)
        s2.div_(16)
        # Core's native W4A8 apply uses these packed parameter names.
        w1.data, w2.data = p1, p2
        self._install(layer, ((p1, s1), (p2, s2)), buffer)
        self._packed.state = 'ready'


def install_fused_routing(model):
    if os.getenv('HY4_MEGA_FUSE_EPLB') != '1':
        return
    for runner in model.moe_layers:
        method = runner.routed_experts.quant_method
        if not isinstance(method, HcuHY4W4A8MegaMoEMethod):
            continue
        router = runner.router
        router._validate_eplb_state()
        if os.getenv('HCU_VLLM_HY4_PCP_ROUTING') == '1':
            from ..hy4_fused_routing import attach_pcp_r16
            attach_pcp_r16(router)
        method.moe_kernel.eplb = router.eplb_state
        router._hy4_mega_kernel = method.moe_kernel
        if not hasattr(router, '_hy4_mega_native_select'):
            router._hy4_mega_native_select = router._select_experts

        def select(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
            # Replay capture consumes physical IDs. Keep Core's mapping for
            # those calls and tell staging that the IDs are already physical.
            if self._routing_replay_out is not None:
                self._hy4_mega_kernel.eplb = None
                return self._hy4_mega_native_select(
                    hidden_states, router_logits, topk_indices_dtype, input_ids=input_ids)
            self._hy4_mega_kernel.eplb = self.eplb_state
            self._validate_eplb_state()
            weights, logical = self._compute_routing(
                hidden_states, router_logits, torch.int64, input_ids=input_ids)
            if self.capture_fn is not None:
                self.capture_fn(logical)
            return weights, logical

        router._select_experts = MethodType(select, router)
