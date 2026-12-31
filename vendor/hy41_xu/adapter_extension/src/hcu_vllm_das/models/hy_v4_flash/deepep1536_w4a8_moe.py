# SPDX-License-Identifier: Apache-2.0
"""Explicit native1536 DeepEP LL composition; whole-model admission is separate."""

from functools import wraps
import os
import sys

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, RoutedExperts
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ll import DeepEPLLPrepareAndFinalize
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceDelegate
from vllm.model_executor.layers.fused_moe.utils import _resize_cache

from ...moe.ct_w4a8_runtime import HcuCTMaskedExperts
from ...quantization.ct_w4a8_weights import PackedCTWeights
from .w4a8 import HYV4FlashW4A8Config


def _fused_dispatch_enabled(config):
    extra = getattr(config, 'additional_config', None) or {}
    requested = extra.get('hyv4_flash_fused_dispatch', False)
    if type(requested) is not bool:
        raise ValueError('hyv4_flash_fused_dispatch must be boolean')
    if not requested or extra.get('hy4_flash_supernode16') is not True:
        return False
    p = config.parallel_config
    return (
        getattr(config.kv_transfer_config, 'kv_role', None) == 'kv_consumer'
        and p.enable_expert_parallel and p.data_parallel_size == 16
        and p.tensor_parallel_size == p.pipeline_parallel_size == 1
        and p.prefill_context_parallel_size == p.decode_context_parallel_size == 1
    )


def _skip_ll_output_zero(fused_dispatch, capacity, ranks):
    value = os.environ.get('HCU_HY4_FLASH_LL_SKIP_OUTPUT_ZERO', '0')
    if value not in ('0', '1'):
        raise ValueError('HCU_HY4_FLASH_LL_SKIP_OUTPUT_ZERO must be 0 or 1')
    if value == '0':
        return False
    if not (fused_dispatch and ranks == 16 and capacity == 128):
        raise ValueError('Skipping LL output init requires D16 fused dispatch and capacity 128')
    return True


class FlashDeepEP1536Config(HYV4FlashW4A8Config):
    @classmethod
    def with_transport(cls, source, buffer, *, capacity=64):
        result = cls.for_moe(source)
        result._transport, result._capacity = buffer, capacity
        return result

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        self._validate_expert_scheme(layer, prefix)
        if not hasattr(self, '_transport'):
            raise RuntimeError('Flash native1536 LL requires an explicitly owned transport')
        method = FlashDeepEP1536Method(layer.moe_config, self._transport, self._capacity)
        method._runner_owned = getattr(self, '_runner_owned', False)
        return method


class Native1536LLPrepare(DeepEPLLPrepareAndFinalize):
    def __init__(self, buffer, capacity, ranks, *, fused_dispatch=False):
        super().__init__(buffer, capacity, ranks)
        self._handle = None
        self._fused_inputs = None
        if fused_dispatch:
            from vllm.logger import init_logger

            from .fused_dispatch import prepare_dispatch_inputs

            self._fused_inputs = prepare_dispatch_inputs
            init_logger(__name__).info_once(
                'Flash native1536 LL: fused dispatch preparation enabled for native LL')

    def supports_async(self):
        return False

    def prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                apply_router_weight_on_input, quant_config, defer_input_quant=False):
        if self._handle is not None:
            raise RuntimeError('Flash LL dispatch overlaps an unfinished combine')
        if (apply_router_weight_on_input or defer_input_quant or num_experts != 512
                or a1.ndim != 2 or topk_ids.ndim != 2 or topk_weights.ndim != 2
                or a1.shape != (topk_ids.shape[0], 1536)
                or topk_ids.shape != topk_weights.shape or topk_ids.shape[1] != 16
                or a1.shape[0] > self.max_tokens_per_rank or a1.dtype != torch.bfloat16
                or topk_ids.dtype != torch.int64 or topk_weights.dtype != torch.float32
                or quant_config.quant_dtype != torch.int8 or not quant_config.per_act_token_quant
                or quant_config.block_shape is not None):
            raise ValueError('Flash LL requires bounded BF161536, INT64 top16 and token INT8')
        if (self._fused_inputs is not None and a1.shape[0] > 0
                and a1.device == topk_ids.device == topk_weights.device
                and a1.is_contiguous() and topk_ids.is_contiguous() and topk_weights.is_contiguous()):
            values, weights = self._fused_inputs(a1, topk_weights, topk_ids)
        else:
            valid = topk_ids >= 0
            torch._assert_async(torch.all((topk_ids >= -1) & (topk_ids < 512)), 'Flash expert ID out of range')
            values = torch.where(valid.any(-1, keepdim=True), a1, 0)
            weights = torch.where(valid, topk_weights, 0).contiguous()
            torch._assert_async(torch.isfinite(values).all() & torch.isfinite(weights).all(),
                                'Flash LL input or router weights are nonfinite')
        received, counts, handle, event, _ = self.buffer.low_latency_dispatch(
            values, topk_ids, weights, self.max_tokens_per_rank, 512,
            quant_type=1, quant_group_size=0, fp8_round_scale=False,
            async_finish=False, return_recv_hook=False)
        if event.event is not None:
            event.current_stream_wait()
        if handle is None or not isinstance(received, tuple) or not received[0].is_contiguous():
            raise RuntimeError('Flash LL received an incompatible native1536 INT8 contract')
        self._handle = handle
        return received[0], received[1], mk.ExpertTokensMetadata(counts, None), topk_ids, weights

    def finalize(self, output, fused_expert_output, topk_weights, topk_ids,
                 apply_router_weight_on_input, weight_and_reduce_impl):
        if (self._handle is None or apply_router_weight_on_input
                or not isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate)):
            raise RuntimeError('Flash LL expects one transport-side router reduction')
        combined, event, _ = self.buffer.low_latency_combine(
            fused_expert_output, topk_ids, topk_weights, self._handle, out=output,
            use_logfmt=False, async_finish=False, return_recv_hook=False)
        if event.event is not None:
            event.current_stream_wait()
        if combined.data_ptr() != output.data_ptr():
            raise RuntimeError('Flash LL combine must write its caller-owned output')
        self._handle = None


class Native1536LLExperts(HcuCTMaskedExperts):
    def __init__(self, moe, quant, weights, capacity, ranks, *, skip_output_zero=False):
        mk.FusedMoEExpertsModular.__init__(self, moe, quant,
                                          max_num_tokens=capacity, num_dispatchers=ranks)
        self.weights = weights
        self._skip_output_zero = skip_output_zero
        self.expected_m = (int(os.environ.get('HCU_HY4_FLASH_LL_GEMM_HINT', '64'))
                           if os.environ.get('HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS') == '1' else 16)
        if self.expected_m not in (16, 32, 64, 128):
            raise ValueError('Flash LL GEMM hint must be 16, 32, 64 or 128')
        from vllm.logger import init_logger

        init_logger(__name__).info_once(
            'Flash native1536 LL experts: capacity=%d ranks=%d expected_m=%d fused_native_activation=%s workers=%s',
            capacity, ranks, self.expected_m,
            os.environ.get('HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS') == '1',
            os.environ.get('HCU_HY4_FLASH_LL_ACTIVATION_WORKERS', '128'))

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        import deepgemm
        from .deepep1536_ll_rows import activate_quantize

        self._check(hidden_states, a1q_scale, activation)
        experts, total = self.w1_scale.shape[0], self.max_num_tokens * self.num_dispatchers
        if (hidden_states.shape != (experts, total, 1536)
                or a1q_scale.shape != (experts, total, 1)
                or expert_tokens_meta is None or apply_router_weight_on_input):
            raise ValueError('Flash LL expert extent differs from its transport capacity')
        counts = expert_tokens_meta.expert_num_tokens
        gateup = _resize_cache(workspace13, (experts, total, 3072))
        activated = _resize_cache(workspace2, (experts, total, 1536))
        deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
            (hidden_states, a1q_scale), (self.weights[0], self.w1_scale), gateup, counts, self.expected_m)
        # The next GEMM only consumes the quantized result and scales.
        quantized, scales = activate_quantize(gateup, activated, counts, scratch_only=True)
        # For qualified D16 only, masked GEMM overwrites every live row and
        # DeepEP uses the dispatch handle to combine just those rows.
        if not self._skip_output_zero:
            output.zero_()
        deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
            (quantized, scales), (self.weights[1], self.w2_scale), output, counts, self.expected_m)


class FlashDeepEP1536Method(FusedMoEMethodBase):
    @property
    def mk_can_overlap_shared_experts(self):
        # Use the Core auxiliary stream, never a second in-kernel shared path.
        return False

    def __init__(self, moe, buffer, capacity):
        super().__init__(moe)
        parallel = moe.moe_parallel_config
        ranks = parallel.ep_size
        supernode = os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16') == '1'
        admitted_ranks = (16,) if supernode else (4, 8)
        admitted_dp = ((16, 16),) if supernode else ((4, 4), (8, 8), (4, 2), (8, 4), (8, 2))
        local = 512 // ranks if ranks in admitted_ranks else 0
        if (sys.byteorder != 'little' or ranks not in admitted_ranks
                or parallel.tp_size != 1 or parallel.pcp_size != 1
                or (ranks, parallel.dp_size) not in admitted_dp
                or not parallel.use_ep or parallel.enable_eplb or parallel.is_sequence_parallel
                or parallel.all2all_backend != 'deepep_low_latency' or moe.moe_backend != 'deep_gemm'
                or (moe.num_experts, moe.num_logical_experts, moe.num_local_experts,
                    moe.hidden_dim, moe.intermediate_size, moe.experts_per_token) != (512, 512, local, 1536, 1536, 16)
                or moe.in_dtype != torch.bfloat16 or moe.activation.value != 'silu'
                or moe.has_bias or moe.is_lora_enabled or moe.swiglu_limit != 10
                or moe.swiglu_alpha not in (None, 1.) or moe.swiglu_beta not in (None, 0.)
                or moe.apply_router_weight_on_input or type(moe.max_num_tokens) is not int
                or type(capacity) is not int or capacity not in (64, 128, 384)
                or (capacity == 128 and ranks != (16 if supernode else 8))
                or not 0 < moe.max_num_tokens <= capacity):
            raise ValueError('Flash native1536 LL requires EP4/8 with unsharded latent W4A8 experts and matching DP')
        if (buffer.group.size() != ranks or buffer.group.rank() != parallel.ep_rank
                or buffer.runtime.get_num_rdma_ranks() not in ((1, 2) if supernode else (1,))
                or not buffer.low_latency_mode or buffer.num_rdma_bytes <= 0):
            raise ValueError('Flash LL transport must match the intranode expert partition')
        self._buffer, self._capacity, self._ranks, self._local = buffer, capacity, ranks, local
        self._fused_dispatch = (ranks == 16 and _fused_dispatch_enabled(get_current_vllm_config_or_none()))
        if ranks == 8 and parallel.dp_size == 8 and os.environ.get('HY41_FAST_D8') == '1':
            self._fused_dispatch = True
        self._skip_output_zero = _skip_ll_output_zero(self._fused_dispatch, capacity, ranks)
        if (self._fused_dispatch and ranks == 8 and capacity in (64, 128)
                and os.environ.get('HY41_LIVE_COMBINE') == '1'):
            # The dispatch handle and counts select only rows produced by the masked GEMM.
            self._skip_output_zero = True
        if self._skip_output_zero:
            from vllm.logger import init_logger
            init_logger(__name__).info_once('Flash native1536 LL skipping expert output zero on native LL')
        self._packed, self._loaded, self._failed = None, set(), False

    @property
    def skip_forward_padding(self):
        return True

    def maybe_roundup_sizes(self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config):
        if (hidden_size, intermediate_size_per_partition, act_dtype) != (1536, 1536, torch.bfloat16):
            raise ValueError('Flash native1536 LL preserves logical expert dimensions')
        return hidden_size, intermediate_size_per_partition

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **attrs):
        if self._packed is not None:
            raise RuntimeError('Flash LL parameters already exist')
        if (num_experts, hidden_size, intermediate_size_per_partition, params_dtype) != (
                self._local, 1536, 1536, torch.bfloat16):
            raise ValueError('Flash LL local CT parameters differ from the expert partition')
        loader = attrs.get('weight_loader')
        if not callable(loader):
            raise TypeError('Flash LL requires the framework expert loader')

        @wraps(loader)
        def tracked(param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
            local = layer.expert_map_manager.map_global_to_local(expert_id)
            suffix = weight_name.rsplit('.', 1)[-1].removeprefix('w13_').removeprefix('w2_')
            if local >= 0:
                if shard_id not in ('w1', 'w2', 'w3') or suffix not in ('weight_packed', 'weight_scale', 'weight_shape'):
                    raise ValueError('Flash LL received an unknown checkpoint expert tensor')
                shape, dtype = {'weight_packed': ((1536, 192), torch.int32),
                    'weight_scale': ((1536, 1), None), 'weight_shape': ((2,), torch.int64)}[suffix]
                if tuple(loaded_weight.shape) != shape or (dtype is not None and loaded_weight.dtype != dtype):
                    raise ValueError('Flash LL checkpoint tensor has an invalid shape or dtype')
                stem = 'w2' if shard_id == 'w2' else 'w13'
                if param is not getattr(layer, f'{stem}_{suffix}'):
                    raise ValueError('Flash LL checkpoint tensor targets another parameter')
                if suffix == 'weight_scale' and loaded_weight.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError('Flash LL checkpoint scales must be BF16 or FP32')
                if suffix == 'weight_shape' and loaded_weight.tolist() != [1536, 1536]:
                    raise ValueError('Flash LL checkpoint logical dimensions are invalid')
            result = loader(param, loaded_weight, weight_name, shard_id, expert_id, return_success=True)
            if result:
                self._loaded.add((local, shard_id, suffix))
            return result if return_success else None

        self._packed = PackedCTWeights(layer, self._local, 1536, 1536, tracked)

    def get_fused_moe_quant_config(self, layer):
        if self._packed is None or self._packed.scales is None:
            return None
        if self.moe_quant_config is None:
            self.moe_quant_config = FusedMoEQuantConfig.make(torch.int8, per_act_token_quant=True,
                weight_dtype='int4', w1_scale=self._packed.scales[0], w2_scale=self._packed.scales[1],
                gemm1_clamp_limit=10)
        return self.moe_quant_config

    def process_weights_after_loading(self, layer):
        if self._packed is None or self._failed:
            raise RuntimeError('Flash LL is uninitialized or failed; restart worker')
        expected = {(expert, shard, suffix) for expert in range(self._local)
                    for shard in ('w1', 'w2', 'w3') for suffix in ('weight_packed', 'weight_scale', 'weight_shape')}
        if self._loaded != expected:
            raise RuntimeError(f'Flash LL checkpoint is incomplete: {len(self._loaded)}/{len(expected)} tensors')
        for scale in (layer.w13_weight_scale, layer.w2_weight_scale):
            if not bool(torch.all(torch.isfinite(scale) & (scale >= 0))):
                raise ValueError('Flash LL channel scales must be finite and nonnegative')
        if layer.w13_weight_packed.device.type != 'cuda':
            raise ValueError('Flash LL expert parameters must reside on the device')
        props = torch.cuda.get_device_properties(layer.w13_weight_packed.device)
        if (props.gcnArchName.split(':')[0], props.multi_processor_count) not in (
                ('gfx936', 80), ('gfx938', 64)):
            raise ValueError('Flash native1536 LL requires gfx936/80CU or gfx938/64CU')
        import deepgemm
        try:
            if os.getenv("DG_HY41_EP8") == "1" and not hasattr(self,"_d8mega"):
                from .d8mega import D8Mega
                self._d8mega=D8Mega(self,layer)
            self._packed.pack(deepgemm.pack_w4a8_moe_hipc_weight)
            if self.moe_kernel is None:
                prepare = Native1536LLPrepare(self._buffer, self._capacity, self._ranks,
                                              fused_dispatch=self._fused_dispatch)
                experts = Native1536LLExperts(self.moe, self.get_fused_moe_quant_config(layer),
                                              self._packed.weights, self._capacity, self._ranks,
                                              skip_output_zero=self._skip_output_zero)
                self.moe_kernel = mk.FusedMoEKernel(prepare, experts)
        except BaseException:
            self._failed = True
            raise

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if self._failed or self.moe_kernel is None or self._packed.state != 'ready':
            raise RuntimeError('Flash LL weights and kernel are not ready')
        if shared_experts is not None or shared_experts_input is not None:
            # The runner has already issued the shared branch. Do not forward
            # that branch into the lower-level kernel a second time.
            if not (os.getenv('HY41_OVERLAP') == '1' and self._ranks == 8
                    and shared_experts is not None and shared_experts_input is not None
                    and shared_experts_input.shape == (x.shape[0],3072)
                    and x.shape[1] == 1536 and self._runner_owned):
                raise ValueError('Unexpected latent/shared D8 layout')
        wire=None
        if getattr(self, '_runner_owned', False):
            from .deepep1536_phase import is_active, mask_graph_inputs

            active = getattr(self, '_active_mask', None)
            if hasattr(self,"_lb_map"):
                if not hasattr(self,"_d8mega") or active is None:
                    raise RuntimeError("physical map requires D8 MLS with live row mask")
                if hasattr(self,"_ep8_counter"):
                    # Preserve the original calibration side effects.
                    from .dispatch_lb import remap
                    x,topk_ids,topk_weights=remap(x,topk_ids,topk_weights,active,self._lb_map)
                else:
                    wire=(active,self._lb_map)
            elif active is not None:
                x, topk_weights, topk_ids = mask_graph_inputs(active, x, topk_weights, topk_ids)
            elif not is_active():
                # An idle DP rank participates with Core's physical dummy row.
                x = torch.zeros_like(x)
                topk_weights = torch.zeros_like(topk_weights)
                topk_ids = torch.full_like(topk_ids, -1)
        if hasattr(self, "_ep8_counter"):
            from .flash_static import record_counts
            record_counts(self._ep8_counter,topk_ids)
        if hasattr(self,"_d8mega"):
            if not self._d8mega.logged:
                self._d8mega.verify(lambda z,i,w:self._reference(layer,z,w,i),plan=wire[1] if wire is not None else None)
                print("D8_MLS_ACTIVE rank",self.moe.moe_parallel_config.ep_rank,flush=True)
            return self._d8mega.run(x,topk_ids,topk_weights,prepared=hasattr(self,"_lb_map"),wire=wire)
        return self._reference(layer,x,topk_weights,topk_ids)

    def _reference(self,layer,x,topk_weights,topk_ids):
        return self.moe_kernel.apply(hidden_states=x, w1=layer.w13_weight_packed, w2=layer.w2_weight_packed,
            topk_weights=topk_weights, topk_ids=topk_ids, activation=layer.activation,
            global_num_experts=layer.global_num_experts, expert_map=layer.expert_map,
            apply_router_weight_on_input=False, shared_experts=None, shared_experts_input=None)
