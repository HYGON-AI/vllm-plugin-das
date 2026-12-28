# SPDX-License-Identifier: Apache-2.0
"""Flash geometry with the existing CT loader and fused W4A8 IPC executor.

The provider owns dispatch, expert arithmetic and combine. Shared experts and
the latent projections remain in Core; no DeepEP prepare/finalize is inserted.
"""

from contextlib import contextmanager
import os

import torch
from vllm.distributed import get_ep_group
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, RoutedExperts

from ...moe.dsv41_w4a8_megamoe import (
    HcuDSV41W4A8MegaMoEMethod, W4A8MegaExperts, _W4A8MegaTile, stage_ct_w4a8,
)
from . import mls_specialization
from .deepep_ht_runtime import validate_moe
from .megamoe_runtime import BACKEND, selected_backend, validate_provider
from .w4a8 import HYV4FlashW4A8Config


@contextmanager
def _retirement_scope(buffer, *tensors):
    if getattr(buffer, '_w4a8_hang_fix', None) is None:
        yield
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Flash MegaMoE retirement must remain outside captured graphs')
    caller = torch.cuda.current_stream(buffer.x.device)
    stream = getattr(buffer, '_hcu_flash_retirement_stream', None)
    if stream is None:
        # Buffers are shared between layers, so their execution stream is too.
        stream = torch.cuda.Stream(device=buffer.x.device)
        buffer._hcu_flash_retirement_stream = stream
    for tensor in tensors:
        if tensor.is_cuda:
            tensor.record_stream(stream)
    if caller == stream:
        yield
        return
    stream.wait_stream(caller)
    try:
        with torch.cuda.stream(stream):
            yield
    finally:
        caller.wait_stream(stream)


class _FlashW4A8Staging:
    def __init__(self, *args, hang_fix):
        super().__init__(*args, hang_fix=hang_fix)
        # Flash launch() acquires the retirement slot on empty ranks itself.
        # Keep that acquisition paired with exactly one native launch.
        self.mls = getattr(self.buffer, '_w4a8_mls', None) is not None
        if os.environ.get('DG_W4A8_MLS') == '1' and not self.mls:
            raise RuntimeError('Flash requested MLS but got a legacy workspace')
        self._mls_spec = None
        # MLS requires a paired prepare even when a rank has no tokens.
        self.stage_empty = self.mls
        if self.mls:
            # Persist the 5D weights once per layer. The provider fallback caches
            # only four entries, so 41 routed layers would repack on every step.
            a, sa, b, sb = self.mega._C.w4a8_mls_repack_weights(
                self.l1[0], self.l1[1], self.l2[0], self.l2[1])
            if a.ndim != 5 or b.ndim != 5:
                raise RuntimeError('Unexpected MLS weights')
            self.l1, self.l2 = (a, sa), (b, sb)
            spec, reason = mls_specialization.bind(self)
            if spec is not None:
                self._mls_spec = spec
            elif reason is not None:
                mls_specialization.warn_once(reason)

    def run(self, output, x, ids, weights):
        with _retirement_scope(self.buffer, output, x, ids, weights):
            return super().run(output, x, ids, weights)

    def stage(self, x, ids, weights):
        if self.mls:
            self.mega.mega_moe_preprocess(
                x.contiguous(), ids.long().contiguous(), weights.float().contiguous(),
                self.buffer, x.shape[0], mode="w4a8")
            return
        with _retirement_scope(self.buffer, x, ids, weights):
            retirement = getattr(self.buffer, '_w4a8_hang_fix', None)
            # begin() waits for peer readers and chooses the workspace to overwrite.
            target = self.buffer if retirement is None else retirement.begin()
            stage_ct_w4a8(target, x, ids, weights)

    def launch(self, output):
        with _retirement_scope(self.buffer, output):
            retirement = getattr(self.buffer, '_w4a8_hang_fix', None)
            if retirement is not None and output.shape[0] == 0:
                # Empty ranks and the short-buffer warmup still join the collective.
                retirement.begin()
            if self._mls_spec is not None:
                if mls_specialization.launch(
                        self._mls_spec, output, self.buffer._w4a8_mls,
                        self.quant_config.gemm1_clamp_limit):
                    return
            return super().launch(output)


class _FlashW4A8Tile(_FlashW4A8Staging, _W4A8MegaTile):
    pass


class FlashW4A8MegaExperts(_FlashW4A8Staging, W4A8MegaExperts):
    short_tile_cls = _FlashW4A8Tile
    # This replay map belongs to DSV4.1's LayerSplit, not Flash PCP rows.
    trim_v41_replay_padding = False


class FlashMegaMoEConfig(HYV4FlashW4A8Config):
    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        self._validate_expert_scheme(layer, prefix)
        scheme = self.get_scheme_dict(layer, f'{prefix}.0.{layer.ckpt_gate_proj_name}')
        return FlashMegaMoEMethod(scheme['weights'], scheme['input_activations'],
                                 layer.moe_config, prefix, self._runtime_config)


class FlashMegaMoEMethod(HcuDSV41W4A8MegaMoEMethod):
    supports_static_eplb = False
    supports_swa_bounded_replay = False
    supports_dspark = False

    def __init__(self, weight_quant, input_quant, moe, prefix, config):
        FusedMoEMethodBase.__init__(self, moe)
        if selected_backend(config) != BACKEND:
            raise ValueError('Flash MegaMoE requires its explicit backend opt-in')
        validate_moe(config, moe)
        placement = str(config.parallel_config.expert_placement_strategy).split('.')[-1].lower()
        if placement != 'linear' or moe.skip_final_all_reduce:
            raise ValueError('Flash MegaMoE requires linear expert placement and its native combine')
        if getattr(config.model_config, 'enable_sleep_mode', False):
            raise ValueError('Flash MegaMoE IPC buffers do not support sleep mode')
        offload = config.offload_config
        if offload is not None and (offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size):
            raise ValueError('Flash MegaMoE does not admit routed expert weight offloading')
        self._config = config
        from .mls_weight_storage import requested as weight_alias_requested
        self._mls_alias_requested = weight_alias_requested(config)
        self._mls_weight_guard = None
        self.hang_fix = os.environ.get('W4A8_HANG_FIX', '0') == '1'
        if os.environ.get('DG_W4A8_MLS') == '1':
            # A single workspace serves short and long tiles with the same 5D weights.
            self.short_capacity = 0
        self.buffer_capacity = self._buffer_capacity(config, moe)
        self.buffer_capacity = (self.buffer_capacity + 3) // 4 * 4
        self.weight_quant, self.input_quant = weight_quant, input_quant
        self._prefix = prefix
        self._processed = False
        self._failure = None
        self.mega = validate_provider(config, self.buffer_capacity)
        self.experts_cls = FlashW4A8MegaExperts
        self._graph_output = None
        sizes = config.compilation_config.cudagraph_capture_sizes
        eager_diagnostic = (
            os.environ.get("HCU_FLASH_PCP_EAGER_DIAGNOSTIC") == "1"
            and config.model_config.enforce_eager is True
            and config.compilation_config.mode.name == "NONE"
            and config.compilation_config.cudagraph_mode.name == "NONE"
        )
        if not sizes and eager_diagnostic:
            sizes = [0]
        if not sizes or any(type(size) is not int or size < (0 if eager_diagnostic else 1) for size in sizes):
            raise ValueError('Flash MegaMoE requires explicit positive capture sizes')
        self._graph_output_capacity = max(sizes)
        if self._graph_output_capacity > moe.max_num_tokens:
            raise ValueError('Flash MegaMoE graph size exceeds the admitted token capacity')

    def _process_weights(self, layer):
        validate_moe(self._config, self.moe)
        ep = get_ep_group()
        if not getattr(ep, '_hcu_flash_megamoe_weights_loaded', False):
            # Shared host registration can finish far apart across ranks.
            # Wait on Core's CPU group before the first native GPU collective.
            ep.barrier()
            ep._hcu_flash_megamoe_weights_loaded = True
        super()._process_weights(layer)
        if self._mls_alias_requested:
            from .mls_weight_storage import bind
            bind(self, layer)
        self._graph_output = torch.empty(
            (self._graph_output_capacity, self.moe.hidden_dim),
            dtype=self.moe.in_dtype, device=layer.w13_weight_packed.device,
        )

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if self._mls_weight_guard is not None:
            from .mls_weight_storage import verify
            verify(self, layer)
        if shared_experts is not None:
            raise ValueError('Flash MegaMoE shared experts must remain outside the routed executor')
        result = super().apply(layer, x, topk_weights, topk_ids,
                               shared_experts, shared_experts_input)
        if x.shape[0] <= self._graph_output_capacity:
            if self._graph_output is None:
                raise RuntimeError('Flash MegaMoE graph output storage is not ready')
            # The captured consumer must retain its input address across replay.
            output = self._graph_output[:x.shape[0]]
            output.copy_(result)
            return output
        return result
