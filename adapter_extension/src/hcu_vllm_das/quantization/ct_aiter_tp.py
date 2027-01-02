# SPDX-License-Identifier: Apache-2.0
"""Keep TP and TP+EP channel INT4 experts packed for the local AITER backend."""

from collections.abc import Mapping

import torch
from hcu_adapter.bridges.vllm_capabilities import AITER_MOE_ARCHES, use_local_aiter_moe
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.logger import init_logger

from ..models.hy_v4_flash.aiter_w4a8_moe import HYV4FlashAiterW4A8Method
from ..moe.aiter_plans import packed_activation
from ..moe.aiter_w4a8 import MissingShape as _MissingShape
from ..moe.int8_experts import _device_architecture
from .ct_expert_inputs import CheckpointInputs
from .ct_w4a8_schema import packed_channel

logger = init_logger(f"vllm.{__name__}")


def _activation_supported(moe):
    try:
        packed_activation(moe)
    except ValueError:
        return False
    return True


def maybe_packed_tp(scheme, moe):
    """Share the same TP and TP+EP contract across CT configuration classes."""
    if supports_packed_tp(scheme, moe):
        return CTTPAiterW4A8Method(moe)
    return None


def supports_packed_tp(scheme, moe):
    """Leave auto, DP transports, other input types and offload to their owners."""
    p = getattr(moe, "moe_parallel_config", None)
    if (moe.moe_backend != "aiter" or p is None
            or getattr(moe, "in_dtype", None) != torch.bfloat16
            or not packed_channel(scheme, None)):
        return False
    if p.use_ep:
        # With TP+EP Core reassigns the TP group to EP. One full-width
        # local expert per owner, no extra all-to-all or output reduction.
        if (p.ep_size <= 1 or p.tp_size != 1 or not 0 <= p.ep_rank < p.ep_size
                or moe.num_local_experts < moe.experts_per_token):
            return False
    elif p.ep_size != 1:
        return False
    if (p.dp_size != 1 or p.pcp_size != 1 or p.enable_eplb
            or moe.is_sequence_parallel or not 0 <= p.tp_rank < p.tp_size
            or moe.num_logical_experts != moe.num_local_experts * p.ep_size
            or moe.num_experts != moe.num_logical_experts
            # The MOE_C shuffle operates on tiles of 32 packed bytes.
            # Let the installed provider decide which aligned shapes it tunes.
            or moe.hidden_dim <= 0 or moe.intermediate_size_per_partition <= 0
            or moe.hidden_dim % 64 or moe.intermediate_size_per_partition % 64
            or moe.hidden_dim_unpadded != moe.hidden_dim
            or moe.intermediate_size_per_partition_unpadded != moe.intermediate_size_per_partition
            or not _activation_supported(moe) or not moe.is_act_and_mul
            or moe.has_bias or moe.is_lora_enabled):
        return False
    if not use_local_aiter_moe(_device_architecture(), moe.moe_backend):
        return False
    config = get_current_vllm_config()
    offload = config.offload_config
    return (config.load_config.load_format in ("auto", "safetensors")
            and (offload is None or (not offload.uva.cpu_offload_gb
                                     and not offload.prefetch.offload_group_size)))


class CTTPAiterW4A8Method(CheckpointInputs, HYV4FlashAiterW4A8Method):
    """Reuse the resident CT shuffle and public AITER plan cache, not model policy."""

    _shape_dtypes = (torch.int32, torch.int64)
    _scale_dtypes = (torch.bfloat16, torch.float32)
    _allow_raw_triton = True
    _tiled_ep = False

    def _validate_ep(self, layer, num_experts, hidden_size, intermediate):
        if (layer.expert_placement_strategy != "linear" or self.moe.tp_size != 1
                or num_experts * self.moe.ep_size != self.moe.num_logical_experts):
            raise ValueError("AITER TP+EP requires uniform linear expert placement")

    def _supports_activation(self):
        return _activation_supported(self.moe)

    @staticmethod
    def _supports_device(value):
        return value.device.type == "cuda" and _device_architecture(value.device) in AITER_MOE_ARCHES

    def _admit_graph(self, config):
        compilation = config.compilation_config
        self._capture_sizes = tuple(compilation.cudagraph_capture_sizes or ())
        return compilation.cudagraph_mode != CUDAGraphMode.NONE

    def _check_graph_worker(self, device):
        if device.index != torch.cuda.current_device():
            raise RuntimeError("AITER TP capture must use the local worker's weights")

    def create_weights(self, layer, *args, **kwargs):
        if hasattr(layer, "activation") and packed_activation(layer) != packed_activation(self.moe):
            raise ValueError("AITER W4A8 activation differs between layer and MoE")
        if layer.apply_router_weight_on_input:
            raise ValueError("AITER TP W4A8 cannot apply router weights on the input")
        super().create_weights(layer, *args, **kwargs)
        # The CT checkpoint may carry full FP32 scales. Preserve that precision
        # until the common postload step applies the nibble factor exactly once.
        for param in (layer.w13_weight_scale, layer.w2_weight_scale):
            param.data = param.data.float()
        layer.w13_input_scale = layer.w2_input_scale = None

    def _config_for_tokens(self, tokens):
        try:
            plan = super()._config_for_tokens(tokens)
        except _MissingShape as exc:
            # Never hand a shuffled checkpoint to another backend.
            raise RuntimeError(f"Explicit AITER TP W4A8 has no plan for M={tokens}") from exc
        # One persistent representation for every captured and eager size.
        # A different tile mode is fine, a different weight layout is not.
        if getattr(self, "_solution", plan.solution_type) != plan.solution_type:
            raise RuntimeError(f"Incompatible AITER TP W4A8 layout change for M={tokens}")
        if not hasattr(self, "_solution"):
            self._solution = plan.solution_type
        if plan.solution_type == "triton":
            return plan
        values = plan.config
        if (not isinstance(values, Mapping) or values.keys() - {"MODE", "BLOCK_SIZE_M", "PADDED_K"}
                or values.get("PADDED_K") is not None
                or type(values.get("MODE")) is not int or values["MODE"] <= 0
                or type(values.get("BLOCK_SIZE_M")) is not int or values["BLOCK_SIZE_M"] <= 0):
            raise RuntimeError(f"Incompatible AITER TP W4A8 layout for M={tokens}")
        return plan

    def _validate_capture_plans(self):
        for size in self._capture_sizes:
            if 0 < size <= self.moe.max_num_tokens:
                self._config_for_tokens(size)
        if hasattr(self, "_solution"):
            logger.info_once("HCU AITER TP W4A8 selected %s E=%d I=%d H=%d topk=%d TP=%d EP=%d",
                             self._solution, self._experts, self.intermediate, self.hidden,
                             self.moe.experts_per_token, self.moe.tp_size, self.moe.ep_size)
