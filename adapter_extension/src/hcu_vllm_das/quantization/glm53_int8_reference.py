# SPDX-License-Identifier: Apache-2.0
"""Reference GLM-5.3 forward provider consuming the raw native weight cache."""

import torch
from compressed_tensors.quantization import QuantizationArgs
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_int8 import (
    CompressedTensorsW8A8Int8MoEMethod,
)
from vllm.model_executor.utils import is_weights_pre_processed

from .glm53_preload import METHOD, NUM_EXPERTS, Glm53PreloadConfig, Glm53RawExperts

logger = init_logger(__name__)


def _restore_router_bias(model, moe_type):
    count = 0
    for module in model.modules():
        if not isinstance(module, moe_type):
            continue
        bias = module.gate.e_score_correction_bias
        if (bias is None or bias.is_meta or bias.dtype != torch.float32
                or bias.shape != (NUM_EXPERTS,)):
            raise RuntimeError("GLM-5.3 router requires the restored full FP32 expert bias")
        runner = module.experts
        # IPC replaces the gate's Parameter; construction captured its old
        # object in the router and in the routed experts.
        runner.router.e_score_correction_bias = bias
        runner.routed_experts.e_score_correction_bias = bias
        count += 1
    return count


def restore_ipc_router_biases(context):
    cfg = context.vllm_config
    if cfg.load_config.load_format != "ipc_cache" or cfg.model_config.quantization != METHOD:
        return

    from vllm.models.glm5next.common.model import Glm5NextMoE

    runner = context.worker.model_runner
    target_count = _restore_router_bias(runner.model, Glm5NextMoE)
    draft_count = 0
    if cfg.speculative_config is not None:
        draft_count = _restore_router_bias(runner.speculator.model, Glm5NextMoE)
        if draft_count == 0:
            raise RuntimeError("GLM-5.3 IPC MTP router bindings were not found")
    if target_count == 0:
        raise RuntimeError("GLM-5.3 IPC target router bindings were not found")
    logger.info("Restored GLM-5.3 IPC router biases for %d target and %d MTP layers",
                target_count, draft_count)


def unpack_low_nibble_first(packed: torch.Tensor) -> torch.Tensor:
    if packed.dtype != torch.uint8 or packed.ndim != 3:
        raise ValueError("GLM-5.3 expects rank-3 uint8 packed experts")
    lo = packed & 15
    hi = packed >> 4
    signed = torch.stack((lo, hi), dim=-1).flatten(-2).to(torch.int8)
    return (signed ^ 8) - 8


class Glm53PCPMtpTritonExperts(TritonExperts):
    # The native clamped SwiGLU launches over rows times channels. Bound each
    # call to the extent already validated on gfx938 at an 8192-token PCP batch.
    max_clamp_rows = 8192 * 8

    def activation(self, activation, output, input, **kwargs):
        apply_activation = super().activation
        if activation != MoEActivation.SILU or input.shape[0] <= self.max_clamp_rows:
            return apply_activation(activation, output, input, **kwargs)
        for start in range(0, input.shape[0], self.max_clamp_rows):
            stop = start + self.max_clamp_rows
            apply_activation(activation, output[start:stop], input[start:stop], **kwargs)


class Glm53Int8ReferenceExperts(CompressedTensorsW8A8Int8MoEMethod):
    """Prepare private INT8 tensors from the producer's unmodified IPC storage."""

    supports_pre_processed_weights = True

    def __init__(self, raw: Glm53RawExperts, prefix: str):
        super().__init__(
            QuantizationArgs(num_bits=8, type="int", strategy="channel", symmetric=True, dynamic=False),
            QuantizationArgs(num_bits=8, type="int", strategy="token", symmetric=True, dynamic=True),
            raw.moe,
            layer_name=prefix,
        )
        self.raw = raw
        if (raw.mtp and self.moe.moe_parallel_config.pcp_size == 8
                and self.experts_cls is TritonExperts):
            self.experts_cls = Glm53PCPMtpTritonExperts

    def create_weights(self, layer, *args, **kwargs):
        self.raw.create_weights(layer, *args, **kwargs)

    @torch.no_grad()
    def process_weights_after_loading(self, layer):
        if not is_weights_pre_processed():
            raise RuntimeError("GLM-5.3 INT8 reference provider requires a raw IPC producer")
        entries = [
            (getattr(layer, f"{prefix}_weight"), getattr(layer, f"{prefix}_weight_scale"))
            for prefix in ("w13", "w2")
        ]
        weight_dtype, scale_dtype = ((torch.int8, torch.float32) if self.raw.mtp
                                     else (torch.uint8, torch.float16))
        if any(weight.dtype != weight_dtype or weight.ndim != 3
               or scale.dtype != scale_dtype or scale.shape != (*weight.shape[:2], 1)
               or scale.device != weight.device for weight, scale in entries):
            raise ValueError("Unexpected GLM-5.3 raw expert weight or scale")
        for weight, scale in entries:
            if self.raw.mtp:
                private_weight = weight.detach().clone()
                private_scale = scale.detach().clone()
            else:
                private_weight = unpack_low_nibble_first(weight.detach())
                private_scale = scale.detach().float()
            # Native expert preparation may transform parameters in place.
            # Rebind to private storage before calling the stock CT method.
            weight.data = private_weight
            scale.data = private_scale
        super().process_weights_after_loading(layer)
        if self.raw.mtp and self.moe.moe_parallel_config.all2all_backend == "deepep_high_throughput":
            self._use_dynamic_ht_prepare()

    def _use_dynamic_ht_prepare(self):
        from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
        from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ht import (
            DeepEPHTPrepareAndFinalize,
        )

        from ..moe.ct_w4a8_prepare import HcuCTHTPrepareAndFinalize

        kernel = self.moe_kernel
        native = kernel.prepare_finalize
        if not isinstance(native, DeepEPHTPrepareAndFinalize):
            raise RuntimeError("GLM-5.3 MTP requires the native DeepEP HT transport")
        # Native HT requests static INT8 quantization after dispatch. MTP uses
        # dynamic per-token quantization, just like the HCU W4A8 HT receiver.
        prepare = HcuCTHTPrepareAndFinalize(
            native.buffer, native.num_dispatchers(), native.dp_size, native.rank_expert_offset,
        )
        self.moe_kernel = FusedMoEKernel(prepare, kernel.fused_experts)
        logger.info_once("GLM-5.3 MTP uses HCU per-token INT8 DeepEP HT preparation")


class Glm53Int8ReferenceConfig(Glm53PreloadConfig):
    target_experts = Glm53Int8ReferenceExperts

    def get_quant_method(self, layer, prefix):
        raw = super().get_quant_method(layer, prefix)
        if not isinstance(raw, Glm53RawExperts):
            return raw
        from hcu_adapter.bridges.vllm_model_load import require_post_model_load

        cfg = get_current_vllm_config()
        if cfg.load_config.load_format != "ipc_cache":
            raise ValueError("GLM-5.3 INT8 reference requires the native IPC loader")
        require_post_model_load(cfg)
        method = Glm53Int8ReferenceExperts if raw.mtp else self.target_experts
        return method(raw, prefix)
