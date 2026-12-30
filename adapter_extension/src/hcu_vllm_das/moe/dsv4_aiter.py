# SPDX-License-Identifier: Apache-2.0
"""Local V4 SlimQuant experts for replicated TP8 inputs and Core EP reduction."""

import torch
from vllm.logger import init_logger

from ..environment import optional_custom_ops_allowed
from ..models.hy_v4_flash.aiter_w4a8_moe import HYV4FlashAiterW4A8Method
from ..quantization.dsv4_slimquant_weights import WeightBundle
from .aiter_plans import shared_plan
from .aiter_w4a8 import resolve_w4a8 as _w4a8_config, vendor_api as _vendor_api
from .dsv4_slimquant import SlimQuantMethodBase
from .int8_experts import _device_architecture

logger = init_logger(f"vllm.{__name__}")
_MAX_TOKENS = 16384


def supported(moe, config, arch):
    p = moe.moe_parallel_config
    target = config.parallel_config
    # Core folds the target TP group into EP. Each routed expert is local
    # and unsharded. Sequence parallel inputs would require a different path.
    return (
        arch == "gfx936" and optional_custom_ops_allowed()
        and 0 < moe.max_num_tokens <= _MAX_TOKENS
        and target.tensor_parallel_size == 8 and target.enable_expert_parallel
        and target.data_parallel_size == target.pipeline_parallel_size == 1
        and target.decode_context_parallel_size == 1
        and not target.enable_dbo and not target.enable_eplb and not target.enable_elastic_ep
        and p.use_ep and p.ep_size == 8 and 0 <= p.ep_rank < 8 and not p.enable_eplb
        and not p.use_passthrough_all2all
        and p.tp_size == p.dp_size == p.pcp_size == p.sp_size == 1
        and moe.moe_backend == "aiter" and moe.in_dtype == torch.bfloat16
        and moe.num_experts == moe.num_logical_experts == 256 and moe.num_local_experts == 32
        and moe.experts_per_token == 6 and moe.hidden_dim == 4096
        and moe.intermediate_size_per_partition == 2048
        and not moe.is_lora_enabled and not moe.has_bias and moe.is_act_and_mul
        and getattr(moe.activation, "value", moe.activation) == "silu"
        and moe.swiglu_limit == 10 and moe.swiglu_alpha in (None, 1.0)
        and moe.swiglu_beta in (None, 0.0)
    )


def local_routes(x, weights, ids, mapping):
    """Use Core's actual expert placement. Keep padding and remote slots inert."""
    torch._assert_async(torch.all((ids >= -1) & (ids < 256)), "Invalid V4 global expert")
    # Clamp before indexing even when the asynchronous check is still pending.
    local = mapping[ids.clamp(0, 255).long()]
    local = torch.where(ids == -1, -1, local)
    return HYV4FlashAiterW4A8Method._prepare_routes_reference(x, weights, local, 32)


class V4AiterTP8Method(SlimQuantMethodBase):
    def __init__(self, moe, config):
        # Core sets max_num_tokens from the scheduler's max_num_batched_tokens.
        if not 0 < moe.max_num_tokens <= _MAX_TOKENS:
            raise ValueError(f"V4 AITER TP8/EP8 requires --max-num-batched-tokens in [1, {_MAX_TOKENS}]")
        super().__init__(moe)
        if not supported(moe, config, _device_architecture()):
            raise ValueError("V4 AITER requires gfx936 BF16 TP8/EP8 SiLU/clamp10 with custom ops")
        offload = config.offload_config
        if (offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size
                or config.load_config.load_format not in ("auto", "safetensors")):
            raise ValueError("V4 AITER requires resident weights loaded from safetensors")
        self._api = _vendor_api()

    def _plan(self, tokens):
        api = self._api
        return shared_plan(api.config, _w4a8_config, tokens, 32, 2048, 4096, 6,
                           api.w4a8, api.moe_c, family="w4a8")

    def process_weights_after_loading(self, layer):
        weights = self._weights
        if weights is None or self._failed:
            raise RuntimeError("V4 AITER expert loading failed or did not run")
        if weights.state == "ready":
            weights.bundle.validate(layer.w13_weight, layer.w2_weight,
                                    layer.w13_weight_scale, layer.w2_weight_scale)
            return
        try:
            scales = weights.begin_packing()
            # SlimQuant is already signed/high-nibble-first with compensated
            # FP32 scales. CT offset conversion or another /16 corrupts it.
            packed = tuple(self._api.prepare(layer.w13_weight, layer.w2_weight, self._plan(1)))
            for dst, value in zip((layer.w13_weight, layer.w2_weight), packed, strict=True):
                if (value.dtype not in (torch.int8, torch.uint8, torch.int32, torch.uint32)
                        or value.nbytes != dst.nbytes or value.device != dst.device
                        or not value.is_contiguous()):
                    raise RuntimeError("Unexpected AITER packed expert layout")
                dst.data = value.view(dst.dtype).view_as(dst)
            weights.bundle = WeightBundle(layer.w13_weight, layer.w2_weight, *scales)
            weights.views = packed
            weights.state = "ready"
            logger.info_once("V4 SlimQuant TP8/EP8 AITER MOE_C, 32 local experts, top-6")
        except BaseException:
            self._failed = True
            weights.state = "failed"
            raise

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        weights = self._weights
        if self._failed or weights is None or weights.state != "ready":
            raise RuntimeError("V4 AITER experts must be packed before use")
        pair = weights.bundle
        pair.validate(layer.w13_weight, layer.w2_weight,
                      layer.w13_weight_scale, layer.w2_weight_scale)
        mapping = layer.expert_map
        if (
            x.ndim != 2 or x.shape[1] != 4096 or x.dtype != torch.bfloat16
            or x.shape[0] > min(_MAX_TOKENS, self.moe.max_num_tokens)
            or topk_ids.shape != (x.shape[0], 6) or topk_weights.shape != topk_ids.shape
            or topk_ids.dtype not in (torch.int32, torch.int64)
            or topk_weights.dtype != torch.float32
            or mapping is None or mapping.shape != (256,)
            or mapping.dtype not in (torch.int32, torch.int64)
            or any(t.device != x.device for t in (mapping, topk_ids, topk_weights, pair.w1))
        ):
            raise ValueError("Invalid V4 TP8 expert inputs or EP placement")
        if not x.shape[0]:
            return torch.empty_like(x)
        h, w, ids, active = local_routes(x, topk_weights, topk_ids, mapping)
        result = self._api.execute(
            h, *weights.views, w, ids, moe_config=self._plan(x.shape[0]),
            activation="silu", w1_scale=pair.s1, w2_scale=pair.s2,
            use_weight_shuffle=True, output_dtype=torch.bfloat16, gemm1_limit=10.0,
        )
        # Core combines shared experts and reduces the TP group exactly once.
        return torch.where(active, result, 0)
