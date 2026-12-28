# SPDX-License-Identifier: Apache-2.0
"""Validation and preparation for Channel-FP8 token activations."""
from __future__ import annotations

import inspect
import os

import torch
from vllm.distributed import get_ep_group
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    get_ep_all2all_manager,
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ht import (
    DeepEPHTPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ll import (
    DeepEPLLPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.utils import (
    moe_kernel_quantize_input,
    normalize_batched_scales_shape,
)
from vllm.platforms import current_platform
from vllm.v1.worker.ubatching import dbo_current_ubatch_id


class ChannelFP8PrepareError(RuntimeError):
    """The requested activation layout is outside the owned contract."""


def prepare_channel_activation(
    hidden_states: torch.Tensor,
    *,
    logical_k: int,
    padded_rows: int,
    clamp_limit: float | None = None,
    overlap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if overlap:
        raise ChannelFP8PrepareError("Channel-FP8 activation overlap is unsupported")
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2:
        raise ChannelFP8PrepareError("Channel-FP8 activation must be rank-2 [M,K]")
    if hidden_states.shape[1] != logical_k or logical_k <= 0:
        raise ChannelFP8PrepareError(
            f"Channel-FP8 activation K={hidden_states.shape[1]} does not match logical K={logical_k}"
        )
    rows = int(hidden_states.shape[0])
    if padded_rows < rows or padded_rows < 0:
        raise ChannelFP8PrepareError(
            f"Channel-FP8 padded rows {padded_rows} are smaller than request rows {rows}"
        )
    if not hidden_states.is_floating_point() or hidden_states.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ChannelFP8PrepareError("Channel-FP8 activation must be float16, bfloat16 or float32")
    values = hidden_states.float()
    if clamp_limit is not None:
        if not torch.isfinite(torch.tensor(clamp_limit)) or clamp_limit <= 0:
            raise ChannelFP8PrepareError("Channel-FP8 clamp_limit must be finite and positive")
        values = values.clamp(-float(clamp_limit), float(clamp_limit))
    if rows == 0:
        return (
            torch.empty((0, logical_k), dtype=torch.float8_e4m3fn, device=hidden_states.device),
            torch.empty((0, 1), dtype=torch.float32, device=hidden_states.device),
        )
    fp8_max = 448.0
    scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / fp8_max
    quantized = (values / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return quantized.contiguous(), scale.to(torch.float32).contiguous()



def _check_quant_config(quant_config):
    if (quant_config.quant_dtype != torch.float8_e4m3fn
            or quant_config.block_shape is not None
            or not quant_config.per_act_token_quant
            or not quant_config.per_out_ch_quant
            or quant_config.a1_scale is not None
            or quant_config.is_scale_swizzled):
        raise ChannelFP8PrepareError(
            "Channel-FP8 requires unblocked dynamic token FP8 and channel scales"
        )


def _check_input(a1, topk_weights, topk_ids, num_experts):
    if a1.ndim != 2 or a1.dtype != torch.bfloat16:
        raise ChannelFP8PrepareError("DeepEP Channel-FP8 requires BF16 [M,K] input")
    if (topk_ids.ndim != 2 or topk_ids.shape[0] != a1.shape[0]
            or topk_weights.shape != topk_ids.shape
            # v0.33 core routers emit int32 topk_ids; accept both int32/int64.
            or topk_ids.dtype not in (torch.int32, torch.int64)
            or topk_weights.dtype != torch.float32
            or topk_weights.device != a1.device or topk_ids.device != a1.device
            or num_experts <= 0):
        raise ChannelFP8PrepareError("Channel-FP8 routing shape/dtype/device mismatch")


class HcuChannelFP8HTPrepareAndFinalize(DeepEPHTPrepareAndFinalize):
    """Preserve native HT transport and quantize tokens at the receiver.

    Native HT's non-block receiver quantizes per tensor. Deferring that step
    keeps the native event, expert-id restoration and metadata logic while
    selecting the owned per-token contract after dispatch.
    """

    def prepare_async(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                      apply_router_weight_on_input, quant_config,
                      defer_input_quant=False):
        _check_quant_config(quant_config)
        _check_input(a1, topk_weights, topk_ids, num_experts)
        if defer_input_quant:
            raise ChannelFP8PrepareError("Channel-FP8 experts require quantized inputs")
        receiver = super().prepare_async(
            a1, topk_weights, topk_ids, num_experts, expert_map,
            apply_router_weight_on_input, quant_config, defer_input_quant=True,
        )

        def receive():
            values, _, metadata, ids, weights = receiver()
            if values.shape[0] == 0:
                q = values.to(torch.float8_e4m3fn)
                scale = torch.empty((0, 1), dtype=torch.float32, device=values.device)
            else:
                q, scale = moe_kernel_quantize_input(
                    values, None, quant_dtype=torch.float8_e4m3fn,
                    per_act_token_quant=True, block_shape=None,
                    is_scale_swizzled=False,
                )
            if (q.shape != values.shape or q.dtype != torch.float8_e4m3fn
                    or scale.dtype != torch.float32
                    or scale.shape != (values.shape[0], 1)
                    or not scale.is_contiguous()):
                raise ChannelFP8PrepareError("HT token quantizer returned invalid FP8/scale layout")
            return q, scale, metadata, ids, weights

        return receive


def _has_ht_sm_override() -> bool:
    from .. import environment

    # A configured 24 SMs is indistinguishable from DeepEP's default on Buffer.
    if hasattr(environment, "deepep_num_sms"):
        return environment.deepep_num_sms() is not None
    # Older plugin revisions lack the HT manager hook. Only check presence.
    return bool(os.getenv("VLLM_HCU_DEEPEP_NUM_SMS", "").strip())


class V4FlashHTPrepareAndFinalize(DeepEPHTPrepareAndFinalize):
    """Quantize each token once before HT dispatch. Core owns the wire and combine."""

    def __init__(self, buffer, num_dispatchers, dp_size, rank_expert_offset):
        import deep_ep
        from vllm.logger import init_logger

        super().__init__(buffer, num_dispatchers, dp_size, rank_expert_offset)
        # v0.28's DeepEP auto manager used 48 SMs for intra-node HT. Keep
        # this local to the V4 handle, including Core's default fallback.
        self._ht_configs = None
        if (num_dispatchers == 8 and deep_ep.Buffer.num_sms == 24
                and not _has_ht_sm_override()):
            configs = (deep_ep.Config(48, 6, 256, 6, 128),
                       deep_ep.Config(48, 4, 256, 6, 128))
            required = max(c.get_nvl_buffer_size_hint(4096 * 2, 8) for c in configs)
            if required <= buffer.num_nvl_bytes:
                self._ht_configs = configs
                init_logger(f"vllm.{__name__}").info_once("V4 Flash FP8 HT dispatch/combine uses 48 SMs")

    def _get_dispatch_config(self):
        return self._ht_configs[0] if self._ht_configs else super()._get_dispatch_config()

    def _get_combine_config(self):
        return self._ht_configs[1] if self._ht_configs else super()._get_combine_config()

    def prepare_async(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                      apply_router_weight_on_input, quant_config,
                      defer_input_quant=False):
        _check_quant_config(quant_config)
        _check_input(a1, topk_weights, topk_ids, num_experts)
        if (defer_input_quant or apply_router_weight_on_input or a1.shape[1] != 4096
                or num_experts != getattr(self, "routed_experts", 272)
                or topk_ids.shape[1] != 6):
            raise ChannelFP8PrepareError("Expected static V4 Flash HT routing")
        if a1.shape[0] == 0:
            q = a1.to(quant_config.quant_dtype)
            scale = torch.empty((0, 1), dtype=torch.float32, device=a1.device)
        else:
            q, scale = moe_kernel_quantize_input(
                a1.contiguous(), None, quant_dtype=quant_config.quant_dtype,
                per_act_token_quant=True, block_shape=None, is_scale_swizzled=False)
        if (q.dtype != torch.float8_e4m3fn or q.shape != a1.shape
                or scale.dtype != torch.float32 or scale.shape != (a1.shape[0], 1)):
            raise ChannelFP8PrepareError("Expected one FP32 scale per FP8 row")
        # The Core receiver retains transported scales with defer_input_quant.
        return self._do_dispatch(
            tokens=q, token_scales=scale, rank_topk_ids=topk_ids,
            rank_topk_weights=topk_weights, num_experts=num_experts,
            a1_scale=None, quant_config=quant_config, defer_input_quant=True)


def _check_ll_buffer(buffer):
    # Validate the HCU Python wire ABI before allocating or dispatching.
    contracts = (
        ("low_latency_dispatch", (None,) * 5,
         dict(quant_type=2, quant_group_size=0, fp8_round_scale=False,
              async_finish=False, return_recv_hook=True),
         ("topk_weight", "quant_type", "quant_group_size", "fp8_round_scale")),
        ("low_latency_combine", (None,) * 4,
         dict(async_finish=False, zero_copy=False, return_recv_hook=True, out=None),
         ("topk_weights", "handle", "out")),
    )
    for name, args, kwargs, fields in contracts:
        function = getattr(buffer, name, None)
        try:
            signature = inspect.signature(function)
            if any(field not in signature.parameters for field in fields):
                raise TypeError("required HCU wire fields are absent")
            signature.bind(*args, **kwargs)
        except (TypeError, ValueError) as error:
            raise ChannelFP8PrepareError(
                f"HCU Channel-FP8 requires a compatible DeepEP {name} ABI: {error}"
            ) from error


class HcuChannelFP8LLPrepareAndFinalize(DeepEPLLPrepareAndFinalize):
    """Own HCU channel dispatch; inherit native handle slots and combine."""

    def __init__(self, *args, clean_before_dispatch=False, **kwargs):
        super().__init__(*args, **kwargs)
        _check_ll_buffer(self.buffer)
        self._clean_before_dispatch = clean_before_dispatch
        if clean_before_dispatch:
            try:
                signature = inspect.signature(self.buffer.clean_low_latency_buffer)
                if "num_topk" not in signature.parameters:
                    raise TypeError("dispatch top-k is missing")
                signature.bind(1, 4096, 256, quant_group_size=0, num_topk=6)
            except (AttributeError, TypeError, ValueError) as error:
                raise ChannelFP8PrepareError(
                    f"DeepEP auto requires top-k-aware LL cleanup: {error}"
                ) from error

    def _clean_shared_buffer_once(self, hidden, num_experts, num_topk):
        from vllm.forward_context import get_forward_context

        cleaned = get_forward_context().additional_kwargs.setdefault(
            "hcu_deepep_auto_cleaned_buffers", {},
        )
        geometry = self.max_tokens_per_rank, hidden, num_experts, num_topk
        key = id(self.buffer)
        if key in cleaned:
            if cleaned[key] != geometry:
                raise ChannelFP8PrepareError("DeepEP auto shared LL layout changed within a forward")
            return
        self.buffer.clean_low_latency_buffer(
            self.max_tokens_per_rank, hidden, num_experts,
            quant_group_size=0, num_topk=num_topk,
        )
        cleaned[key] = geometry

    def prepare_async(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                      apply_router_weight_on_input, quant_config,
                      defer_input_quant=False):
        _check_quant_config(quant_config)
        _check_input(a1, topk_weights, topk_ids, num_experts)
        if defer_input_quant:
            raise ChannelFP8PrepareError("Channel-FP8 LL cannot defer token quantization")
        if a1.shape[0] > self.max_tokens_per_rank:
            raise ChannelFP8PrepareError("Channel-FP8 LL request exceeds dispatch capacity")
        if a1.shape[1] not in self.SUPPORTED_HIDDEN_SIZES:
            raise ChannelFP8PrepareError("Channel-FP8 LL hidden size is unsupported by DeepEP")
        if apply_router_weight_on_input:
            if topk_ids.shape[1] != 1:
                raise ChannelFP8PrepareError("Channel-FP8 router-weight input requires topk=1")
            a1 = a1 * topk_weights.to(a1.dtype)
        ids = self._map_global_to_physical_ids(topk_ids)
        if self._clean_before_dispatch:
            self._clean_shared_buffer_once(a1.shape[1], num_experts, ids.shape[1])
        returned = self.buffer.low_latency_dispatch(
            a1, ids, topk_weights, self.max_tokens_per_rank, num_experts,
            quant_type=2, quant_group_size=0, fp8_round_scale=False,
            async_finish=False, return_recv_hook=True,
        )
        if not isinstance(returned, tuple) or len(returned) != 5:
            raise ChannelFP8PrepareError("HCU LL dispatch returned an invalid result tuple")
        expert_x, counts, handle, _, hook = returned
        self.handles[dbo_current_ubatch_id()] = handle
        if not callable(hook):
            raise ChannelFP8PrepareError("HCU LL dispatch did not provide a receive hook")

        def receive():
            if not isinstance(expert_x, tuple) or len(expert_x) != 2:
                raise ChannelFP8PrepareError("HCU LL dispatch must return (FP8, token scale)")
            values, scales = expert_x
            capacity = self.max_tokens_per_rank * self.num_dispatchers()
            if (values.ndim != 3 or values.dtype != torch.float8_e4m3fn
                    or values.shape[1:] != (capacity, a1.shape[1])
                    or values.device != a1.device or not values.is_contiguous()
                    or counts.dtype != torch.int32 or counts.shape != (values.shape[0],)
                    or counts.device != a1.device or not counts.is_contiguous()
                    or values.shape[0] * self.num_dispatchers() != num_experts):
                raise ChannelFP8PrepareError("HCU LL dispatch expert buffer/counts layout mismatch")
            if (scales.dtype != torch.float32 or scales.device != a1.device
                    or scales.shape not in (values.shape[:2], (*values.shape[:2], 1))
                    or not scales.is_contiguous()):
                raise ChannelFP8PrepareError("HCU LL dispatch requires contiguous FP32 token scales")
            scales = scales.view(values.shape[:2])
            metadata = mk.ExpertTokensMetadata(counts, None)
            return values, scales, metadata, None, None

        return hook, receive


def make_channel_prepare(moe, quant_config, routing_tables, config=None,
                         clean_before_dispatch=False):
    """Use Core's manager/handle factory and reconstruct only the owned owner.

    Native constructors retain buffer lifetime and routing-table conversion;
    no process-wide factory, group or oracle is replaced.
    """
    _check_quant_config(quant_config)
    parallel = moe.moe_parallel_config
    if clean_before_dispatch and not parallel.use_deepep_ll_kernels:
        raise ChannelFP8PrepareError("Shared-buffer cleanup requires a DeepEP LL owner")
    if parallel.all2all_backend == "allgather_reducescatter":
        from ..dspark_agrs import is_owned_draft, make_channel_draft_prepare
        from .channel_agrs import make_target_prepare
        from vllm.config import get_current_vllm_config

        cfg = config if config is not None else get_current_vllm_config()
        if is_owned_draft(cfg):
            return make_channel_draft_prepare(moe, cfg)
        return make_target_prepare(cfg, moe, quant_config, routing_tables)
    if bool(parallel.use_deepep_ht_kernels) == bool(parallel.use_deepep_ll_kernels):
        raise ChannelFP8PrepareError("Channel-FP8 requires exactly one DeepEP HT/LL route")
    manager = get_ep_all2all_manager()
    if (manager.world_size != parallel.ep_size
            or manager.dp_world_size != parallel.dp_size
            or moe.num_local_experts * manager.world_size != moe.num_experts):
        raise ChannelFP8PrepareError("Channel-FP8 EP membership/expert capacity mismatch")
    native = maybe_make_prepare_finalize(
        moe, quant_config, routing_tables=routing_tables,
        allow_new_interface=True, all2all_manager=manager,
    )
    if parallel.use_deepep_ht_kernels:
        if not isinstance(native, DeepEPHTPrepareAndFinalize):
            raise ChannelFP8PrepareError("Core factory returned an incompatible HT owner")
        return HcuChannelFP8HTPrepareAndFinalize(
            native.buffer, native.num_dispatchers(), native.dp_size,
            native.rank_expert_offset,
        )
    if not isinstance(native, DeepEPLLPrepareAndFinalize):
        raise ChannelFP8PrepareError("Core factory returned an incompatible LL owner")
    return HcuChannelFP8LLPrepareAndFinalize(
        native.buffer, native.max_tokens_per_rank, native.num_dispatchers(),
        use_fp8_dispatch=True, global_to_physical=native.global_to_physical,
        physical_to_global=native.physical_to_global,
        local_expert_global_ids=native.local_expert_global_ids,
        clean_before_dispatch=clean_before_dispatch,
    )


__all__ = [
    "ChannelFP8PrepareError", "prepare_channel_activation",
    "HcuChannelFP8HTPrepareAndFinalize", "HcuChannelFP8LLPrepareAndFinalize",
    "make_channel_prepare",
]
