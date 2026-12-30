# SPDX-License-Identifier: Apache-2.0
"""Optional raw packed SlimQuant method on Core's public routed-expert seam."""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import cache
from importlib.metadata import version
import json
from weakref import ref

import torch
from vllm.logger import init_logger
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor import utils as runtime_utils
from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs

from . import slimquant_activation as lifecycle
from .moe.aiter_w4a8 import execute_prepared_w4a8
from .slimquant_legacy_moec import prepare_legacy_moec, uses_legacy_moec

logger = init_logger("vllm.hcu_vllm_das.slimquant_packed_aiter")

_PACKED_LAYOUTS = (("moe_c", "marlin"), ("asm", "raw"), ("triton", "raw"))


@cache
def _aiter_version():
    return version("aiter")


def map_packed_ep_expert_ids(topk_ids, expert_map):
    """Keep Core's coordinate system until each rank runs its local experts."""
    local_ids = expert_map[topk_ids.clamp_min(0).long()]
    return torch.where(topk_ids >= 0, local_ids, -1)


def prepare_packed_provider_inputs(x, topk_weights, topk_ids):
    """Translate Core's padding slots to safe, zero-contribution vendor routes.

    Core uses -1 expert ids for padded tokens. The packed vendor sorter indexes
    expert counters directly and stores one slot per expert/token pair. Give
    padding slots distinct unused ids instead of duplicating an active expert.
    Unused hidden rows may contain NaNs; zero them before zero-weight routes
    are evaluated. Tensor predicates remain dynamic during Graph replay.
    """
    # This is a per-layer operation even for a tiny decode batch. Avoid a
    # sequence of eager sort/scan/gather kernels in the validated HCU geometry.
    # Larger shapes retain the Torch path rather than growing a K-by-K tile
    # or a whole hidden row without a bound.
    if (
        x.is_cuda
        and x.ndim == 2
        and x.is_contiguous()
        and 0 < x.shape[1] <= 8192
        and 0 < topk_ids.shape[-1] <= 32
    ):
        from .slimquant_packed_triton import prepare_provider_inputs

        return prepare_provider_inputs(x, topk_weights, topk_ids)
    valid = topk_ids >= 0
    # Core guarantees top-k <= expert count. Among the first top-k experts,
    # at least as many ids are unused as there are padding slots in this row.
    candidates = torch.arange(topk_ids.shape[-1], device=topk_ids.device)
    occupied = (topk_ids.unsqueeze(-1) == candidates).any(dim=1)
    unused_first = occupied.to(torch.int32).argsort(dim=-1)
    padding_position = ((~valid).cumsum(-1) - 1).clamp_min(0)
    padding_ids = unused_first.gather(-1, padding_position).to(topk_ids.dtype)
    return (
        torch.where(valid.any(-1, keepdim=True), x, 0),
        torch.where(valid, topk_weights, 0),
        torch.where(valid, topk_ids, padding_ids),
    )


def _guard_packed_weights(context):
    """Reject changes before a packed layout or its derived scales are touched."""
    worker = context.worker
    runner = getattr(worker, "model_runner", worker)
    if context.role == "draft":
        getter = getattr(runner, "get_draft_model", None)
        model = getter() if getter else None
    else:
        getter = getattr(runner, "get_model", None)
        model = getter() if getter else getattr(runner, "model", None)
        if context.operation == "start_weight_update":
            engine = getattr(worker, "weight_transfer_engine", None)
            target = getattr(engine, "model", None)
            if target is not None:
                model = target
    if isinstance(model, torch.nn.Module):
        for layer in model.modules():
            method = getattr(layer, "quant_method", None)
            if isinstance(method, SlimQuantPackedAiterExperts):
                method.validate_weight_update(layer, operation=context.operation)


class SlimQuantPackedAiterExperts(FusedMoEMethodBase):
    """Native AITER moe_c over channel-wise packed SlimQuant weights."""

    supports_pre_processed_weights = True

    def __init__(self, moe):
        super().__init__(moe)
        config = get_current_vllm_config_or_none()
        if config is not None and (
            config.offload_config.uva.cpu_offload_gb
            or config.offload_config.prefetch.offload_group_size
        ):
            raise ValueError("AITER packed SlimQuant requires resident expert weights")
        if config is not None:
            # 0.36 uses ordinary buffers for the prepared scales. The worker
            # must still reject reload and transfer before either mutates data.
            from hcu_adapter.bridges.vllm_model_load import (
                register_model_mutation_guard, require_model_mutation_guard,
            )
            require_model_mutation_guard(config)
            register_model_mutation_guard("das_slimquant_packed", _guard_packed_weights)
        parallel = moe.moe_parallel_config
        unsupported = any(
            getattr(parallel, name, 1) != 1
            for name in ("pcp_size", "sp_size")
        )
        # Preserve Core's supported DP all-gather/reduce-scatter dispatch.
        if parallel.dp_size > 1:
            unsupported |= not parallel.use_ag_rs_all2all_kernels
        unsupported |= bool(parallel.enable_eplb)
        if parallel.use_ep:
            # Local AITER outputs require a reducing dispatcher even for DP1.
            unsupported |= parallel.all2all_backend != "allgather_reducescatter"
            unsupported |= parallel.ep_size <= 1 or parallel.tp_size != 1
            unsupported |= moe.num_local_experts < moe.experts_per_token
        else:
            unsupported |= parallel.ep_size != 1
            unsupported |= moe.num_local_experts != moe.num_experts
        unsupported |= any(
            getattr(moe, name, False)
            for name in ("has_bias", "is_lora_enabled", "has_hash_routing")
        )
        unsupported |= any(
            getattr(moe, name, None) is not None
            for name in (
                "swiglu_limit",
                "swiglu_alpha",
                "swiglu_beta",
                "activation_situ_beta",
                "activation_situ_linear_beta",
            )
        )
        unsupported |= getattr(moe.activation, "value", moe.activation) != "silu"
        unsupported |= not moe.is_act_and_mul or moe.moe_backend != "aiter"
        if unsupported:
            raise ValueError(
                "Packed SlimQuant requires SiLU with plain TP or rank-local EP, "
                "using allgather_reducescatter for EP/DP, without bias, "
                "activation overrides, LoRA, PCP, SP or EPLB"
            )
        self._use_ep = parallel.use_ep
        self._provider = None
        self._legacy_moec = None

    def prepare(self):
        try:
            from aiter import QuantType
            from aiter.fused_moe import fused_moe
            from aiter.fused_moe_layout import fused_moe_prepare_weights
        except ImportError as exc:
            raise RuntimeError(
                "AITER packed SlimQuant requires the native W4A8 weight preparation API"
            ) from exc

        self._provider = fused_moe
        self._prepare_weights = fused_moe_prepare_weights
        self._quant_type = QuantType.per_Token

    def validate_weight_update(self, layer, *, operation):
        raise NotImplementedError("AITER packed SlimQuant requires restart to update weights")

    @property
    def topk_indices_dtype(self):
        return torch.int32

    def get_fused_moe_quant_config(self, layer):
        # Public non-internal-MK execution: apply consumes the selected routes.
        return None

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        lifecycle.check_health()
        width = intermediate_size_per_partition
        if hidden_size <= 0 or width <= 0 or hidden_size % 2 or width % 2:
            raise ValueError(
                "packed SlimQuant requires positive even K and intermediate dimensions"
            )
        if params_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("packed SlimQuant requires BF16 or FP16 activations")
        if getattr(layer, "apply_router_weight_on_input", False):
            raise ValueError(
                "packed SlimQuant router-weight-on-input is not yet supported"
            )
        if (
            getattr(self.moe, "hidden_dim_unpadded", hidden_size) != hidden_size
            or getattr(self.moe, "intermediate_size_per_partition_unpadded", width)
            != width
        ):
            raise ValueError("packed SlimQuant padded geometry is not yet supported")
        original_loader = extra_weight_attrs["weight_loader"]
        global_to_local = None
        if self._use_ep:
            expert_map = layer.expert_map
            if expert_map is None or expert_map.shape != (self.moe.num_experts,):
                raise ValueError("Packed SlimQuant EP requires Core's expert map")
            # The IPC skeleton has no checkpoint shards to route. Its map
            # is supplied by the producer, so never read a meta tensor here.
            global_to_local = None if expert_map.is_meta else expert_map.tolist()
            if global_to_local is not None and (
                any(index < -1 for index in global_to_local)
                or sorted(index for index in global_to_local if index >= 0)
                != list(range(num_experts))
            ):
                raise ValueError("Packed SlimQuant EP map must cover each local expert once")
        global_experts = self.moe.num_experts if self._use_ep else num_experts
        layer._slimquant_ready = False
        layer._slimquant_loaded = {
            name: set()
            for name in (
                "w13_weight",
                "w2_weight",
                "w13_weight_scale",
                "w2_weight_scale",
            )
        }
        layer._slimquant_geometry = (num_experts, hidden_size, width)
        tp = self.moe.moe_parallel_config.tp_size
        for name, shape, dtype in [
            ("w13_weight", (num_experts, 2 * width, hidden_size // 2), torch.int8),
            ("w2_weight", (num_experts, hidden_size, width // 2), torch.int8),
            ("w13_weight_scale", (num_experts, 2 * width, 1), torch.float32),
            ("w2_weight_scale", (num_experts, hidden_size, 1), torch.float32),
        ]:
            parameter = torch.nn.Parameter(
                torch.empty(shape, dtype=dtype), requires_grad=False
            )
            attrs = dict(extra_weight_attrs)
            if name.endswith("_scale"):
                attrs["quant_method"] = FusedMoeWeightScaleSupported.CHANNEL.value

            def load(
                param,
                loaded_weight,
                weight_name,
                shard_id,
                expert_id,
                return_success=False,
                *,
                _name=name,
                _dtype=dtype,
            ):
                lifecycle.check_health()
                if self._use_ep and global_to_local is None:
                    raise ValueError("Cannot load checkpoint shards with a meta expert map")
                if not 0 <= expert_id < global_experts:
                    raise ValueError("Packed SlimQuant expert ID outside the model")
                local_id = (
                    expert_id if global_to_local is None else global_to_local[expert_id]
                )
                if local_id < 0:
                    return False if return_success else None
                if loaded_weight.dtype != _dtype:
                    raise ValueError(f"packed SlimQuant {_name} dtype must be {_dtype}")
                shards = ("w2",) if _name.startswith("w2_") else ("w1", "w3")
                if shard_id not in shards:
                    raise ValueError("packed SlimQuant unexpected checkpoint shard")
                if _name.endswith("_scale"):
                    expected = (hidden_size, 1) if shard_id == "w2" else (width * tp, 1)
                    if not bool(
                        torch.isfinite(loaded_weight).all()
                        and (loaded_weight > 0).all()
                        and (loaded_weight <= torch.finfo(torch.float32).max / 16).all()
                    ):
                        raise ValueError(
                            "packed SlimQuant scales must be positive finite FP32 after x16"
                        )
                else:
                    expected = (
                        (hidden_size, width * tp // 2)
                        if shard_id == "w2"
                        else (width * tp, hidden_size // 2)
                    )
                if tuple(loaded_weight.shape) != expected:
                    raise ValueError(
                        f"packed SlimQuant {_name} shape requires {expected}"
                    )
                if layer._slimquant_ready:
                    layer._slimquant_ready = False
                    for entries in layer._slimquant_loaded.values():
                        entries.clear()
                loaded = original_loader(
                    param,
                    loaded_weight,
                    weight_name,
                    shard_id,
                    expert_id,
                    return_success,
                )
                if loaded is not False:
                    layer._slimquant_loaded[_name].add((local_id, shard_id))
                return loaded

            attrs["weight_loader"] = load
            set_weight_attrs(parameter, attrs)
            layer.register_parameter(name, parameter)

        # Native and strict IPC both run Core's admission check immediately
        # after construction. Legacy MOE_C has no transferable PreparedMoe.
        self.supports_pre_processed_weights = not uses_legacy_moec(self.moe, layer)

    def process_weights_after_loading(self, layer):
        lifecycle.check_health()
        # Ready weights already use the selected execution layout. A real
        # checkpoint reload clears ready and its shard ledger in the loader.
        # Reject before resetting state or shuffling transformed bytes again.
        if layer._slimquant_ready:
            raise ValueError("packed SlimQuant generation is already processed; reload checkpoint weights first")
        layer._slimquant_ready = False
        if runtime_utils.is_weights_pre_processed():
            self._restore_prepared(layer)
            layer._slimquant_ready = True
            return
        experts, _, _ = layer._slimquant_geometry
        for name, seen in layer._slimquant_loaded.items():
            shards = ("w2",) if name.startswith("w2_") else ("w1", "w3")
            required = {
                (expert, shard) for expert in range(experts) for shard in shards
            }
            if seen != required:
                raise ValueError(f"incomplete packed SlimQuant generation for {name}")
        legacy = prepare_legacy_moec(self.moe, layer)
        if legacy is not None:
            runtime_utils.replace_parameter(layer, "w13_weight", legacy.weights[0])
            runtime_utils.replace_parameter(layer, "w2_weight", legacy.weights[1])
            legacy.weights = (layer.w13_weight, layer.w2_weight)
            # The gfx936 legacy provider has no portable PreparedMoe metadata.
            self.supports_pre_processed_weights = False
            self._legacy_moec = legacy
            self._prepared = None
            layer._slimquant_ready = True
            torch.cuda.empty_cache()
            logger.info("SlimQuant AITER legacy MOE_C: gfx936 EP8 checkpoint scales, native INT4 x16")
            return
        s1, s2 = layer.w13_weight_scale, layer.w2_weight_scale
        free_before, _ = torch.cuda.mem_get_info()
        cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        if cached >= 256 * 2**20 and free_before < 3 * 2**30:
            torch.cuda.empty_cache()
        p1, p2, prepared = self._prepare_weights(
            layer.w13_weight.view(torch.uint8),
            layer.w2_weight.view(torch.uint8),
            w1_scale=s1 * 16,
            w2_scale=s2 * 16,
            quant_type=self._quant_type,
            quant_dtype_a=torch.int8,
            dtype=self.moe.in_dtype,
            topk=self.moe.experts_per_token,
            activation="silu",
            backend="auto",
        )
        contract = (prepared.decision.family, prepared.layout)
        if contract not in _PACKED_LAYOUTS or prepared.decision.layout != prepared.layout:
            raise RuntimeError(f"unsupported packed SlimQuant AITER layout: {contract}")
        # Core may copy the prepared bytes into existing checkpoint storage.
        # Keep one pair of weights and point AITER's identity checks at it.
        runtime_utils.replace_parameter(layer, "w13_weight", p1)
        runtime_utils.replace_parameter(layer, "w2_weight", p2)
        if p1 is not layer.w13_weight or p2 is not layer.w2_weight:
            p1, p2 = layer.w13_weight, layer.w2_weight
            prepared = replace(prepared, _w1_ref=ref(p1), _w2_ref=ref(p2))
        self._prepared = (p1, p2, prepared)
        self._rejected_prefill_rows = set()
        decision = asdict(prepared.decision)
        decision["feasible"] = sorted(decision["feasible"])
        meta = {
            "version": 1,
            "aiter": _aiter_version(),
            "arch": prepared.arch,
            "cu_num": prepared.cu_num,
            "signature": asdict(prepared.signature),
            "decision": decision,
            "geometry": layer._slimquant_geometry,
            "shapes": [list(p1.shape), list(p2.shape)],
        }
        layer.register_buffer(
            "_slimquant_ipc_meta",
            torch.tensor(list(json.dumps(meta).encode()), dtype=torch.uint8, device="cpu"),
            persistent=False,
        )
        # Keep the v1 buffer names. AITER owns the prepared scales: raw
        # retains the input scales, while Marlin has already divided by 16.
        layer.register_buffer("_slimquant_marlin_scale1", prepared.w1_scale, persistent=False)
        layer.register_buffer("_slimquant_marlin_scale2", prepared.w2_scale, persistent=False)
        layer._slimquant_ready = True
        # The raw parameter storage is now inactive. Reclaim it before lazy
        # attention and hipBLASLt initialization in a highly occupied rank.
        torch.cuda.empty_cache()
        logger.info("SlimQuant AITER prepared packed INT4: family=%s layout=%s", prepared.decision.family, prepared.layout)

    def _restore_prepared(self, layer):
        from aiter.fused_moe_layout import (
            PreparedMoe,
            PrepareSignature,
            resolve_runtime_weights,
        )
        from aiter.fused_moe_router import LayoutDecision

        metadata = getattr(layer, "_slimquant_ipc_meta", None)
        if metadata is None or metadata.device.type != "cpu":
            raise RuntimeError("Missing packed SlimQuant IPC layout metadata")
        meta = json.loads(bytes(metadata.tolist()))
        p1, p2 = layer.w13_weight, layer.w2_weight
        s1, s2 = layer._slimquant_marlin_scale1, layer._slimquant_marlin_scale2
        decision = meta["decision"]
        layout = decision["layout"]
        experts, hidden, width = layer._slimquant_geometry
        if (
            meta["version"] != 1
            or meta["aiter"] != _aiter_version()
            or tuple(meta["geometry"]) != layer._slimquant_geometry
            or (decision["family"], layout) not in _PACKED_LAYOUTS
            or p1.device != p2.device
            or s1.shape != (experts, 2 * width, 1)
            or s2.shape != (experts, hidden, 1)
            or (layout == "raw" and (
                p1.shape != (experts, 2 * width, hidden // 2)
                or p2.shape != (experts, hidden, width // 2)
            ))
            or meta["shapes"] != [list(p1.shape), list(p2.shape)]
            or any(t.dtype != torch.uint8 or not t.is_cuda for t in (p1, p2))
            or any(t.dtype != torch.float32 or t.device != p1.device for t in (s1, s2))
        ):
            raise RuntimeError("Incompatible packed SlimQuant IPC layout")
        decision["feasible"] = frozenset(decision["feasible"])
        prepared = PreparedMoe(
            layout=layout,
            w1_scale=s1,
            w2_scale=s2,
            signature=PrepareSignature(**meta["signature"]),
            decision=LayoutDecision(**decision),
            arch=meta["arch"],
            cu_num=meta["cu_num"],
            _w1_ref=ref(p1),
            _w2_ref=ref(p2),
        )
        resolve_runtime_weights(
            p1, p2, prepared, None, None,
            topk=self.moe.experts_per_token,
            activation="silu",
            quant_type=self._quant_type,
            quant_dtype_a=torch.int8,
            dtype=self.moe.in_dtype,
        )
        self._prepared = (p1, p2, prepared)
        self._rejected_prefill_rows = set()
        logger.debug("Restored SlimQuant AITER %s weights from IPC", layout)

    def apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        shared_experts=None,
        shared_experts_input=None,
    ):
        lifecycle.check_health()
        if self._provider is None or not layer._slimquant_ready:
            raise RuntimeError(
                "packed SlimQuant requires prepared provider and complete raw weights"
            )
        _, hidden, _ = layer._slimquant_geometry
        if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("packed SlimQuant execution requires HCU BF16/FP16 inputs")
        if x.ndim != 2 or x.shape[-1] != hidden or not x.is_contiguous():
            raise ValueError(
                "packed SlimQuant requires contiguous token-by-hidden inputs"
            )
        if (
            topk_ids.dtype != torch.int32
            or topk_weights.dtype != torch.float32
            or topk_ids.shape != topk_weights.shape
            or topk_ids.shape[0] != x.shape[0]
        ):
            raise ValueError("packed SlimQuant route metadata is incompatible")
        # Core has already scheduled shared experts and merges/reduces its
        # output after this routed-only return. Do not execute them twice.
        if self._use_ep:
            topk_ids = map_packed_ep_expert_ids(topk_ids, layer.expert_map)
        x, topk_weights, topk_ids = prepare_packed_provider_inputs(
            x, topk_weights, topk_ids
        )
        if self._legacy_moec is not None:
            return self._legacy_moec(x, topk_weights, topk_ids)
        p1, p2, prepared = self._prepared
        return execute_prepared_w4a8(
            self._provider,
            self._rejected_prefill_rows,
            x,
            p1,
            p2,
            topk_weights,
            topk_ids,
            quant_type=self._quant_type,
            quant_dtype_a=torch.int8,
            dtype=x.dtype,
            activation="silu",
            prepared=prepared,
        )
