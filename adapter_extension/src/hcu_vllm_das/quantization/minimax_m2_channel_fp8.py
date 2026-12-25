"""MiniMax M2.5 channel-FP8 MoE admission over the public AITER ABI."""
from __future__ import annotations

from contextvars import ContextVar

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterFp8ChannelExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    make_fp8_moe_kernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (
    CompressedTensorsW8A8Fp8MoEMethod,
)

from ..adapter_api import adapter_module
from ..moe import aiter_fp8 as common
from ..moe.packed_reload import require_update_preflight

NAME = "hcu_minimax_m2_channel_fp8"
_RELOAD_LAYERS = ContextVar("minimax_reload_layers", default=frozenset())
_EXPERT_PARAMS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def _validate_projection(param, loaded_weight, shard_id):
    # Core accepts partial writes for padded models. This method admits
    # only unpadded TP8. W2 channel scales are replicated, not TP-sliced.
    rows, cols = param.shape[1:]
    scale = param.dtype == torch.float32
    if shard_id in ("w1", "w3"):
        rows = (rows // 2) * 8
    elif shard_id == "w2" and not scale:
        cols *= 8
    valid_dtypes = ((torch.float32, torch.bfloat16, torch.float16) if scale
                    else (torch.float8_e4m3fn,))
    if loaded_weight.shape != (rows, cols) or loaded_weight.dtype not in valid_dtypes:
        raise RuntimeError(
            f"MiniMax M2.5 invalid expert shard {shard_id}: expected "
            f"{(rows, cols)} {valid_dtypes}, got {tuple(loaded_weight.shape)} "
            f"{loaded_weight.dtype}"
        )


def _load_initial_shard(param, loaded_weight, weight_name, shard_id, expert_id,
                        return_success=False):
    # Keep Core's bound loader on the parameter so its meta snapshot can
    # detach and restore the layer reference. Never retain checkpoint tensors.
    _validate_projection(param, loaded_weight, shard_id)
    loaded = param._minimax_loader(
        param=param, loaded_weight=loaded_weight, weight_name=weight_name,
        shard_id=shard_id, expert_id=expert_id, return_success=True,
    )
    if loaded and not param.is_meta:
        if not hasattr(param, "_minimax_shards"):
            param._minimax_shards = []
        param._minimax_shards.append((expert_id, shard_id))
    return loaded if return_success else None


def _reject_packed_shard(param, loaded_weight, weight_name, shard_id, expert_id,
                         return_success=False):
    # Core restores the live owners immediately after processing a full
    # layer. Later checkpoint chunks must never write into shuffled storage.
    raise RuntimeError(
        f"MiniMax M2.5 expert layer already packed: unexpected {weight_name} "
        f"shard {expert_id}/{shard_id}. Reload the complete checkpoint."
    )


def _guard_empty_reload(layer):
    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

    # Core 0.33 restores old kernel tensors for an empty layer and skips
    # process_weights_after_loading. Its last step on both paths is reset().
    # Scope the check to this layer's record, never the shared Core class.
    info = get_layerwise_info(layer)
    reset = info.reset
    if getattr(reset, "_minimax_checked", False):
        return
    # Core holds records in a weak-key dictionary. Do not retain the layer.
    name = getattr(layer, "layer_name", "MiniMax M2.5")
    missing = False

    def checked_reset():
        nonlocal missing
        # A failed finish can be retried after Core has cleared the counters
        # and restored the old owners. An idle reset must repeat the failure.
        # Only an active reload reaching reset after processing new weights
        # can clear it. Keep releasing Core's per-attempt buffers either way.
        if info.kernel_tensors is not None and info.can_load():
            missing = info.load_numel == 0
        reset()
        if missing:
            raise RuntimeError(
                f"MiniMax M2.5 missing expert layer {name} during checkpoint reload. "
                "Reload the complete model before serving."
            )

    checked_reset._minimax_checked = True
    # Explicit abort must release storage without reporting a second error.
    checked_reset._minimax_abort = reset
    info.reset = checked_reset


_NO_LOADER = object()


class _DenseTransfer:
    """Validate MiniMax checkpoint parameters before Core accepts a short layer."""

    def __init__(self, layer):
        # Inspect the pre-packing parameters, not generated buffers or the
        # previous transfer. A failed copy-back may never reach info.reset().
        self.required = {
            name for name, param in layer.named_parameters(recurse=False)
            if name in ("weight", "bias", "weight_scale") and param.numel()
        }
        self.received = {}
        self.short = False
        self.duplicate = None

    def seal(self, info, sealed):
        # Core has already restored live parameters. A later load_weights
        # call resolves those owners again and bypasses the online loader.
        if info.kernel_tensors is None:
            return
        owners, _ = info.kernel_tensors
        for name in self.required:
            param = owners.get(name)
            if param is None or param in sealed:
                continue
            sealed[param] = getattr(param, "weight_loader", _NO_LOADER)

            def reject(*args, _name=name, **kwargs):
                self.duplicate = _name
                raise RuntimeError(f"MiniMax duplicate completed parameter: {_name}")

            param.weight_loader = reject

    def record(self, info):
        if not info.loaded_weights:
            return
        self.short = info.load_numel < info.load_numel_total
        for name, bound in info.loaded_weights:
            if name in self.required:
                args = bound.arguments
                shard = args.get("loaded_shard_id", args.get("shard_id"))
                self.received.setdefault(name, []).append(shard)

    def validate(self, layer):
        if self.duplicate is not None:
            raise RuntimeError(f"MiniMax duplicate completed parameter: {self.duplicate}")
        for name in sorted(self.required):
            shards = self.received.get(name, [])
            # A single fused tensor is valid, including a padded vocabulary.
            if shards == [None]:
                continue
            if shards and all(isinstance(s, str) for s in shards):
                if sorted(shards) == ["k", "q", "v"]:
                    continue
            elif shards and all(isinstance(s, int) for s in shards):
                if not self.short and sorted(shards) == list(range(len(shards))):
                    continue
            prefix = getattr(layer, "prefix", type(layer).__name__)
            raise RuntimeError(
                f"MiniMax checkpoint requires resending {prefix}.{name}: "
                f"missing or duplicate shards {shards}"
            )


class _CheckpointTransfer:
    """Adapter calls this on the selected model, including on receive failures."""

    def __init__(self, model):
        from weakref import ref

        self.model = ref(model)
        self.active = {}
        self.require_resend = {}
        self.dense = {}
        self.sealed = {}
        self.ready = True
        self.pending_dispatch = False
        self.bias_loaders = {}
        self.pending_bias = set()

    def _track_bias(self, name, param):
        # Core excludes e_score_correction_bias from both meta restoration
        # and layerwise counters. The MoE parent and router can share it.
        if param in self.bias_loaders:
            return
        loader = getattr(param, "weight_loader", None)
        if not callable(loader):
            raise RuntimeError(f"MiniMax routing bias has no checkpoint loader: {name}")

        def load_bias(param, loaded_weight):
            if param not in self.pending_bias:
                raise RuntimeError(f"MiniMax duplicate routing bias: {name}")
            if loaded_weight.shape != param.shape:
                raise ValueError(f"MiniMax routing bias shape mismatch: {name}")
            result = loader(param, loaded_weight)
            self.pending_bias.remove(param)
            return result

        self.bias_loaders[param] = loader
        self.pending_bias.add(param)
        param.weight_loader = load_bias

    @staticmethod
    def _record(info, coverage):
        # Core can finish a fused layer on element count alone. A repeated Q
        # shard must not stand in for a missing K shard during recovery.
        if not info.load_numel:
            return
        for name, bound in info.loaded_weights:
            args = bound.arguments
            shard = args.get("loaded_shard_id", args.get("shard_id"))
            # Standard linear loaders use string or integer shard IDs.
            key = (name, shard if isinstance(shard, (str, int)) else None)
            weight = args.get("loaded_weight")
            size = weight.numel() if isinstance(weight, torch.Tensor) else 1
            coverage[key] = max(coverage.get(key, 0), size)

    @staticmethod
    def _track_reset(info, reset, coverage, dense, sealed):
        # Completed layers reset during receive, before validate. Capture only
        # coverage and protect restored owners until the transaction ends.
        def tracked_reset():
            if dense is not None:
                dense.record(info)
                dense.seal(info, sealed)
            _CheckpointTransfer._record(info, coverage)
            reset()

        info.reset = tracked_reset

    def __call__(self, action):
        from vllm.model_executor.model_loader.reload import layerwise

        model = self.model()
        if action == "start":
            self.ready = False
            self.pending_dispatch = True
            # Core has just replaced live parameters with meta tensors.
            for layer in model.modules():
                info = layerwise.get_layerwise_info(layer)
                self.active[layer] = (info, info.reset, {})
            for layer, (info, reset, coverage) in self.active.items():
                bias = layer._parameters.get("e_score_correction_bias")
                if bias is not None:
                    self._track_bias("e_score_correction_bias", bias)
                if info.loaded_weights or info.load_numel:
                    raise RuntimeError("MiniMax reload found buffered weights from a prior update")
                if info.load_numel_total and not getattr(reset, "_minimax_checked", False):
                    dense = None
                    if layer._parameters.get("weight") is not None:
                        dense = self.dense[layer] = _DenseTransfer(layer)
                    self._track_reset(info, reset, coverage, dense, self.sealed)
        elif action == "validate":
            if self.pending_bias:
                raise RuntimeError("MiniMax missing routing bias e_score_correction_bias")
            for layer, (info, reset, coverage) in self.active.items():
                if getattr(reset, "_minimax_checked", False):
                    # Nonempty experts check their exact shard set before packing.
                    if info.can_load() and not info.load_numel:
                        name = getattr(layer, "layer_name", "MiniMax M2.5")
                        raise RuntimeError(f"MiniMax M2.5 missing expert layer {name}")
                    continue
                if layer in self.dense:
                    dense = self.dense[layer]
                    dense.record(info)
                    dense.validate(layer)
                self._record(info, coverage)
                for key, size in self.require_resend.get(layer, {}).items():
                    # A complete fused tensor can replace split projections
                    # and vice versa. Still check sizes for matching keys.
                    if (key not in coverage and layer in self.dense
                            and key[0] in self.dense[layer].required):
                        continue
                    if coverage.get(key, -1) < size:
                        raise RuntimeError(f"MiniMax recovery requires resending {key}")
        elif action in ("abort", "end"):
            self.ready = False
            self.pending_dispatch = True
            # Shared parameters must be restored exactly once.
            for param, loader in self.sealed.items():
                if loader is _NO_LOADER:
                    del param.weight_loader
                else:
                    param.weight_loader = loader
            self.sealed.clear()
            for param, loader in self.bias_loaders.items():
                param.weight_loader = loader
            self.bias_loaders.clear()
            self.pending_bias.clear()
            # Restore per-record callbacks even if restoring an owner fails.
            for info, reset, _ in self.active.values():
                info.reset = reset
            if action == "end":
                self.require_resend.clear()
            else:
                # Core skips records still marked loadable on the next start.
                # Restore owners and discard shards. Values already copied
                # cannot be undone, so require a fresh resend on retry.
                if hasattr(model, "_original_do_torchao_reload"):
                    model._do_torchao_reload = model._original_do_torchao_reload
                for layer, (info, reset, coverage) in self.active.items():
                    # Capture pending records even when copy-back failed before
                    # tracked_reset. Experts already validate all projections.
                    if not getattr(reset, "_minimax_checked", False):
                        self._record(info, coverage)
                    if coverage:
                        required = self.require_resend.setdefault(layer, {})
                        for key, size in coverage.items():
                            required[key] = max(required.get(key, 0), size)
                    if info.kernel_tensors is not None:
                        layerwise._place_kernel_tensors(layer, info)
                        layerwise.LOADING_LAYERS.discard(layer)
                        getattr(reset, "_minimax_abort", reset)()
            self.active.clear()
            self.dense.clear()
            self.ready = action == "end"
        else:
            raise ValueError(f"Unknown MiniMax weight update action {action!r}")


def install_transfer_guard(model):
    from vllm.model_executor.model_loader.reload import layerwise

    if not callable(getattr(layerwise, "_place_kernel_tensors", None)) or not hasattr(
        layerwise, "LOADING_LAYERS"
    ):
        raise RuntimeError("MiniMax checkpoint transfer requires Core layerwise recovery")
    hook = getattr(model, "_hcu_ple_weight_update", None)
    if isinstance(hook, _CheckpointTransfer) and hook.model() is model:
        return
    if hook is not None:
        raise RuntimeError("MiniMax weight update hook already has another owner")
    model._hcu_ple_weight_update = _CheckpointTransfer(model)


def _validate_expert_shards(keys, num_experts):
    # Core can finalize a short layer to allow for padding. TP8 has every
    # expert locally and requires one weight and one scale for each projection.
    missing = {
        (expert, name, shard)
        for expert in range(num_experts)
        for name in _EXPERT_PARAMS
        for shard in (("w1", "w3") if name.startswith("w13_") else ("w2",))
    }
    for key in keys:
        if key not in missing:
            raise RuntimeError(f"MiniMax M2.5 duplicate or invalid expert shard {key}")
        missing.remove(key)
    if missing:
        raise RuntimeError(f"MiniMax M2.5 missing expert shard {min(missing)}")


def _field(value, name):
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _is_hcu_gfx938():
    from vllm.platforms import current_platform

    if current_platform.device_name != "hcu" or torch.version.hip is None:
        return False
    if not torch.cuda.is_available():
        return False
    return (
        torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":", 1)[0]
        == "gfx938"
    )


def _offloads_expert_weights(offload):
    backend = offload.offload_backend
    if backend == "auto":
        backend = "prefetch" if offload.prefetch.offload_group_size else "uva"
    if backend == "prefetch" and offload.prefetch.offload_group_size:
        selectors = offload.prefetch.offload_params
    elif backend == "uva" and offload.uva.cpu_offload_gb:
        selectors = offload.uva.cpu_offload_params
    else:
        return False
    # MiniMax uses block_sparse_moe in named_parameters(), but passes
    # "mlp" as the logical prefix. Match complete path components as Core does.
    return not selectors or any(
        f".{selector}." in f".{prefix}.experts.routed_experts.{name}."
        for selector in selectors
        for prefix in ("block_sparse_moe", "mlp")
        for name in _EXPERT_PARAMS
    )


def _require_aiter_experts():
    if adapter_module("kill_switch").op_disabled("vllm_aiter_fp8_moe"):
        raise ValueError("MiniMax M2.5 channel FP8 AITER operator is disabled")
    context = get_current_vllm_config_or_none()
    transfer = getattr(context, "weight_transfer_config", None)
    backend = _field(transfer, "backend")
    if backend in ("sharded_rdt", "sparse_nccl"):
        # RDT scatters directly and sparse NCCL patches checkpoint coordinates
        # in place. Both bypass repacking shuffled expert weights and scales.
        raise ValueError(
            f"MiniMax M2.5 channel FP8 AITER does not support {backend}. "
            "Use a full checkpoint reload with expert weights and scales."
        )
    offload = getattr(context, "offload_config", None)
    if offload is not None and _offloads_expert_weights(offload):
        raise ValueError("MiniMax M2.5 AITER requires resident expert weights and scales")


def _is_channel_fp8_scheme(scheme, quant_format):
    if scheme is None:
        return False
    weights = _field(scheme, "weights")
    inputs = _field(scheme, "input_activations")
    return (
        (_field(scheme, "format") or quant_format) == "float-quantized"
        and _field(scheme, "output_activations") is None
        and all(
            _field(value, name) == expected
            for value, fields in (
                (
                    weights,
                    {
                        "type": "float",
                        "num_bits": 8,
                        "strategy": "channel",
                        "dynamic": False,
                        "symmetric": True,
                    },
                ),
                (
                    inputs,
                    {
                        "type": "float",
                        "num_bits": 8,
                        "strategy": "token",
                        "dynamic": True,
                        "symmetric": True,
                    },
                ),
            )
            for name, expected in fields.items()
        )
        and all(
            _field(value, name) is None
            for value in (weights, inputs)
            for name in ("block_structure", "group_size", "actorder")
        )
    )


def _expert_schemes(config, layer, prefix):
    config._add_fused_moe_to_target_scheme_map()
    return [
        config.get_scheme_dict(layer, f"{prefix}.{expert}.{projection}")
        for expert in range(layer.moe_config.num_logical_experts)
        for projection in (
            layer.ckpt_gate_proj_name,
            layer.ckpt_up_proj_name,
            layer.ckpt_down_proj_name,
        )
    ]


def _validate_moe(moe):
    parallel = moe.moe_parallel_config
    if not (
        moe.moe_backend == "aiter"
        and moe.in_dtype == torch.bfloat16
        and moe.activation == MoEActivation.SILU
        and parallel.tp_size == 8
        and parallel.dp_size == 1
        and not parallel.use_ep
        and parallel.pcp_size == 1
        and parallel.sp_size == 1
        and not parallel.enable_eplb
        and moe.num_logical_experts == 256
        and moe.hidden_dim == 3072
        and moe.intermediate_size_per_partition == 192
        and moe.experts_per_token == 8
        and not moe.has_bias
        and not moe.is_lora_enabled
    ):
        raise ValueError(
            "MiniMax M2.5 channel FP8 requires ordinary TP8, H3072/I192/E256/top8, "
            "BF16 gated SiLU"
        )


def _problem(moe, tokens):
    return common.Problem(
        tokens,
        moe.num_logical_experts,
        2 * moe.intermediate_size_per_partition,
        moe.hidden_dim,
        moe.hidden_dim,
        moe.experts_per_token,
        torch.bfloat16,
        architecture="gfx938",
    )


class MiniMaxM2ChannelExperts(AiterFp8ChannelExperts):
    @staticmethod
    def _supports_current_device():
        return _is_hcu_gfx938()

    @staticmethod
    def _supports_parallel_config(parallel):
        return parallel.tp_size == 8 and parallel.dp_size == 1 and not parallel.use_ep and parallel.pcp_size == 1

    def __init__(self, moe_config, quant_config):
        _validate_moe(moe_config)
        super().__init__(moe_config, quant_config)
        self.prepared = None
        self.prepared_config = None

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        if (
            activation != MoEActivation.SILU
            or global_num_experts != 256
            or expert_map is not None
            or a1q_scale is not None
            or a2_scale is not None
            or expert_tokens_meta is not None
            or apply_router_weight_on_input
        ):
            raise ValueError("MiniMax M2.5 AITER input/routing mode is unsupported")
        if self.prepared is None:
            raise RuntimeError("MiniMax M2.5 AITER weights are not prepared")
        self.prepared.validate_bindings(
            (w1, w2, self.quant_config.w1_scale, self.quant_config.w2_scale)
        )
        tokens = hidden_states.shape[0]
        if tokens == 0:
            return
        if self.prepared_config is None:
            raise RuntimeError("MiniMax M2.5 AITER config is not prepared")
        # Packing uses M=1. Other token counts can select different tiles.
        # common.run checks layout_key before dispatch and never repacks.
        config = self.prepared_config
        if tokens != config.problem.tokens:
            config = common.shared_config(
                _problem(self.moe_config, tokens), use_shuffle=True, solution_type=None
            )
        common.run(hidden_states, topk_weights, topk_ids, self.prepared, config, output=output)


class MiniMaxM2ChannelMethod(CompressedTensorsW8A8Fp8MoEMethod):
    def __init__(self, weight_quant, input_quant, moe):
        _validate_moe(moe)
        _require_aiter_experts()
        try:
            require_update_preflight()
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(
                "MiniMax M2.5 AITER requires OpenDAS Core weight update preflight"
            ) from exc
        config = get_current_vllm_config_or_none()
        transfer = getattr(config, "weight_transfer_config", None)
        if getattr(transfer, "backend", None) in ("nccl", "ipc"):
            from hcu_adapter.bridges.vllm_model_load import require_post_model_load

            require_post_model_load(config)
        CompressedTensorsMoEMethod.__init__(self, moe)
        self.weight_quant = weight_quant
        self.input_quant = input_quant
        self.weight_block_size = None
        self.block_quant = self.static_input_scales = False
        self.fp8_backend = Fp8MoeBackend.AITER
        self.experts_cls = MiniMaxM2ChannelExperts
        self.prepared = None

    def create_weights(self, layer, *args, **kwargs):
        config = get_current_vllm_config_or_none()
        load_format = getattr(getattr(config, "load_config", None), "load_format", None)
        # Core saves live (possibly shuffled) parameters without a layout tag
        # and accepts partial tensors on restore. Shape cannot prove either
        # canonical order or complete expert coverage.
        if load_format in ("sharded_state", "runai_streamer_sharded"):
            raise ValueError(
                "MiniMax M2.5 Channel-FP8 AITER cannot load sharded_state "
                "without expert layout and completeness metadata. "
                "Load the original checkpoint with --load-format auto."
            )
        super().create_weights(layer, *args, **kwargs)
        _guard_empty_reload(layer)
        self._direct_load = load_format == "dummy"
        if not self._direct_load:
            for name in _EXPERT_PARAMS:
                param = getattr(layer, name)
                param._minimax_loader = param.weight_loader
                param.weight_loader = _load_initial_shard

    def validate_weight_update(self, layer, *, operation):
        if operation == "kernel_reload":
            raise RuntimeError(
                "MiniMax M2.5 AITER requires checkpoint reload to rebind prepared weights"
            )
        if operation == "checkpoint_reload" and layer not in _RELOAD_LAYERS.get():
            raise RuntimeError(
                "MiniMax M2.5 checkpoint reload requires the guarded Adapter Worker. "
                "Reload the full model instead."
            )
        return super().validate_weight_update(layer, operation=operation)

    def process_weights_after_loading(self, layer):
        _require_aiter_experts()
        if not _is_hcu_gfx938():
            raise ValueError("MiniMax M2.5 AITER requires genuine gfx938 HCU")
        if (
            layer.apply_router_weight_on_input
            or layer.expert_map is not None
            or getattr(layer, "swiglu_limit", None) not in (None, 0.0)
            or getattr(layer, "swiglu_alpha", None) not in (None, 1.0)
            or getattr(layer, "swiglu_beta", None) not in (None, 0.0)
        ):
            raise ValueError("MiniMax M2.5 AITER does not admit custom SwiGLU")
        tensors = (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        )
        if self.prepared is None or not self.prepared.is_current(tensors):
            from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

            info = get_layerwise_info(layer)
            owners = tensors
            if info.kernel_tensors is not None:
                keys = (
                    (bound.arguments.get("expert_id"), name, bound.arguments.get("shard_id"))
                    for name, bound in info.loaded_weights if name in _EXPERT_PARAMS
                )
                _validate_expert_shards(keys, self.moe.num_logical_experts)
                # Dummy construction can leave Core's unwrapped loader in
                # the meta snapshot. Check all buffered inputs before packing.
                for name, bound in info.loaded_weights:
                    if name in _EXPERT_PARAMS:
                        _validate_projection(
                            getattr(layer, name), bound.arguments["loaded_weight"],
                            bound.arguments["shard_id"],
                        )
                owners = tuple(info.kernel_tensors[0][name] for name in _EXPERT_PARAMS)
            elif not getattr(self, "_direct_load", False):
                keys = (
                    (expert, name, shard)
                    for name, param in zip(_EXPERT_PARAMS, tensors)
                    for expert, shard in getattr(param, "_minimax_shards", ())
                )
                _validate_expert_shards(keys, self.moe.num_logical_experts)
            selected = common.shared_config(
                _problem(self.moe, 1), use_shuffle=True, solution_type=None
            )
            packed = common.prepare_weights(*tensors, selected)
            self.moe_kernel = None
            self.prepared = packed.copy_into(owners)
            self.prepared_config = selected
            for param in owners:
                # Future reloads use Core's separate pre-packing meta snapshot.
                param.weight_loader = _reject_packed_shard
                for attr in ("_minimax_shards", "_minimax_loader"):
                    if hasattr(param, attr):
                        delattr(param, attr)
            if info.kernel_tensors is not None:
                for name, parameter in zip(_EXPERT_PARAMS, owners):
                    layer.register_parameter(name, parameter)
        elif self.moe_kernel is not None:
            return

        # Packing is in-place. Retry a failed kernel build without shuffling
        # the already packed parameters a second time.
        quant_config = self.get_fused_moe_quant_config(layer)
        kernel = make_fp8_moe_kernel(
            quant_config,
            self.moe,
            self.experts_cls,
            self.fp8_backend,
            routing_tables=layer._expert_routing_tables(),
        )
        kernel.fused_experts.prepared = self.prepared
        kernel.fused_experts.prepared_config = self.prepared_config
        self.moe_quant_config = quant_config
        self.moe_kernel = kernel


class MiniMaxM2ChannelConfig(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return NAME

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        # This hook runs before the parallel and MoE backend configuration
        # is available. Keep automatic and ordinary CT selection with Core.
        if (
            _field(hf_config, "model_type") != "minimax_m2"
            or user_quant not in ("slimquant_marlin", NAME)
            or not isinstance(hf_quant_cfg, dict)
            or hf_quant_cfg.get("quant_method") != "compressed-tensors"
        ):
            return None
        groups = hf_quant_cfg.get("config_groups")
        if not isinstance(groups, dict):
            return None
        if any(
            _is_channel_fp8_scheme(group, hf_quant_cfg.get("format"))
            for group in groups.values()
        ) and _is_hcu_gfx938():
            return NAME
        return None

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        schemes = _expert_schemes(self, layer, prefix)
        if not schemes or all(s is None for s in schemes):
            return super().get_quant_method(layer, prefix)
        if any(s != schemes[0] for s in schemes[1:]):
            raise ValueError("MiniMax M2.5 FP8 requires identical expert schemes")
        scheme = schemes[0]
        if not _is_channel_fp8_scheme(scheme, self.quant_format):
            return super().get_quant_method(layer, prefix)
        weights = _field(scheme, "weights")
        inputs = _field(scheme, "input_activations")
        return MiniMaxM2ChannelMethod(weights, inputs, layer.moe_config)
