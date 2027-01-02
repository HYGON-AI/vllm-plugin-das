# SPDX-License-Identifier: Apache-2.0
"""Adapt channel INT8 checkpoint rows to Core's replicated BF16 projections."""
from collections.abc import Callable, Iterable, Iterator

import torch

from .channel_projections import dequantize_channel_rows
from .ct_w4a8_schema import has_channel_w4a8_group, schema_matches


class _Pairs:
    """Pending pairs in one checkpoint namespace."""

    def __init__(self):
        self.pending: dict[str, torch.Tensor] = {}
        self.native_scales: set[str] = set()
        self.seen: set[str] = set()

    def validate(self):
        if self.pending:
            raise ValueError(f"unpaired INT8 indexer tensors: {sorted(self.pending)}")


def bf16_indexer_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    selected: Callable[[str], bool] | None = None,
    model=None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Join before remapping. Core's second pass uses its own namespace."""
    update = getattr(model, "_hcu_indexer_update", None)
    return _join(weights, selected, update.source if update is not None else None)


def indexer_plan_input(model, name, tensor, mapper=None):
    """Let Core credit a shared weights_proj write to its own parameter."""
    if not name.endswith(".indexer.weights_proj.weight") or not tensor.is_meta:
        return tensor
    if mapper is not None:
        mapped = mapper.apply_list([name])
        if len(mapped) != 1:
            return tensor
        name = mapped[0]
    try:
        indexer = model.get_submodule(name.removesuffix(".weights_proj.weight"))
        wk, proj = indexer.wk.weight, indexer.weights_proj.weight
    except AttributeError:  # e.g. a layer on a different pipeline stage
        return tensor
    # Core 0.36 attributes direct writes to the first name in each storage.
    # A non-view operation on the zero-data planning trace selects the
    # standard load_weights fallback without cloning any received tensor.
    if (isinstance(wk, torch.Tensor) and isinstance(proj, torch.Tensor)
            and wk.untyped_storage() is proj.untyped_storage()):
        return tensor.clone()
    return tensor


def _join(weights, selected, update, model=None):
    """Only the root reader can claim gates. Model-specific WK readers cannot."""
    state = update if update is not None else _Pairs()
    pending, native_scales = state.pending, state.native_scales
    for name, tensor in weights:
        gate = model is not None and name.endswith(
            (".shared_expert_gate.weight", ".shared_expert_gate.weight_scale")
        )
        if not gate and not name.endswith((".indexer.wk.weight_scale", ".indexer.wk.weight")):
            if model is not None and tensor.is_meta:
                mapper = getattr(model, "hf_to_vllm_mapper", None)
                tensor = indexer_plan_input(model, name, tensor, mapper)
            yield name, tensor
            continue
        scale = name.endswith("_scale")
        key = name.removesuffix("_scale")
        if selected is not None and not selected(key.removesuffix(".weight")):
            yield name, tensor
            continue
        other = key if scale else key + "_scale"
        if name in state.seen:
            raise ValueError(f"duplicate indexer tensor {name}")
        state.seen.add(name)
        if name in native_scales:
            native_scales.remove(name)
            yield name, tensor
            continue
        if not scale and tensor.dtype != torch.int8:
            # A native FP8 scale can arrive first. Otherwise remember only
            # its name, since BF16 weights can also arrive without scales.
            if other in pending:
                yield other, pending.pop(other)
            else:
                native_scales.add(other)
            yield name, tensor
            continue
        if other not in pending:
            # NCCL/IPC receive buffers can be recycled before the next call.
            pending[name] = tensor.detach().clone() if update is not None else tensor
            continue
        partner = pending.pop(other)
        matrix, factors = (partner, tensor) if scale else (tensor, partner)
        if (matrix.ndim != 2 or not factors.is_floating_point()
                or (gate and (matrix.shape[0] != 1 or factors.dtype not in
                              (torch.bfloat16, torch.float16, torch.float32)))
                or factors.shape != (matrix.shape[0], 1)):
            raise ValueError(f"expected a per-output-channel scale for {key}")
        # The upstream post-load hook fuses wk with its BF16 weights_proj.
        yield key, dequantize_channel_rows(matrix, factors, torch.bfloat16)
    if update is None:
        state.validate()


def _channel_w8a8(scheme, default_format):
    return (isinstance(scheme, dict)
            and (scheme.get("format") or default_format) == "int-quantized"
            and not scheme.get("output_activations")
            and schema_matches(scheme.get("weights"), scheme.get("input_activations"), weight_bits=8))


def _wk_path(name):
    # Core accepts all three checkpoint roots. MTP inserts mtp_block only
    # when looking up the runtime module, not in the CT checkpoint rule.
    return (name.removeprefix("model.").removeprefix("language_model.")
            .replace(".mtp_block.self_attn.", ".self_attn.", 1))


def _indexer_selector(model, cfg):
    slim = cfg.get("quant_method") == "slimquant_w4a8"
    packed = not slim and (cfg.get("format") == "pack-quantized" or has_channel_w4a8_group(cfg))
    text = getattr(model, "language_model", None)
    quant = getattr(text, "quant_config", None) or getattr(model, "quant_config", None)
    mapper = getattr(model, "hf_to_vllm_mapper", None) if text is not None else None
    resolve = getattr(quant, "get_scheme_dict", None)
    if slim and not callable(getattr(quant, "is_quantized_linear", None)):
        return None
    if not packed and not callable(resolve):
        return None
    local = {
        _wk_path(name): layer for name, layer in model.named_modules()
        if name.endswith(".indexer.wk")
        and getattr(layer, "weight_scale", None) is None
        and getattr(layer, "weight_scale_inv", None) is None
        and getattr(getattr(layer, "weight", None), "dtype", None) == torch.bfloat16
    }
    if not local:
        return None
    unused = getattr(model, "is_unused_checkpoint_weight", None)

    def selected(name):
        # Core may have filtered the other half of a target-only pair out
        # with its safetensors shard. Leave such keys for the native loader.
        if callable(unused) and unused(name + ".weight"):
            return False
        # The multimodal owner receives checkpoint keys. Core already mapped
        # CT targets and ignores into the child namespace. Map for lookup
        # only, leaving the stream for AutoWeightsLoader to transform once.
        if mapper is not None:
            mapped = mapper.apply_list([name])
            if len(mapped) != 1:
                return False
            name = mapped[0]
        wk = local.get(_wk_path(name))
        if wk is None:
            return False
        # SlimQuant inherits CT's Linear rule but may limit dense INT8 to
        # an explicit subset. Keep the checkpoint policy even when Core's
        # bf16_linear rebuilt wk without its original INT8 method.
        if slim and not quant.is_quantized_linear(name):
            return False
        scheme = resolve(wk, name) if callable(resolve) else None
        if scheme is not None or not packed:
            return _channel_w8a8(scheme, cfg.get("format"))
        # Legacy packed readers can lack a WK rule or a CT resolver. Keep
        # their per-row pairs, but never interpret an explicit ignore as INT8.
        from vllm.model_executor.layers.quantization.compressed_tensors.utils import should_ignore_layer

        return not should_ignore_layer(name, getattr(quant, "ignore", cfg.get("ignore", ())),
                                       getattr(quant, "packed_modules_mapping", {}))

    return selected


def _dense_gate_names(model, cfg):
    """A CT ignore selects dense execution, but the file can still store INT8.

    Use the linear's checkpoint prefix (including the draft namespace), not
    its module-tree name. Never take scales away from a native quantized gate.
    """
    groups = cfg.get("config_groups")
    if (cfg.get("quant_method") != "compressed-tensors" or not isinstance(groups, dict)
            or not any(_channel_w8a8(g, cfg.get("format")) for g in groups.values())):
        return set()
    from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.compressed_tensors.utils import find_matched_target

    unused = getattr(model, "is_unused_checkpoint_weight", None)
    rules = {target: group for group in groups.values() for target in group.get("targets", ())}
    names = set()
    for name, layer in model.named_modules():
        if not name.endswith(".shared_expert_gate") or not isinstance(layer, ReplicatedLinear):
            continue
        prefix = layer.prefix
        if (not prefix.endswith(".shared_expert_gate")
                or not isinstance(layer.quant_method, UnquantizedLinearMethod)
                or getattr(layer, "weight_scale", None) is not None
                or getattr(layer, "weight_scale_inv", None) is not None
                or layer.weight.dtype != torch.bfloat16 or layer.weight.ndim != 2
                or layer.weight.shape[0] != 1
                or (callable(unused) and unused(prefix + ".weight"))):
            continue
        target = find_matched_target(prefix, layer, rules)
        if _channel_w8a8(rules.get(target), cfg.get("format")):
            names.add(prefix)
    return names


def _selection(model):
    # A BF16-only WK parameter cannot consume a separate INT8 row scale.
    # This is checkpoint decoding via torch, independent of kernel selection.
    # Match Core's get_quant_config. An explicit empty declaration also wins.
    hf = getattr(model, "config", None)
    cfg = getattr(hf, "quantization_config", None)
    if cfg is None:
        cfg = getattr(getattr(hf, "text_config", None), "quantization_config", None)
    if cfg is None:
        cfg = getattr(hf, "compression_config", None)
    if cfg is None:
        # A multimodal draft can expose only the text config on model.config.
        host = getattr(getattr(model, "vllm_config", None), "model_config", None)
        root = getattr(host, "hf_config", None)
        cfg = getattr(root, "quantization_config", None)
        if cfg is None:
            cfg = getattr(root, "compression_config", None)
    if isinstance(cfg, dict) and cfg.get("quant_method") in ("compressed-tensors", "slimquant_w4a8"):
        wk = _indexer_selector(model, cfg)
        gates = _dense_gate_names(model, cfg)
        if not gates and wk is None:
            return None
        return lambda name: name in gates or (
            name.endswith(".indexer.wk") and wk is not None and wk(name)
        )
    return None


class _IndexerUpdate:
    def __init__(self, model):
        self.selected = _selection(model)
        self.source = _Pairs()
        self.core = _Pairs()


def with_indexer_updates(owner):
    """Join the Adapter Worker's existing model-local weight update lifecycle."""
    previous = getattr(owner, "_hcu_ple_weight_update", None)
    if getattr(previous, "_hcu_indexer_int8", False):
        return owner

    def weight_update(self, action):
        if action in ("end", "abort"):
            vars(self).pop("_hcu_indexer_update", None)
        if previous is not None:
            previous(self, action)
        if action == "start":
            if "_hcu_indexer_update" in vars(self):
                raise RuntimeError("INT8 indexer weight update already active")
            self._hcu_indexer_update = _IndexerUpdate(self)
        elif action == "validate":
            update = getattr(self, "_hcu_indexer_update", None)
            if update is not None:
                update.source.validate()
                update.core.validate()

    weight_update._hcu_indexer_int8 = True
    owner._hcu_ple_weight_update = weight_update
    return owner


def _bind_core_loader(owner):
    """Keep the Core loader and post-load fusion for CT DSA checkpoints."""
    from functools import wraps

    original = owner.load_weights
    if getattr(original, "_hcu_indexer_int8", False):
        return

    @wraps(original)
    def load_weights(self, weights):
        update = getattr(self, "_hcu_indexer_update", None)
        selected = update.selected if update is not None else _selection(self)
        if selected is not None:
            weights = _join(weights, selected, update.core if update is not None else None, self)
        return original(self, weights)

    load_weights._hcu_indexer_int8 = True
    owner.load_weights = load_weights
    with_indexer_updates(owner)


def _bind_model_factory(module):
    """Inspect the constructed root before Core splits the checkpoint by child."""
    from functools import wraps

    loader = module.BaseModelLoader
    original = loader.create_model
    if getattr(original, "_hcu_indexer_int8", False):
        return

    @wraps(original)
    def create_model(self, *args, **kwargs):
        model = original(self, *args, **kwargs)
        # Existing readers that pair before their own remap (e.g. GLM Loop)
        # already own the update lifecycle. Never pair the same stream twice.
        if (callable(getattr(model, "load_weights", None))
                and not getattr(getattr(model, "_hcu_ple_weight_update", None), "_hcu_indexer_int8", False)
                and _selection(model) is not None):
            _bind_core_loader(type(model))
        return model

    create_model._hcu_indexer_int8 = True
    loader.create_model = create_model


def install():
    from hcu_adapter.infra import post_import

    post_import.on_module_loaded("vllm.model_executor.model_loader.base_loader", _bind_model_factory)
