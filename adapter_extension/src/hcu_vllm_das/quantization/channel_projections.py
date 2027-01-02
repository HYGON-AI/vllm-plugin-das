# SPDX-License-Identifier: Apache-2.0
"""Load per-channel projections consumed as dense weights."""
from __future__ import annotations

import re

import torch


# Match raw names before the target and draft apply their different Core mappers.
# Neither grouped wo_a nor the vocabulary heads go through CT Linear.apply.
_TARGET = re.compile(r"(?:layers\.\d+\.attn\.wo_a|head)")
_DRAFT = re.compile(r"mtp\.\d+\.(?:attn\.wo_a|markov_head\.head)")


def _dense_weight(name, weight, scale, dtype, storage):
    if (weight.ndim != 2 or weight.dtype != storage
            or scale.dtype != torch.float32
            or scale.shape not in ((weight.shape[0],), (weight.shape[0], 1))):
        raise ValueError(f"{name}: expected {storage} [N,K] and one FP32 scale per row")
    return dequantize_channel_rows(weight, scale, dtype)


def dequantize_channel_rows(weight: torch.Tensor, scale: torch.Tensor,
                            dtype: torch.dtype) -> torch.Tensor:
    """Convert a validated FP8 or INT8 matrix with one scale per output row."""
    # Stage the cast and apply the scale in the same bounded FP32 buffer.
    # Both inputs write to scratch, so Core's load planner routes both through
    # load_weights instead of losing the scale behind a fused expression.
    output = torch.empty_like(weight, dtype=dtype)
    scale = scale.view(-1, 1).to(device=weight.device, dtype=torch.float32)
    chunk_rows = 4096
    scratch = torch.empty(
        (min(weight.shape[0], chunk_rows), weight.shape[1]),
        device=weight.device, dtype=torch.float32,
    )
    for start in range(0, weight.shape[0], chunk_rows):
        stop = min(start + chunk_rows, weight.shape[0])
        rows = slice(start, stop)
        block = scratch[:stop - start]
        block.copy_(weight[rows])
        block.mul_(scale[rows])
        output[rows].copy_(block)
    return output


class _Pairs:
    def __init__(self):
        self.pending = {}
        self.seen = set()

    def validate(self):
        if self.pending:
            raise ValueError(f"Incomplete channel projection pair: {sorted(self.pending)}")


class _ProjectionUpdate:
    """Keep receive state on the selected model for one Worker update."""

    def __init__(self, model):
        self.state = None
        self.previous = getattr(model, "_hcu_ple_weight_update", None)
        model._hcu_ple_weight_update = self.update

    def update(self, action):
        if action in ("end", "abort"):
            self.state = None
        if self.previous is not None:
            self.previous(action)
        if action == "start":
            if self.state is not None:
                raise RuntimeError("Channel projection update already active")
            self.state = _Pairs()
        elif action == "validate" and self.state is not None:
            self.state.validate()


class ChannelProjections(_ProjectionUpdate):
    def __init__(self, model, *, draft, dtype):
        super().__init__(model)
        self.draft = draft
        self.dtype = dtype

    def __call__(self, weights):
        return dense_channel_projections(
            weights, draft=self.draft, dtype=self.dtype, update=self.state
        )


def dense_channel_projections(weights, *, draft, dtype, update=None):
    """Pair raw names before Core maps them. Offline iterators are self-contained."""
    owns = _DRAFT.fullmatch if draft else _TARGET.fullmatch

    def resolve(name):
        base, _, leaf = name.rpartition(".")
        if leaf not in ("weight", "weight_scale_inv", "weight_scale", "scale") or not owns(base):
            return None
        # Core maps all draft Markov head aliases to one parameter.
        destination = "markov_head.head" if base.endswith(".markov_head.head") else base
        return base, destination, leaf == "weight"

    return _paired_rows(weights, resolve, dtype, torch.float8_e4m3fn, update)


def _paired_rows(weights, resolve, dtype, storage, update=None):
    """Pair in the checkpoint namespace and count writes in the destination namespace."""
    state = _Pairs() if update is None else update
    pending, seen = state.pending, state.seen
    received = set()
    for name, tensor in weights:
        hit = resolve(name)
        if hit is None:
            yield name, tensor
            continue
        base, destination, is_weight = hit
        if destination in seen or (base in pending and pending[base][0] == is_weight):
            raise ValueError(f"{base}: duplicate projection or scale")
        if is_weight and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32):
            if base in pending:
                raise ValueError(f"{base}: unexpected scale for dense weight")
            seen.add(destination)
            yield name, tensor
            continue
        if base not in pending:
            pending[base] = (is_weight, tensor)
            if update is not None:
                received.add(base)
            continue
        _, other = pending.pop(base)
        seen.add(destination)
        weight, scale = (tensor, other) if is_weight else (other, tensor)
        yield base + ".weight", _dense_weight(base, weight, scale, dtype, storage)
        del weight, scale, other
    if update is None:
        state.validate()
    else:
        # Core owns this receive buffer until load_weights returns. Copy only
        # unmatched halves, before the next callback can reuse the buffer.
        for base in received.intersection(pending):
            is_weight, tensor = pending[base]
            pending[base] = (is_weight, tensor.detach().clone())


def _latent_targets(quant, context):
    """Only pair SlimQuant INT8 where the active Core runner reads BF16 directly."""
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.models.utils import WeightsMapper

    compilation = getattr(context, "compilation_config", None)
    rename = WeightsMapper(orig_to_new_prefix=quant._source_prefixes)
    targets = {}
    owner = None
    for key in getattr(compilation, "static_all_moe_layers", ()):
        runner = compilation.static_forward_context.get(key)
        experts = getattr(runner, "routed_experts", None)
        if getattr(experts, "quant_config", None) is not quant:
            continue
        update = getattr(runner, "_hcu_projection_update", None)
        if update is not None and update.state is not None:
            # Unpacked transfer can call load_weights once per tensor.
            return runner, update.targets
        for field in ("routed_input_transform", "routed_output_transform"):
            transform = getattr(runner, field, None)
            if not isinstance(transform, torch.nn.Module):
                continue
            for layer in transform.modules():
                if (not isinstance(layer, LinearBase)
                        or not isinstance(layer.quant_method, UnquantizedLinearMethod)
                        or getattr(getattr(layer, "weight", None), "dtype", None) != torch.bfloat16
                        or getattr(layer, "weight_scale", None) is not None
                        or getattr(layer, "weight_scale_inv", None) is not None
                        or not layer.prefix or not quant.is_quantized_linear(layer.prefix)):
                    continue
                if owner is None:
                    owner = runner
                # Core applies its prefix mapper after quantization transforms.
                name = layer.prefix
                aliases = {name}
                prefixes = quant._source_prefixes
                for old, new in prefixes.items():
                    if not new or not name.startswith(new):
                        continue
                    candidate = old + name[len(new):]
                    if rename.apply_list([candidate]) == [name]:
                        aliases.add(candidate)
                for source in aliases:
                    targets[source + ".weight"] = (source, name, True)
                    targets[source + ".weight_scale"] = (source, name, False)
    return owner, targets


def latent_projection_transform(quant, context):
    owner, targets = _latent_targets(quant, context)
    if not targets:
        return None

    def transform(weights):
        update = getattr(owner, "_hcu_projection_update", None)
        state = update.state if update is not None else None
        if state is not None:
            # The metadata-only load-plan trace has a separate lifetime.
            from itertools import chain

            it = iter(weights)
            first = next(it, None)
            if first is None:
                return
            if first[1].is_meta:
                state = None
            weights = chain((first,), it)
        yield from _paired_rows(weights, targets.get, torch.bfloat16, torch.int8, state)

    return transform


def uses_latent_transfer(context):
    config = context.vllm_config
    if getattr(config, "weight_transfer_config", None) is None:
        return False
    from ..slimquant import SlimQuantConfig

    quant = getattr(config, "quant_config", None)
    return isinstance(quant, SlimQuantConfig) and _latent_targets(quant, config)[0] is not None


def bind_latent_transfer(context):
    """Share only between deliveries of the same Worker's selected model."""
    config = context.vllm_config
    owner, targets = _latent_targets(config.quant_config, config)
    if owner is not None and not hasattr(owner, "_hcu_projection_update"):
        model = context.worker.model_runner.get_model()
        update = _ProjectionUpdate(model)
        update.targets = targets
        owner._hcu_projection_update = update
