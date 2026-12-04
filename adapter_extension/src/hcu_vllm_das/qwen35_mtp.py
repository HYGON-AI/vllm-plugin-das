# SPDX-License-Identifier: Apache-2.0
"""Compatibility for the legacy Qwen3.5 MTP checkpoint loader.

The official main registry now selects vllm.models.qwen3_5. This legacy
compatibility module is deliberately not registered over that implementation.
"""
import copy
from collections.abc import Iterable
import regex as re
import torch
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.model_executor.models.qwen3_5_mtp import (
    Qwen3_5MTP as _UpstreamMTP, Qwen3_5MoeMTP as _UpstreamMoeMTP,
)

_SHARED_GATE = re.compile(r"^mtp\.layers\.\d+\.mlp\.shared_expert_gate\.(weight|weight_scale)$")

def _dequantize_retained_shared_gates(
    weights: Iterable[tuple[str, torch.Tensor]], model: "Qwen3_5MTP"
) -> Iterable[tuple[str, torch.Tensor]]:
    """Pair serialized MTP gate tensors before writing their retained BF16 weights."""
    from compressed_tensors.quantization import (
        QuantizationArgs,
        QuantizationStrategy,
        QuantizationType,
    )

    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsConfig,
    )

    modules = dict(model.named_modules())
    gates: dict[str, tuple[ReplicatedLinear, dict[str, torch.Tensor]]] = {}
    for name, tensor in weights:
        match = _SHARED_GATE.fullmatch(name)
        prefix, _, kind = name.rpartition(".")
        layer = modules.get(prefix.replace("mtp.", "model.", 1)) if match else None
        if not (
            isinstance(layer, ReplicatedLinear)
            and isinstance(layer.quant_method, UnquantizedLinearMethod)
        ):
            yield name, tensor
            continue
        _, pair = gates.setdefault(prefix, (layer, {}))
        if kind in pair:
            raise ValueError(f"Duplicate Qwen3.5 MTP shared-expert gate tensor: {name}")
        pair[kind] = tensor

    prepared: list[tuple[str, torch.Tensor]] = []
    for prefix, (gate, pair) in gates.items():
        parameter = gate.get_parameter("weight")
        weight = pair.get("weight")
        scale = pair.get("weight_scale")
        error = f"Invalid Qwen3.5 MTP shared-expert gate {prefix}: "
        if weight is None:
            raise ValueError(error + "scale has no weight")
        if weight.is_floating_point():
            if scale is not None:
                raise ValueError(
                    error + "a floating weight must not have an INT8 scale"
                )
            prepared.append((prefix + ".weight", weight))
            continue

        quant = model.quant_config
        scheme = None
        quant_format = None
        if isinstance(quant, CompressedTensorsConfig):
            # Some checkpoints list this retained gate in ignore but serialize
            # INT8 anyway. Resolve its declared format without changing runtime
            # quantization or borrowing another projection's scheme.
            quant = copy.deepcopy(quant)
            quant.ignore = []
            scheme = quant.get_scheme_dict(gate, prefix)
            quant_format = (
                (scheme.get("format") or quant.quant_format) if scheme else None
            )
        args = scheme.get("weights") if scheme else None
        if not (
            weight.dtype == torch.int8
            and parameter.dtype == torch.bfloat16
            and isinstance(args, QuantizationArgs)
            and args.type == QuantizationType.INT
            and args.num_bits == 8
            and args.strategy == QuantizationStrategy.CHANNEL
            and args.symmetric
            and not args.dynamic
            and quant_format == "int-quantized"
        ):
            raise ValueError(error + "requires declared symmetric channel INT8 weights")
        if weight.shape != parameter.shape:
            raise ValueError(error + "weight shape differs from the retained parameter")
        if (
            scale is None
            or not scale.is_floating_point()
            or scale.shape != (weight.shape[0], 1)
            or scale.device != weight.device
            or not torch.isfinite(scale).all().item()
            or not (scale > 0).all().item()
        ):
            raise ValueError(
                error + "requires a finite positive floating scale per row"
            )
        restored = (weight.float() * scale.float()).to(parameter.dtype)
        if not torch.isfinite(restored).all().item():
            raise ValueError(error + "dequantized weight is not finite")
        prepared.append((prefix + ".weight", restored))
    yield from prepared


class Qwen3_5MTP(_UpstreamMTP):
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def remap_weight_names(weights):
            for name, weight in weights:
                if self.is_unused_checkpoint_weight(name):
                    continue
                if name.startswith("mtp."):
                    name = name.replace("mtp.", "model.")
                elif "embed_tokens" in name:
                    name = name.replace("language_model.", "")
                yield name, weight

        loader = AutoWeightsLoader(self)
        weights = _dequantize_retained_shared_gates(weights, self)
        return loader.load_weights(remap_weight_names(weights))


class Qwen3_5MoeMTP(_UpstreamMoeMTP):
    load_weights = Qwen3_5MTP.load_weights
