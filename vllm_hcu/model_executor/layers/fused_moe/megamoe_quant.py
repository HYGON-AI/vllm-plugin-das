# SPDX-License-Identifier: Apache-2.0
"""Channel-FP8 admission shared by the HCU MegaMoE backends."""


def channel_fp8_weights(layer, quant_config, moe):
    """Resolve the original expert projections before creating fused weights."""
    from compressed_tensors.quantization import QuantizationStrategy
    from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
        should_ignore_layer,
    )

    quant_config._add_fused_moe_to_target_scheme_map()
    count = getattr(moe, "num_logical_experts", None)
    if count is None:
        count = moe.num_experts
    if count <= 0:
        raise ValueError("HCU MegaMoE requires at least one logical expert")

    # Only class-wide targets with no exclusions are independent of the
    # expert name. For regexes, overrides or unknown mappings consult Core
    # for every logical expert, including experts hosted on another rank.
    targets = getattr(quant_config, "target_scheme_map", None)
    if not quant_config.ignore and targets and set(targets) <= {"Linear", "RoutedExperts"}:
        count = 1

    reference = None
    for expert in range(count):
        for projection in ("gate", "up", "down"):
            name = f"{layer.layer_name}.{expert}.{projection}_proj"
            if quant_config.ignore and should_ignore_layer(
                name, ignore=quant_config.ignore,
                fused_mapping=quant_config.packed_modules_mapping, use_fnmatch=True,
            ):
                raise ValueError(f"HCU MegaMoE cannot run ignored expert projection {name}")
            scheme = quant_config.get_scheme_dict(layer, name)
            if scheme is None or (reference is not None and scheme != reference):
                raise ValueError(f"HCU MegaMoE requires matching quantization at {name}")
            if reference is not None:
                continue
            weight = scheme.get("weights")
            activation = scheme.get("input_activations")
            # Core's dynamic FP8 predicate alone does not establish bit widths.
            if not (
                getattr(weight, "num_bits", None) == 8
                and getattr(activation, "num_bits", None) == 8
                and quant_config._is_fp8_w8a8(weight, activation)
                and weight.strategy == QuantizationStrategy.CHANNEL
                and activation.strategy == QuantizationStrategy.TOKEN
                and weight.symmetric and not weight.dynamic
                and activation.symmetric and activation.dynamic
            ):
                raise ValueError(
                    f"HCU MegaMoE requires symmetric Channel-FP8/dynamic-token FP8 at {name}"
                )
            reference = scheme
    return reference["weights"]
