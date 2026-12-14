"""Recognize legacy compressed-tensors FusedMoE checkpoint targets."""

from __future__ import annotations

import functools
from types import ModuleType

from ._common import (
    PatchCompatibilityError,
    load_exact_module,
    require_callable,
    require_class,
    require_exact_signature,
)

TARGET_MODULE = (
    "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors"
)
PATCH_ID = "worker.core_fix.compressed_tensors.moe_target_alias"
TARGET_SYMBOL = (
    f"{TARGET_MODULE}.CompressedTensorsConfig._add_fused_moe_to_target_scheme_map"
)
TARGETS = (TARGET_SYMBOL, f"{TARGET_MODULE}.CompressedTensorsConfig.get_quant_method")
_WRAPPER_MARKER = "_vllm_hcu_legacy_moe_target_alias"


def apply_to_module(module: ModuleType) -> bool:
    compressed = load_exact_module(TARGET_MODULE, module)
    config_class = require_class(
        compressed,
        "CompressedTensorsConfig",
        f"{TARGET_MODULE}.CompressedTensorsConfig",
    )
    original = require_callable(
        config_class, "_add_fused_moe_to_target_scheme_map", TARGET_SYMBOL
    )
    original_get_method = require_callable(config_class, "get_quant_method", TARGETS[1])
    if getattr(original, _WRAPPER_MARKER, False):
        if not getattr(original_get_method, _WRAPPER_MARKER, False):
            raise PatchCompatibilityError(f"stale HCU patch marker for {TARGETS[1]}")
        return False
    require_exact_signature(original, TARGET_SYMBOL, positional=("self",))
    require_exact_signature(
        original_get_method, TARGETS[1], positional=("self", "layer", "prefix")
    )

    @functools.wraps(original)
    def add_moe_targets(self):
        schemes = self.target_scheme_map
        if "RoutedExperts" not in schemes and "FusedMoE" in schemes:
            schemes["RoutedExperts"] = schemes["FusedMoE"]
        return original(self)

    @functools.wraps(original_get_method)
    def get_quant_method(self, layer, prefix):
        add_moe_targets(self)
        return original_get_method(self, layer, prefix)

    setattr(add_moe_targets, _WRAPPER_MARKER, True)
    setattr(get_quant_method, _WRAPPER_MARKER, True)
    config_class._add_fused_moe_to_target_scheme_map = add_moe_targets
    config_class.get_quant_method = get_quant_method
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))


__all__ = ["PATCH_ID", "TARGET_MODULE", "TARGETS", "apply", "apply_to_module"]
