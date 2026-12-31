# SPDX-License-Identifier: Apache-2.0
"""Scope a literal CT subtree exclusion to the module being built."""

import re
from copy import copy


def for_ignored_module(quant, prefix):
    """Keep native leaf matching, regexes and explicit targets authoritative."""
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    if not isinstance(quant, CompressedTensorsConfig) or not prefix or prefix not in quant.ignore:
        return quant
    # With named targets we cannot infer the subtree policy from the
    # class-wide Linear fallback. Never expand a regex or override a leaf.
    if any("." in name or name.startswith("re:") for name in quant.target_scheme_map):
        return quant
    pattern = "re:^" + re.escape(prefix) + r"\."
    if pattern in quant.ignore:
        return quant
    scoped = copy(quant)
    scoped.ignore = [*quant.ignore, pattern]
    return scoped
