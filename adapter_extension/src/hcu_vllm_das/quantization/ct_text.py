# SPDX-License-Identifier: Apache-2.0
"""Keep text-tower exclusions when CT metadata uses decoder-relative paths."""

from hcu_adapter.infra import hcu_env
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
    _find_first_match,
    _match_fused_layer,
    should_ignore_layer,
)


class TextTowerExclusions:
    _text_layers = None

    def apply_vllm_mapper(self, hf_to_vllm_mapper):
        super().apply_vllm_mapper(hf_to_vllm_mapper)
        # Core maps full checkpoint paths, but cannot apply a weight-name
        # regex to a CT regex. Some checkpoints use model.layers.* in ignore
        # and model.language_model.layers.* in the actual weight names.
        self._text_layers = None
        if not self.ignore or not hcu_env.vllm_custom_ops_allowed():
            return
        prefixes = hf_to_vllm_mapper.orig_to_new_prefix
        tower = prefixes.get("model.language_model.")
        if not tower or "model.layers." in prefixes or "model." in prefixes:
            return

        # A multimodal prefix alone is insufficient: relative names could
        # belong exclusively to MTP. Require the model's own decoder rename.
        if any(pattern.pattern.startswith(r"^model\.layers\.") and replacement
               and replacement.startswith(tower + "layers.")
               for pattern, replacement in hf_to_vllm_mapper.orig_to_new_regex.items()):
            self._text_layers = tower + "layers."

    def get_scheme_dict(self, layer, layer_name=None):
        scheme = super().get_scheme_dict(layer, layer_name)
        prefix = self._text_layers
        if scheme is None or not prefix or not layer_name or not layer_name.startswith(prefix):
            return scheme
        # Only a class fallback may be suppressed. Keep explicit runtime
        # targets, fused rules, and the original names for a shared draft.
        mapping = self.packed_modules_mapping
        # Use CT's two path checks, including multi-component packed
        # suffixes. The third check in find_matched_target is class-only.
        targets = self.target_scheme_map
        if (_find_first_match(layer_name, targets)
                or _match_fused_layer(layer_name, targets, mapping)):
            return scheme
        relative = "model.layers." + layer_name[len(prefix):]
        if should_ignore_layer(relative, self.ignore, mapping):
            return None
        return scheme
