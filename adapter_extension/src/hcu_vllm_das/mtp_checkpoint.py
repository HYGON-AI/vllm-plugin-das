# SPDX-License-Identifier: Apache-2.0
"""Use Core checkpoint mappings for draft shard selection and layer coverage."""

from functools import wraps

from hcu_adapter.infra import hcu_env, post_import


def _deepseek_candidate(self, name):
    # V2 selects the draft class separately but uses the target for layer numbering.
    spec = getattr(getattr(self, "vllm_config", None), "speculative_config", None)
    model = getattr(spec, "draft_model_config", None)
    hf = self.config if model is None else getattr(model, "hf_config", None)
    return (getattr(hf, "architectures", None) == ["DeepSeekMTPModel"]
            and "embed_tokens" not in name)


def _matches_draft_range(self):
    config = getattr(self, "config", None)
    model = getattr(self, "model", None)
    start = getattr(config, "num_hidden_layers", None)
    count = getattr(config, "num_nextn_predict_layers", None)
    return (type(start) is int and start > 0 and type(count) is int and count > 0
            and start == getattr(model, "mtp_start_layer_idx", None)
            and count == getattr(model, "num_mtp_layers", None))


def _hy_candidate(self, name):
    # HYV3MTP.load_weights maps these before it checks the layer number.
    return name not in ("model.embed_tokens.weight", "lm_head.weight") and _matches_draft_range(self)


def _v4_candidate(self, name):
    # Core rewrites mtp.<index>.* inside load_weights. Keep these shards
    # intact and delegate absolute layer coordinates to Core's classifier.
    return "mtp." not in name and _matches_draft_range(self)


def bind_v4_filter(module, draft):
    _install_filter(module, draft, _v4_candidate)


def _enabled():
    from vllm.platforms import current_platform

    return (hcu_env.vllm_custom_ops_allowed() and current_platform.is_rocm()
            and current_platform.device_name == "hcu")


def _can_bind(draft):
    return isinstance(draft, type) and _enabled()


def _bind_ct_exclusions(module):
    """Let Core translate CT exclusions using the same offsets as the loader."""
    attrs = getattr(module, "_MTP_QUANT_EXCLUSION_ATTRS", None)
    if (not isinstance(attrs, tuple) or "ignore" in attrs or not _enabled()
            or not callable(getattr(module, "_remap_mtp_quant_exclusions", None))):
        return
    from hcu_adapter.infra import registry

    # Append last to preserve Core's precedence. Its mapper copies the draft
    # config before adding aliases, leaving the backbone and scale checks intact.
    registry.replace(module, "_MTP_QUANT_EXCLUSION_ATTRS", (*attrs, "ignore"),
                     namespace="hcu_mtp_ct_exclusions", expected=attrs)


def _install_filter(module, draft, candidate):
    spec_layer = getattr(module, "get_spec_layer_idx_from_weight_name", None)
    if (not _can_bind(draft) or hasattr(draft, "is_unused_checkpoint_weight")
            or not callable(spec_layer)):
        return

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        if type(self) is not draft or not hcu_env.vllm_custom_ops_allowed():
            return False
        return candidate(self, name) and spec_layer(self.config, name) is None

    draft.is_unused_checkpoint_weight = is_unused_checkpoint_weight


def _bind(module):
    _install_filter(module, getattr(module, "DeepSeekMTP", None), _deepseek_candidate)


def _bind_hy(module):
    _install_filter(module, getattr(module, "HYV3MTP", None), _hy_candidate)


def _bind_minimax(module):
    draft = getattr(module, "MiniMaxM3MTP", None)
    load = getattr(draft, "load_weights", None)
    if (not _can_bind(draft) or not callable(load)
            or not callable(getattr(draft, "_map_checkpoint_name", None))
            or not callable(getattr(module, "weight_update_active", None))
            or getattr(load, "_hcu_checked_draft", False)):
        return

    def enabled(self):
        return type(self) is draft and hcu_env.vllm_custom_ops_allowed()

    def is_unused_checkpoint_weight(self, name):
        return enabled(self) and self._map_checkpoint_name(name) is None

    @wraps(load)
    def load_weights(self, weights):
        loaded = load(self, weights)
        # Core's quantized loader can accept just the shared embedding and head.
        # Check its actual receipt, once per full load, never a partial update.
        if enabled(self) and not module.weight_update_active():
            seen = {key.split(".", 3)[2] for key in loaded if key.startswith("model.layers.")}
            missing = self.model.layers.keys() - seen
            if missing:
                raise ValueError(
                    f"MTP checkpoint has no weights for draft layers {sorted(missing)}. "
                    "Use a compatible draft checkpoint or disable speculative decoding."
                )
        return loaded

    if not hasattr(draft, "is_unused_checkpoint_weight"):
        draft.is_unused_checkpoint_weight = is_unused_checkpoint_weight
    load_weights._hcu_checked_draft = True
    draft.load_weights = load_weights


def install():
    if hcu_env.vllm_custom_ops_allowed():
        post_import.on_module_loaded("vllm.model_executor.models.deepseek_mtp", _bind)
        post_import.on_module_loaded("vllm.model_executor.models.hy_v3_mtp", _bind_hy)
        post_import.on_module_loaded("vllm.models.hy_v4.nvidia.mtp", _bind_ct_exclusions)
        post_import.on_module_loaded("vllm.models.minimax_m3.amd.mtp", _bind_minimax)
