# SPDX-License-Identifier: Apache-2.0
"""Let Core skip target-only shards while retaining each draft's shared weights."""

from hcu_adapter.infra import hcu_env, post_import


def _deepseek_candidate(self, name):
    # V2 selects the draft class separately but uses the target for layer numbering.
    spec = getattr(getattr(self, "vllm_config", None), "speculative_config", None)
    model = getattr(spec, "draft_model_config", None)
    hf = self.config if model is None else getattr(model, "hf_config", None)
    return (getattr(hf, "architectures", None) == ["DeepSeekMTPModel"]
            and "embed_tokens" not in name)


def _hy_candidate(self, name):
    # HYV3MTP.load_weights maps these before it checks the layer number.
    if name in ("model.embed_tokens.weight", "lm_head.weight"):
        return False
    config = getattr(self, "config", None)
    model = getattr(self, "model", None)
    start = getattr(config, "num_hidden_layers", None)
    count = getattr(config, "num_nextn_predict_layers", None)
    return (type(start) is int and start > 0 and type(count) is int and count > 0
            and start == getattr(model, "mtp_start_layer_idx", None)
            and count == getattr(model, "num_mtp_layers", None))


def _install_filter(module, draft, candidate):
    from vllm.platforms import current_platform

    spec_layer = getattr(module, "get_spec_layer_idx_from_weight_name", None)
    if (not isinstance(draft, type) or hasattr(draft, "is_unused_checkpoint_weight")
            or not callable(spec_layer) or not hcu_env.vllm_custom_ops_allowed()
            or not current_platform.is_rocm() or current_platform.device_name != "hcu"):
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


def install():
    if hcu_env.vllm_custom_ops_allowed():
        post_import.on_module_loaded("vllm.model_executor.models.deepseek_mtp", _bind)
        post_import.on_module_loaded("vllm.model_executor.models.hy_v3_mtp", _bind_hy)
