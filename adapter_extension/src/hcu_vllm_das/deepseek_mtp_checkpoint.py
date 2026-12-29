# SPDX-License-Identifier: Apache-2.0
"""Let Core skip target-only shards when loading the DeepSeek V3 draft."""

from hcu_adapter.infra import hcu_env, post_import


def _bind(module):
    from vllm.platforms import current_platform

    draft = getattr(module, "DeepSeekMTP", None)
    spec_layer = getattr(module, "get_spec_layer_idx_from_weight_name", None)
    if (not isinstance(draft, type) or hasattr(draft, "is_unused_checkpoint_weight")
            or not callable(spec_layer) or not hcu_env.vllm_custom_ops_allowed()
            or not current_platform.is_rocm() or current_platform.device_name != "hcu"):
        return

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        if (type(self) is not draft
                or getattr(self.config, "architectures", None) != ["DeepSeekMTPModel"]
                or not hcu_env.vllm_custom_ops_allowed()):
            return False
        # Core loads the top-level embedding separately for pipeline parallelism.
        return "embed_tokens" not in name and spec_layer(self.config, name) is None

    draft.is_unused_checkpoint_weight = is_unused_checkpoint_weight


def install():
    if hcu_env.vllm_custom_ops_allowed():
        post_import.on_module_loaded("vllm.model_executor.models.deepseek_mtp", _bind)
