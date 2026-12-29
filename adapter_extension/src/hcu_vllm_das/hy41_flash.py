# SPDX-License-Identifier: Apache-2.0
"""Keep the Core Flash backbone and its checkpoint audit on HCU."""

from functools import wraps

from hcu_adapter.infra import hcu_env, post_import
from hcu_adapter.infra.native_namespace import bind_native

_FLASH_ARCHES = frozenset({
    "HYV4FlashForCausalLM",
    "HYV4FlashVLForConditionalGeneration",
    "HYV4FlashForConditionalGeneration",
})

_CORRECTION = frozenset(
    "model.dfly_layers.logit_correction." + leaf
    for leaf in (
        "down_proj.weight", "embed_norm.weight", "gate_proj.weight",
        "hidden_norm.weight", "out_proj.weight", "slot_scale", "up_proj.weight",
    )
)


def _target_stream(weights, seen):
    """Only omit the declared draft head from the target model's input."""
    for name, value in weights:
        if name not in _CORRECTION:
            yield name, value
            continue
        if name in seen:
            raise ValueError(f"Duplicate Flash checkpoint weight: {name}")
        seen.add(name)


def _target_loader(native):
    @wraps(native)
    def load(self, weights):
        config = self.config
        if (getattr(config, "dfly_enable_logit_correction", False) is True
                and getattr(config, "dfly_num_hidden_layers", 0) > 0):
            weights = _target_stream(weights, self._seen_weights)
        return native(self, weights)

    return load


def _bind(module):
    from .models.hy_v4_flash.runtime import is_hcu_platform

    if not is_hcu_platform() or not hcu_env.vllm_custom_ops_allowed():
        return
    layer = module.HYV4FlashDecoderLayer
    if getattr(layer.__init__, "_hcu_flash_attention", False):
        return
    from .models.hy_v4_flash.attention import HYV4FlashAttention

    # The 0.36 ROCm layer rejects every architecture except gfx950.
    # Preserve its projections, MoE, loader and model registry ownership.
    causal = module.HYV4FlashForCausalLM
    init = bind_native(layer.__init__, {"HYV4FlashAttention": HYV4FlashAttention})
    init._hcu_flash_attention = True
    causal._target_weights = _target_loader(causal._target_weights)
    layer.__init__ = init


def _bind_engram(module):
    """Scope allocation recovery to private Flash tables, including reload."""
    from .models.hy_v4_flash.runtime import is_hcu_platform

    if not is_hcu_platform() or not hcu_env.vllm_custom_ops_allowed():
        return
    from .engram_host import PinnedTableTorch

    cls = module.FlashEmbedding
    if getattr(cls._load_shard, "_hcu_pinned_tables", False):
        return
    # Both functions retain the original validations and weight slicing.
    # Prepare both before publishing either. Never replace torch.empty.
    overrides = {"torch": PinnedTableTorch(module.torch)}
    init = bind_native(cls.__init__, overrides)
    load = bind_native(cls._load_shard, overrides)
    load._hcu_pinned_tables = True
    cls.__init__, cls._load_shard = init, load


def _bind_text_positions(module):
    """Share one CPU position range across the three Flash text axes."""
    from .models.hy_v4_flash.runtime import is_hcu_platform

    if not is_hcu_platform() or not hcu_env.vllm_custom_ops_allowed():
        return
    cls = module.HYV4FlashVLForConditionalGeneration
    native = module.HYV4VLForConditionalGeneration.get_mrope_input_positions
    if cls.get_mrope_input_positions is not native:
        return

    @wraps(native)
    def text_positions(self, input_tokens, mm_features):
        if mm_features or not hcu_env.vllm_custom_ops_allowed():
            return native(self, input_tokens, mm_features)
        import torch

        # Core's RopeState reads each axis separately. A PD position shift
        # creates a new tensor before clamping, so all three can share storage.
        axis = torch.arange(len(input_tokens), dtype=torch.long, device="cpu")
        return axis.expand(3, -1), 0

    cls.get_mrope_input_positions = text_positions


def _bind_graph_policy(module):
    """Extend the 0.36 default list without overriding explicit graph choices."""
    config = module.VllmConfig
    original = config._uses_breakable_cudagraph_by_default
    if getattr(original, "_hcu_flash_graphs", False):
        return
    defaults = module.default_breakable_cudagraph_architectures

    def architectures():
        native = defaults()
        if (type(module.current_platform).__module__ == "hcu_adapter.bridges.vllm"
                and hcu_env.vllm_custom_ops_allowed()):
            return native | _FLASH_ARCHES
        return native

    # Keep Core's lookup of outer/text architectures, opt-out, compilation
    # policy and graph mode. Only this decision sees the extra defaults.
    policy = bind_native(
        original, {"default_breakable_cudagraph_architectures": architectures}
    )
    policy._hcu_flash_graphs = True
    config._uses_breakable_cudagraph_by_default = policy


def install():
    if hcu_env.vllm_custom_ops_allowed():
        post_import.on_module_loaded("vllm.config.vllm", _bind_graph_policy)
        post_import.on_module_loaded("vllm.models.hy_v4_flash.amd.model", _bind)
        post_import.on_module_loaded("vllm.models.hy_v4_flash.common.engram", _bind_engram)
        post_import.on_module_loaded(
            "vllm.models.hy_v4_flash.common.vl_model", _bind_text_positions
        )
