# SPDX-License-Identifier: Apache-2.0
"""Use Core Qwen4 PLE placement and extend unsupported checkpoint formats."""
from functools import lru_cache, partial, wraps
from types import SimpleNamespace

from hcu_adapter.infra import hcu_env, post_import
from hcu_adapter.infra.native_namespace import bind_native


def _needs_ple_loader(config):
    if not hcu_env.vllm_custom_ops_allowed():
        return False
    text = getattr(config, "text_config", config)
    dtype = getattr(text, "ple_embedding_dtype", None)
    if dtype is not None or not getattr(text, "split_ngram_parts", None):
        return dtype in ("int8", "fp8_e4m3")

    # W8A8 can declare the table solely in the parent CT config. Use the
    # resolved scheme map for both the text constructor and outer loader.
    # ple.from_quant_config still validates every named shard and row scale.
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    quant = getattr(get_current_vllm_config_or_none(), "quant_config", None)
    return isinstance(quant, CompressedTensorsConfig) and any(
        "ngram_embedding" in target
        and getattr(scheme.get("weights"), "type", None) == "int"
        and scheme["weights"].num_bits == 8
        for target, scheme in quant.target_scheme_map.items()
    )


def _shared_host(module):
    # The 0.36 HCU constructor only selects pinned or device storage. Stop
    # substituting once Core selects shared storage here itself.
    if (not hcu_env.vllm_custom_ops_allowed()
            or hasattr(module, "Qwen4ExpPLESharedHostEmbedding")):
        return None
    config = module.get_current_vllm_config()
    engram = config.engram_config
    if (not engram or not engram.cpu_offload or not engram.dp_shared_memory
            or engram.embedding_across_dp or config.load_config.load_format == "ipc_cache"):
        return None

    from vllm.distributed import get_engram_dp_group
    from vllm.models.qwen4_exp.common import ngram_embedding

    # Preserve custom storage owners (e.g. the strict IPC exporter).
    if (module.Qwen4ExpPLEPinnedHostEmbedding is not
            ngram_embedding.Qwen4ExpPLEPinnedHostEmbedding
            or get_engram_dp_group() is None):
        return None
    return ngram_embedding.Qwen4ExpPLESharedHostEmbedding


def _bind(module):
    layer = module.Qwen4ExpPLELayer
    native = layer.__init__
    if getattr(native, "_hcu_int8_ple", False):
        return

    @lru_cache(maxsize=8)
    def table_init(parts, shared):
        base = module.Qwen4ExpNGramEmbedding
        bindings = {}
        if shared is not None:
            bindings["Qwen4ExpPLEPinnedHostEmbedding"] = shared
        if parts is not None:
            from . import ple
            from .ple_amd import HcuQwen4NGramEmbedding

            base = HcuQwen4NGramEmbedding
            bindings["Qwen4ExpPLEEmbeddingMethod"] = SimpleNamespace(
                from_quant_config=partial(ple.from_quant_config, split_ngram_parts=parts)
            )

        class Table(base):
            # Private bindings leave global class identities and other models intact.
            __init__ = bind_native(module.Qwen4ExpNGramEmbedding.__init__, bindings)
            forward = module.Qwen4ExpNGramEmbedding.forward

        return bind_native(native, {"Qwen4ExpNGramEmbedding": Table})

    @wraps(native)
    def init(self, config, *args, **kwargs):
        shared = _shared_host(module)
        text = getattr(config, "text_config", config)
        parts = int(getattr(text, "split_ngram_parts", 512)) if _needs_ple_loader(config) else None
        if parts is None and shared is None:
            return native(self, config, *args, **kwargs)
        impl = table_init(parts, shared)
        return impl(self, config, *args, **kwargs)

    init._hcu_int8_ple = True
    layer.__init__ = init


def _wrap_loader(native):
    @wraps(native)
    def load_weights(self, weights):
        if not _needs_ple_loader(self.config):
            return native(self, weights)
        from .ple_amd import ple_checkpoint_loading

        # AutoWeightsLoader may re-enter a child for nonadjacent keys in
        # separate shards. Validate coverage once, at the outermost return.
        with ple_checkpoint_loading(self):
            return native(self, weights)

    load_weights._hcu_int8_ple = True
    return load_weights


def _bind_loader(module):
    for model in (module.Qwen4ExpForConditionalGeneration,
                  module.Qwen4ExpForCausalLM, module.Qwen4ExpModel):
        if not getattr(model.load_weights, "_hcu_int8_ple", False):
            model.load_weights = _wrap_loader(model.load_weights)


def install():
    if hcu_env.vllm_custom_ops_allowed():
        post_import.on_module_loaded("vllm.models.qwen4_exp.amd.ple_layer", _bind)
        post_import.on_module_loaded("vllm.models.qwen4_exp.amd.model", _bind_loader)
