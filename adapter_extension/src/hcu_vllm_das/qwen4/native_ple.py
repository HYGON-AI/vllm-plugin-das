# SPDX-License-Identifier: Apache-2.0
"""Extend the Core Qwen4 PLE loader for explicit INT8 tables only."""
from functools import lru_cache, partial, wraps
from types import SimpleNamespace

from hcu_adapter.infra import hcu_env, post_import
from hcu_adapter.infra.native_namespace import bind_native


def _int8(config):
    text = getattr(config, "text_config", config)
    return (
        getattr(text, "ple_embedding_dtype", None) == "int8"
        and hcu_env.vllm_custom_ops_allowed()
    )


def _bind(module):
    layer = module.Qwen4ExpPLELayer
    native = layer.__init__
    if getattr(native, "_hcu_int8_ple", False):
        return

    @lru_cache(maxsize=8)
    def int8_init(parts):
        from . import ple
        from .ple_amd import HcuQwen4NGramEmbedding

        method = SimpleNamespace(
            from_quant_config=partial(ple.from_quant_config, split_ngram_parts=parts)
        )

        class Int8Table(HcuQwen4NGramEmbedding):
            # Keep Core's n-gram layout, hash buffers, placement and execution.
            __init__ = bind_native(
                module.Qwen4ExpNGramEmbedding.__init__,
                {"Qwen4ExpPLEEmbeddingMethod": method},
            )
            forward = module.Qwen4ExpNGramEmbedding.forward

        return bind_native(native, {"Qwen4ExpNGramEmbedding": Int8Table})

    @wraps(native)
    def init(self, config, *args, **kwargs):
        if not _int8(config):
            return native(self, config, *args, **kwargs)
        impl = int8_init(int(getattr(config, "split_ngram_parts", 512)))
        return impl(self, config, *args, **kwargs)

    init._hcu_int8_ple = True
    layer.__init__ = init


def _wrap_loader(native):
    @wraps(native)
    def load_weights(self, weights):
        if not _int8(self.config):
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
