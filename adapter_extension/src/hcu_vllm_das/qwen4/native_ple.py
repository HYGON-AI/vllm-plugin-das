# SPDX-License-Identifier: Apache-2.0
"""Use Core Qwen4 PLE placement and extend unsupported checkpoint formats."""
from functools import lru_cache, partial, wraps
from inspect import signature
from types import SimpleNamespace

from hcu_adapter.infra import hcu_env, post_import
from hcu_adapter.infra.native_namespace import bind_native


def _needs_ple_loader(config, quant=None, prefix="", *, runtime=None):
    if not hcu_env.vllm_custom_ops_allowed():
        return False
    text = getattr(config, "text_config", config)
    dtype = getattr(text, "ple_embedding_dtype", None)
    if dtype is not None or not getattr(text, "split_ngram_parts", None):
        return dtype in ("int8", "fp8_e4m3")

    # Ask Core about actual checkpoint names. A regex need not contain
    # "ngram_embedding", and a generic Linear rule must not claim the table.
    from torch import nn
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    if not isinstance(quant, CompressedTensorsConfig):
        return False
    probe = nn.Module()
    table = f"{prefix}.ple_embedding.ngram_embedding"
    named = False
    for index in range(text.split_ngram_parts):
        scheme = quant.get_scheme_dict(probe, layer_name=f"{table}.shard_{index}")
        weights = scheme.get("weights") if scheme else None
        if getattr(weights, "type", None) == "int" and weights.num_bits == 8:
            # ple.from_quant_config validates uniform coverage across all shards.
            return True
        named |= scheme is not None
    if named or runtime is None:
        return False

    # Some exports only target Linear, yet serialize the split PLE table with
    # row scales. Preserve explicit rules and ignores, including a single shard.
    default = quant.target_scheme_map.get("Linear")
    weight = default.get("weights") if default else None
    if (getattr(weight, "type", None) != "float" or weight.num_bits != 8
            or weight.strategy != "channel" or weight.dynamic or not weight.symmetric
            or weight.block_structure is not None):
        return False
    linear = nn.Linear(1, 1, bias=False, device="meta")
    for index in range(text.split_ngram_parts):
        scheme = quant.get_scheme_dict(linear, layer_name=f"{table}.shard_{index}")
        if scheme is not default or scheme.get("format") != "float-quantized":
            return False
    from .fp8_ple import checkpoint_has_channel_fp8_table

    return checkpoint_has_channel_fp8_table(runtime, table, text.split_ngram_parts)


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

    constructor = signature(native)

    @lru_cache(maxsize=8)
    def table_init(parts, shared):
        base = module.Qwen4ExpNGramEmbedding
        bindings = {}
        if shared is not None:
            bindings["Qwen4ExpPLEPinnedHostEmbedding"] = shared
        if parts is not None:
            from . import ple
            from .ple_loader import HcuQwen4NGramEmbedding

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
        bound = constructor.bind(self, config, *args, **kwargs).arguments
        runtime = bound["vllm_config"]
        quant = runtime.quant_config
        parts = None
        if _needs_ple_loader(config, quant, bound.get("prefix", ""), runtime=runtime):
            parts = int(getattr(text, "split_ngram_parts", 512))
        if parts is None and shared is None:
            return native(self, config, *args, **kwargs)
        impl = table_init(parts, shared)
        return impl(self, config, *args, **kwargs)

    init._hcu_int8_ple = True
    layer.__init__ = init


def _wrap_loader(native):
    @wraps(native)
    def load_weights(self, weights):
        if not hcu_env.vllm_custom_ops_allowed():
            return native(self, weights)
        from .ple_loader import HcuQwen4NGramEmbedding, ple_checkpoint_loading

        # Reload may run outside the constructor's vLLM config context.
        # Follow the installed table owner, including inferred INT8 tables.
        if not any(isinstance(layer, HcuQwen4NGramEmbedding) for layer in self.modules()):
            return native(self, weights)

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
