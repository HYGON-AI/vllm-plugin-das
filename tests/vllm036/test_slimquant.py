# SPDX-License-Identifier: Apache-2.0
"""Distinct format contracts; no official quantization method replacements."""

from __future__ import annotations

import copy
import os
import re

import pytest


@pytest.mark.parametrize('user_quant', [None, 'compressed-tensors', 'fp8', 'slimquant_w4a8'])
def test_marlin_compatibility_does_not_override_other_quantization(user_quant):
    from hcu_vllm_das.slimquant import SlimQuantMarlinConfig

    assert SlimQuantMarlinConfig.override_quantization_method(
        {'quant_method': 'compressed-tensors'}, user_quant,
    ) is None


def test_marlin_compatibility_keeps_official_ct_implementation():
    from hcu_vllm_das.slimquant import SlimQuantMarlinConfig
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    assert SlimQuantMarlinConfig.get_name() == 'slimquant_marlin'
    assert SlimQuantMarlinConfig.override_quantization_method(
        {'quant_method': 'compressed-tensors'}, 'slimquant_marlin', hf_config=object(),
    ) == 'slimquant_marlin'
    assert SlimQuantMarlinConfig.override_quantization_method(
        {'quant_method': 'fp8'}, 'slimquant_marlin',
    ) is None
    assert SlimQuantMarlinConfig.from_config.__func__ is CompressedTensorsConfig.from_config.__func__
    assert SlimQuantMarlinConfig.get_scheme is CompressedTensorsConfig.get_scheme


def checkpoint_config(legacy=False):
    if legacy:
        return {"quant_method": "slimquant_w4a8", "activation_scheme": "dynamic"}
    return {
        "quant_method": "slimquant_w4a8",
        "ignore": ["re:.*lm_head$"],
        "mixed_precision": {
            "experts": {
                "format": "pack-int4-nibble",
                "scope": "per_channel",
                "weight_bits": 4,
                "modules": [
                    "model.layers.*.mlp.experts.gate_up_proj",
                    "model.layers.*.mlp.experts.down_proj",
                ],
            },
            "w8a8_include": {
                "format": "int8-per-channel",
                "weight_bits": 8,
                "activation_bits": 8,
                "activation_scheme": "dynamic_per_token",
                "modules": ["model.layers.*.self_attn.q_proj"],
            },
            "ngram_embedding": {
                "format": "int8",
                "weight_bits": 8,
                "scope": "per_channel",
                "modules": ["model.layers.*.ple.ple_embedding.ngram_embedding.shard_*"],
            },
        },
    }


def test_legacy_dense_selection_preserves_official_int8_and_ignores():
    import torch
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW8A8Int8,
    )

    raw = checkpoint_config(legacy=True)
    raw["ignore"] = ["model.layers.*.self_attn.o_proj"]
    original = copy.deepcopy(raw)
    config = SlimQuantConfig.from_config(raw)
    # Construct the actual layer type without allocating distributed weights.
    layer = object.__new__(ReplicatedLinear)
    torch.nn.Module.__init__(layer)
    method = config.get_quant_method(layer, "model.layers.0.self_attn.q_a_proj")
    assert isinstance(method, CompressedTensorsLinearMethod)
    assert isinstance(layer.scheme, CompressedTensorsW8A8Int8)
    assert layer.scheme.strategy == "channel"
    assert layer.scheme.is_static_input_scheme is False
    assert isinstance(
        config.get_quant_method(layer, "model.layers.0.self_attn.o_proj"),
        UnquantizedLinearMethod,
    )
    assert raw == original


@pytest.mark.parametrize("legacy", [True, False])
def test_module_scopes_exclude_complete_segments_and_descendants(legacy):
    import torch
    from hcu_vllm_das.slimquant import SlimQuantConfig, SlimQuantInt8Linear
    from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod

    raw = checkpoint_config(legacy)
    if not legacy:
        raw["mixed_precision"]["w8a8_include"]["modules"] = ["*"]
    raw["modules_to_not_convert"] = [
        "self_attn.o_proj", "self_attn.f_b_proj", "self_attn.kv_b_proj",
        "self_attn.indexer", "vision_tower", "block_sparse_moe.gate",
    ]
    cfg = SlimQuantConfig(raw)
    base = "language_model.model.layers.3."
    for name in ("self_attn.o_proj", "self_attn.f_b_proj", "self_attn.kv_b_proj",
                 "self_attn.indexer.wq_b", "block_sparse_moe.gate"):
        layer = object.__new__(ReplicatedLinear)
        torch.nn.Module.__init__(layer)
        assert isinstance(cfg.get_quant_method(layer, base + name), UnquantizedLinearMethod)
    assert not cfg.is_quantized_linear("vision_tower.encoder.proj")
    assert not cfg.is_quantized_linear("tower.vision_tower.encoder.proj")
    for name in ("self_attn.q_b_proj", "self_attn.o_proj_extra", "alt_self_attn.o_proj",
                 "block_sparse_moe.gate_proj", "vision_tower2.encoder.proj"):
        layer = object.__new__(ReplicatedLinear)
        torch.nn.Module.__init__(layer)
        assert isinstance(cfg.get_quant_method(layer, base + name), SlimQuantInt8Linear)


def test_int8_loader_preserves_reload_signature_without_retaining_layer(monkeypatch):
    import gc
    import inspect
    import weakref
    from types import SimpleNamespace as NS

    import torch
    from hcu_vllm_das.slimquant import (
        CompressedTensorsLinearMethod, SlimQuantConfig, SlimQuantInt8Linear,
    )
    from vllm.model_executor.model_loader.reload.layerwise import (
        LAYERWISE_INFO, make_online_process_loader, record_metadata_for_reloading,
    )

    class Layer(torch.nn.Module):
        prefix = "projection"
        scheme = NS(kernel=None)

        def loader(self, param, loaded_weight, *, shard_id=None):
            param.data.copy_(loaded_weight)
            return shard_id

    def create(self, layer, **kwargs):
        layer.weight = torch.nn.Parameter(torch.zeros(4, dtype=torch.int8), requires_grad=False)
        layer.weight.weight_loader = layer.loader

    monkeypatch.setattr(CompressedTensorsLinearMethod, "create_weights", create)
    layer = Layer()
    SlimQuantInt8Linear(SlimQuantConfig(checkpoint_config(legacy=True))).create_weights(layer)
    assert inspect.signature(layer.weight.weight_loader) == inspect.signature(layer.loader)
    assert layer.weight.weight_loader(layer.weight, torch.ones(4, dtype=torch.int8), shard_id=3) == 3
    with pytest.raises(ValueError, match="Floating-point weight"):
        layer.weight.weight_loader(layer.weight, loaded_weight=torch.ones(4))
    record_metadata_for_reloading(layer)
    assert layer in LAYERWISE_INFO
    assert inspect.signature(make_online_process_loader(layer, "weight")) == inspect.signature(layer.loader)
    ref = weakref.ref(layer)
    del layer
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("merged", [False, True])
def test_projection_rejects_bf16_before_copy(monkeypatch, merged):
    from types import SimpleNamespace as NS

    import torch
    from hcu_vllm_das.slimquant import (
        CompressedTensorsLinearMethod, SlimQuantConfig, SlimQuantInt8Linear,
    )

    seen = []

    def loader(param, loaded_weight, loaded_shard_id=None):
        seen.append(loaded_shard_id)
        target = param.data if loaded_shard_id is None else param.data[loaded_shard_id]
        target.copy_(loaded_weight)
        return True

    def create(self, layer, **kwargs):
        layer.weight = torch.nn.Parameter(
            torch.zeros((2, 4), dtype=torch.int8), requires_grad=False,
        )
        layer.weight.weight_loader = loader

    monkeypatch.setattr(CompressedTensorsLinearMethod, "create_weights", create)
    config = SlimQuantConfig(checkpoint_config(legacy=True))
    layer = NS(prefix="projection", logical_widths=[1, 1] if merged else [2], scheme=NS(kernel=None))
    SlimQuantInt8Linear(config).create_weights(layer)
    weight = layer.weight
    shape = (4,) if merged else (2, 4)
    with pytest.raises(ValueError, match="mixed-precision projection"):
        weight.weight_loader(weight, torch.ones(shape, dtype=torch.bfloat16), *([0] if merged else []))
    assert not seen and not weight.count_nonzero()
    source = torch.full(shape, -2, dtype=torch.int8)
    kwargs = {"loaded_shard_id": 1} if merged else {}
    assert weight.weight_loader(weight, source, **kwargs)
    assert seen == [1 if merged else None]
    torch.testing.assert_close(weight[1] if merged else weight, source)


@pytest.fixture
def dsa_owner(monkeypatch):
    from types import SimpleNamespace

    from hcu_vllm_das import slimquant
    from vllm.model_executor.model_loader import utils

    class TextModel:
        pass

    context = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(dsa_config={})),
    )
    # Core applies this table in load_weights, after the public mapper.
    monkeypatch.setitem(globals(), "_DSA_RENAME_PARAMS_MAPPING", [
        (".attn.search.query.", ".attn.lookup.q."),
        (".attn.search.", ".attn.lookup."),
    ])
    monkeypatch.setattr(utils, "get_model_cls", lambda model: TextModel)
    monkeypatch.setattr(slimquant, "get_current_vllm_config_or_none", lambda: context)
    return context


@pytest.mark.parametrize("scope", [
    "attn.lookup", "lookup", "lookup.q", "text.layers.3.attn.lookup.q", "attn.search",
])
def test_dsa_loader_scopes_follow_the_active_text_model(dsa_owner, scope):
    from hcu_vllm_das.slimquant import SlimQuantConfig

    raw = checkpoint_config(legacy=True)
    raw["modules_to_not_convert"] = [scope]
    cfg = dsa_owner.quant_config = SlimQuantConfig(raw)
    prefix = "text.layers.3.attn.search"
    assert not cfg.is_quantized_linear(prefix + ".query")
    assert cfg.is_quantized_linear(prefix + "_other.query")
    assert cfg.is_quantized_linear("text.layers.3.attn.query")
    assert cfg.modules_to_not_convert == raw["modules_to_not_convert"] == [scope]
    if scope != "attn.search":
        dsa_owner.quant_config = None
        assert cfg.is_quantized_linear(prefix + ".query")
        dsa_owner.quant_config = cfg
        dsa_owner.model_config.hf_config.dsa_config = None
        assert cfg.is_quantized_linear(prefix + ".query")


def test_dsa_loader_respects_first_match_and_explicit_dense_rules(dsa_owner):
    from hcu_vllm_das.slimquant import SlimQuantConfig

    raw = checkpoint_config()
    raw["mixed_precision"]["w8a8_include"]["modules"] = ["text.layers.*.attn.lookup.q"]
    raw["ignore"] = ["text.layers.8.attn.lookup.q", "text.layers.9.attn.search.query"]
    cfg = dsa_owner.quant_config = SlimQuantConfig(raw)
    assert cfg.is_quantized_linear("text.layers.3.attn.search.query")
    # A generic reverse substitution would match lookup.q, but Core always
    # sends that checkpoint name to search.query, never to search.q.
    assert not cfg.is_quantized_linear("text.layers.3.attn.search.q")
    assert not cfg.is_quantized_linear("text.layers.8.attn.search.query")
    assert not cfg.is_quantized_linear("text.layers.9.attn.search.query")


@pytest.mark.parametrize("include,exclude", [
    ("query", None), ("query", "q"), ("q", "query"),
])
def test_dsa_loader_exclusions_win_across_valid_aliases(dsa_owner, include, exclude):
    from hcu_vllm_das.slimquant import SlimQuantConfig

    raw = checkpoint_config()
    source = "text.layers.3.attn.lookup."
    raw["mixed_precision"]["w8a8_include"]["modules"] = [source + include]
    raw["ignore"] = [source + exclude] if exclude else []
    cfg = dsa_owner.quant_config = SlimQuantConfig(raw)
    assert cfg.is_quantized_linear("text.layers.3.attn.search.query") is (exclude is None)


def test_dsa_loader_rejects_ambiguous_substrings(dsa_owner, monkeypatch):
    from hcu_vllm_das.slimquant import SlimQuantConfig

    monkeypatch.setitem(globals(), "_DSA_RENAME_PARAMS_MAPPING", [("search", "lookup")])
    cfg = dsa_owner.quant_config = SlimQuantConfig(checkpoint_config())
    with pytest.raises(ValueError, match="DSA projection rename"):
        cfg.is_quantized_linear("text.layers.3.attn.search_other.query")


def test_module_scopes_remap_without_rooting_relative_paths():
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.model_executor.models.utils import WeightsMapper

    raw = checkpoint_config(legacy=True)
    raw["modules_to_not_convert"] = ["source.layers.3", "self_attn.indexer", "vision_tower"]
    original = copy.deepcopy(raw)
    cfg = SlimQuantConfig(raw)
    cfg.apply_vllm_mapper(WeightsMapper(
        orig_to_new_prefix={"source.": "text."},
        orig_to_new_substr={"self_attn.indexer": "self_attn.search"},
    ))
    cfg.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={"": "outer."}))
    assert not cfg.is_quantized_linear("outer.text.layers.3.mlp.down_proj")
    assert not cfg.is_quantized_linear("outer.text.layers.4.self_attn.search.wk")
    assert not cfg.is_quantized_linear("outer.encoder.vision_tower.proj")
    assert cfg.is_quantized_linear("source.layers.3.mlp.down_proj")
    assert cfg.is_quantized_linear("outer.text.layers.4.self_attn.indexer.wk")
    assert raw == original


@pytest.mark.parametrize("full", [True, False])
def test_module_scopes_combine_with_glob_and_regex_before_shard_check(full):
    from hcu_vllm_das.slimquant import SlimQuantConfig

    raw = checkpoint_config(legacy=True)
    raw["ignore"] = ["model.*.self_attn.q_proj", r"re:.*\.self_attn\.[kv]_proj$"]
    raw["modules_to_not_convert"] = ["self_attn.g_proj", "self_attn.f_a_proj"]
    if full:
        raw["modules_to_not_convert"].append("self_attn.b_proj")
    cfg = SlimQuantConfig(raw)
    cfg.packed_modules_mapping = {
        "in_proj": ["q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj"],
    }
    name = "model.layers.0.self_attn.in_proj"
    if full:
        assert not cfg.is_quantized_linear(name)
    else:
        with pytest.raises(ValueError, match="shards"):
            cfg.is_quantized_linear(name)


@pytest.mark.parametrize("declared", [False, True])
def test_two_shard_gate_up_respects_checkpoint_exclusions_without_global_mapping(declared):
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        UnquantizedLinearMethod,
    )

    raw = checkpoint_config(legacy=True)
    raw["modules_to_not_convert"] = ["mlp.gate_proj", "mlp.up_proj"]
    config = SlimQuantConfig(raw)
    mapping = {"gate_up_proj": ["w1", "w3"]} if declared else {}
    config.packed_modules_mapping = mapping.copy()
    prefix = "language_model.model.layers.0.mlp.gate_up_proj"
    merged = object.__new__(MergedColumnParallelLinear)
    merged.shard_ids = (0, 1)
    assert config.is_quantized_linear(prefix, layer=merged) is declared
    if not declared:
        assert isinstance(config.get_quant_method(merged, prefix), UnquantizedLinearMethod)
    assert config.is_quantized_linear(prefix)
    assert config.is_quantized_linear(prefix.replace(".mlp.", ".shared_expert."), layer=merged)
    merged.shard_ids = (0, 1, 2)
    assert config.is_quantized_linear(prefix, layer=merged)
    assert config.packed_modules_mapping == mapping


def test_implicit_gate_up_checks_both_shards_and_combines_exclusion_sources():
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    raw = checkpoint_config(legacy=True)
    raw["modules_to_not_convert"] = ["mlp.up_proj"]
    prefix = "model.layers.7.mlp.gate_up_proj"
    merged = object.__new__(MergedColumnParallelLinear)
    merged.shard_ids = (0, 1)
    with pytest.raises(ValueError, match="shards"):
        SlimQuantConfig(raw).get_quant_method(merged, prefix)
    raw["ignore"] = ["model.layers.*.mlp.gate_proj"]
    assert not SlimQuantConfig(raw).is_quantized_linear(prefix, layer=merged)


@pytest.mark.parametrize("invalid", ["vision_tower", [None], [""], ["self_attn..o_proj"]])
def test_invalid_module_scopes_are_rejected(invalid):
    from hcu_vllm_das.slimquant import SlimQuantConfig

    with pytest.raises(ValueError, match="modules_to_not_convert"):
        SlimQuantConfig(dict(checkpoint_config(legacy=True), modules_to_not_convert=invalid))


def test_legacy_mapper_keeps_default_selection_and_unquantized_embeddings():
    import torch
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm.model_executor.models.utils import WeightsMapper

    raw = checkpoint_config(legacy=True)
    raw["ignore"] = ["model.layers.*.self_attn.o_proj"]
    original = copy.deepcopy(raw)
    config = SlimQuantConfig.from_config(raw)
    config.apply_vllm_mapper(
        WeightsMapper(orig_to_new_prefix={"model.": "language_model.model."})
    )
    assert config.ignore == ["language_model.model.layers.*.self_attn.o_proj"]
    assert raw == original
    for cls, prefix in [
        (ParallelLMHead, "lm_head"),
        (VocabParallelEmbedding, "model.embed_tokens"),
    ]:
        layer = object.__new__(cls)
        torch.nn.Module.__init__(layer)
        assert config.get_quant_method(layer, prefix) is None


def test_legacy_ple_does_not_guess_quantized_table_format():
    from hcu_vllm_das.slimquant import SlimQuantConfig

    config = SlimQuantConfig.from_config(checkpoint_config(legacy=True))
    with pytest.raises(ValueError, match="PLE requires explicit mixed_precision"):
        config.get_embedding_method("model.layers.0.ple.ngram_embedding", object)


@pytest.mark.parametrize("declaration", [None, {}, [], False])
def test_explicit_invalid_mixed_precision_never_falls_back_to_legacy(declaration):
    from hcu_vllm_das.slimquant import SlimQuantConfig

    raw = checkpoint_config(legacy=True)
    raw["mixed_precision"] = declaration
    with pytest.raises(ValueError, match="SlimQuant requires declared"):
        SlimQuantConfig.from_config(raw)


def test_all_packed_bytes_decode_canonical_signed_int4_without_rescaling():
    import torch
    from hcu_vllm_das.slimquant import unpack_signed_int4

    packed = torch.arange(256, dtype=torch.int16).to(torch.int8).reshape(2, 128)
    result = unpack_signed_int4(packed)
    reference = []
    for byte in range(256):
        high, low = divmod(byte, 16)
        reference.extend(
            [high if high < 8 else high - 16, low if low < 8 else low - 16]
        )
    assert result.dtype == torch.int8 and tuple(result.shape) == (2, 256)
    assert result.flatten().tolist() == reference
    assert packed.flatten().tolist() == [b if b < 128 else b - 256 for b in range(256)]


def test_parser_rejects_missing_packed_expert_declaration():
    from hcu_vllm_das.slimquant import SlimQuantConfig

    config = checkpoint_config()
    config["mixed_precision"].pop("experts")
    with pytest.raises(ValueError, match="SlimQuant requires declared"):
        SlimQuantConfig.from_config(config)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("ngram", [False, True])
def test_optional_groups_keep_undeclared_dense_and_ple_unquantized(
    monkeypatch, dense, ngram
):
    from types import SimpleNamespace

    import torch
    import hcu_vllm_das.slimquant as implementation
    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )

    raw = checkpoint_config()
    if not dense:
        raw["mixed_precision"].pop("w8a8_include")
    if not ngram:
        raw["mixed_precision"].pop("ngram_embedding")
    original = copy.deepcopy(raw)
    config = implementation.SlimQuantConfig.from_config(raw)
    context = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(split_ngram_parts=2)
        )
    )
    monkeypatch.setattr(
        implementation, "get_current_vllm_config_or_none", lambda: context
    )
    layer = object.__new__(ReplicatedLinear)
    torch.nn.Module.__init__(layer)
    method = config.get_quant_method(layer, "model.layers.0.self_attn.q_proj")
    assert type(method) is (
        implementation.SlimQuantInt8Linear if dense else UnquantizedLinearMethod
    )
    embedding = config.get_embedding_method(
        "model.layers.0.ple.ple_embedding.ngram_embedding", object
    )
    expected = (
        "Qwen4ExpPLEPerRowEmbeddingMethod"
        if ngram
        else "Qwen4ExpPLEUnquantizedEmbeddingMethod"
    )
    assert type(embedding).__name__ == expected
    assert raw == original


@pytest.mark.parametrize("group", ["w8a8_include", "ngram_embedding"])
@pytest.mark.parametrize("declaration", [None, {}, {"format": "int8"}])
def test_present_malformed_optional_group_is_rejected(group, declaration):
    from hcu_vllm_das.slimquant import SlimQuantConfig

    raw = checkpoint_config()
    raw["mixed_precision"][group] = declaration
    with pytest.raises(ValueError, match="SlimQuant requires declared"):
        SlimQuantConfig.from_config(raw)


def test_parser_maps_all_declared_module_lists_without_mutating_checkpoint():
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.model_executor.models.utils import WeightsMapper

    raw = checkpoint_config()
    original = copy.deepcopy(raw)
    config = SlimQuantConfig.from_config(raw)
    config.apply_vllm_mapper(
        WeightsMapper(orig_to_new_prefix={"model.": "language_model.model."})
    )
    assert config.get_name() == "slimquant_w4a8"
    assert all(
        name.startswith("language_model.model.")
        for names in (config.expert_modules, config.dense_modules, config.ngram_modules)
        for name in names
    )
    assert config.ignore == ["re:.*lm_head$"]
    assert raw == original


@pytest.fixture
def numbered_experts(monkeypatch):
    from types import SimpleNamespace as NS

    import torch
    from hcu_vllm_das import slimquant

    layer = object.__new__(slimquant.RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = NS(num_logical_experts=4, num_local_experts=2)
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = "w1", "w3", "w2"
    monkeypatch.setattr(slimquant, "SlimQuantInt8Experts", lambda *args: "quantized")
    monkeypatch.setattr(slimquant, "UnquantizedFusedMoEMethod", lambda cfg: "ignored")
    prefix = "model.layers.3.block_sparse_moe.experts"
    names = [f"{prefix}.{i}.w{j}" for i in range(4) for j in (1, 2, 3)]
    return slimquant, layer, prefix, names


@pytest.mark.parametrize("form", ["exact", "glob", "regex", "mixed", "stacked"])
def test_expert_declarations_follow_mapper_and_projection_names(numbered_experts, form):
    from vllm.model_executor.models.utils import WeightsMapper

    slimquant, layer, prefix, names = numbered_experts
    raw = checkpoint_config()
    modules = {
        "exact": names,
        "glob": [f"{prefix}.[0-3].w?"],
        "regex": [r"re:^model\.layers\.3\.block_sparse_moe\.experts\.\d+\.w[123]$"],
        "mixed": [*names[:-3], f"{prefix}.3.w[1-3]"],
        "stacked": [f"{prefix}.w13", f"{prefix}.w2"],
    }[form]
    raw["mixed_precision"]["experts"]["modules"] = modules
    config = slimquant.SlimQuantConfig(raw)
    assert config.get_quant_method(layer, prefix) == "quantized"
    config.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={"model.": "language_model.model."}))
    assert config.get_quant_method(layer, "language_model." + prefix) == "quantized"
    with pytest.raises(ValueError, match="Undeclared SlimQuant"):
        config.get_quant_method(layer, prefix)
    assert raw["mixed_precision"]["experts"]["modules"] == modules


@pytest.mark.parametrize("projection", ["w1", "w2", "w3"])
def test_missing_remote_projection_fails_before_dispatch(numbered_experts, projection):
    slimquant, layer, prefix, names = numbered_experts
    raw = checkpoint_config()
    names.remove(f"{prefix}.3.{projection}")
    raw["mixed_precision"]["experts"]["modules"] = names
    with pytest.raises(ValueError, match="Undeclared SlimQuant"):
        slimquant.SlimQuantConfig(raw).get_quant_method(layer, prefix)


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("all_ignored", [True, False])
def test_numbered_expert_ignore_before_and_after_mapping(numbered_experts, legacy, all_ignored):
    from vllm.model_executor.models.utils import WeightsMapper

    slimquant, layer, prefix, names = numbered_experts
    raw = checkpoint_config(legacy)
    raw["ignore"] = names if all_ignored else [f"{prefix}.3.w3"]
    config = slimquant.SlimQuantConfig(raw)
    for name in (prefix, "tower." + prefix):
        if all_ignored:
            assert config.get_quant_method(layer, name) == "ignored"
        else:
            with pytest.raises(ValueError, match="partially ignored expert"):
                config.get_quant_method(layer, name)
        if name == prefix:
            config.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={"model.": "tower.model."}))


@pytest.mark.parametrize("source", ["ignore", "modules_to_not_convert"])
@pytest.mark.parametrize("scope", ["", "experts."])
def test_numbered_expert_alias_exclusion(numbered_experts, source, scope):
    slimquant, layer, prefix, _ = numbered_experts
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name = "gate_proj", "up_proj"
    raw = checkpoint_config(True)
    raw[source] = [f"{prefix}.3.w3"]
    cfg = slimquant.SlimQuantConfig(raw)
    cfg.packed_modules_mapping = {scope + "gate_up_proj": [scope + "w1", scope + "w3"]}
    with pytest.raises(ValueError, match="partially ignored expert"):
        cfg.get_quant_method(layer, prefix)


def test_qualified_module_scopes_are_local_to_packed_parent():
    from hcu_vllm_das.slimquant import SlimQuantConfig

    raw = checkpoint_config(True)
    raw["modules_to_not_convert"] = ["mlp.gate_proj", "mlp.up_proj"]
    cfg = SlimQuantConfig(raw)
    cfg.packed_modules_mapping = {"mlp.gate_up_proj": ["mlp.gate_proj", "mlp.up_proj"]}
    assert not cfg.is_quantized_linear("model.layers.0.mlp.gate_up_proj")
    assert cfg.is_quantized_linear("model.layers.0.other_mlp.gate_up_proj")


def test_expert_exclusions_follow_copied_config(numbered_experts):
    from copy import copy

    slimquant, layer, prefix, names = numbered_experts
    original = slimquant.SlimQuantConfig(checkpoint_config(True))
    draft = copy(original)
    draft.ignore = names.copy()
    assert draft.get_quant_method(layer, prefix) == "ignored"
    draft.ignore.pop()
    with pytest.raises(ValueError, match="partially ignored expert"):
        draft.get_quant_method(layer, prefix)
    assert original.get_quant_method(layer, prefix) == "quantized"


def test_expert_module_scopes_cover_global_rows_after_remap(numbered_experts):
    from vllm.model_executor.models.utils import WeightsMapper

    slimquant, layer, prefix, _ = numbered_experts
    raw = checkpoint_config(legacy=True)
    raw["modules_to_not_convert"] = [f"{prefix}.3"]
    mapper = WeightsMapper(orig_to_new_prefix={"model.": "backbone."})
    cfg = slimquant.SlimQuantConfig(raw)
    cfg.apply_vllm_mapper(mapper)
    name = prefix.replace("model.", "backbone.")
    with pytest.raises(ValueError, match="partially ignored expert"):
        cfg.get_quant_method(layer, name)
    raw["ignore"] = [f"{prefix}.[0-2].w*"]
    cfg = slimquant.SlimQuantConfig(raw)
    cfg.apply_vllm_mapper(mapper)
    assert cfg.get_quant_method(layer, name) == "ignored"


def test_numbered_experts_keep_shared_projections_separate(numbered_experts):
    slimquant, layer, prefix, _ = numbered_experts
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = (
        "gate_proj", "up_proj", "down_proj")
    raw = checkpoint_config()
    raw["mixed_precision"]["experts"]["modules"] = [
        f"{prefix}.*.{name}_proj" for name in ("gate", "up", "down")]
    shared = prefix.removesuffix("experts") + "shared_experts"
    raw["mixed_precision"]["w8a8_include"]["modules"] = [
        f"{shared}.{name}_proj" for name in ("gate", "up", "down")]
    config = slimquant.SlimQuantConfig(raw)
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    assert config.get_quant_method(layer, prefix) == "quantized"
    assert config.is_quantized_linear(f"{shared}.gate_up_proj")
    assert config.is_quantized_linear(f"{shared}.down_proj")
    assert not config.is_quantized_linear(f"{prefix}.0.gate_proj")


@pytest.mark.parametrize(
    "path,value",
    [
        (("activation_scheme",), "static"),
        (("mixed_precision", "experts", "activation_bits"), 4),
        (("mixed_precision", "experts", "activation_scheme"), "static"),
        (("mixed_precision", "w8a8_include", "scope"), "per_group"),
    ],
)
def test_parser_rejects_declarations_incompatible_with_fixed_ct_method(path, value):
    from hcu_vllm_das.slimquant import SlimQuantConfig

    raw = checkpoint_config()
    group = raw
    for part in path[:-1]:
        group = group[part]
    group[path[-1]] = value
    with pytest.raises(ValueError, match="SlimQuant requires"):
        SlimQuantConfig.from_config(raw)


@pytest.mark.parametrize("explicit", [False, True])
def test_parser_preserves_supported_activation_and_scope_defaults(explicit):
    from hcu_vllm_das.slimquant import SlimQuantConfig

    raw = checkpoint_config()
    if explicit:
        raw["activation_scheme"] = "dynamic"
        raw["mixed_precision"]["experts"].update(
            activation_bits=8, activation_scheme="dynamic_per_token"
        )
        raw["mixed_precision"]["w8a8_include"]["scope"] = "per_channel"
    original = copy.deepcopy(raw)
    config = SlimQuantConfig.from_config(raw)
    assert config.input_quant.num_bits == 8
    assert config.input_quant.dynamic is True
    assert config.weight_quant.strategy == "channel"
    assert raw == original


@pytest.fixture
def native_parallel(tmp_path, monkeypatch):
    from vllm.plugins import load_general_plugins
    load_general_plugins()
    from types import SimpleNamespace

    import torch
    import hcu_vllm_das.slimquant as implementation
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    # The standalone native table fixture has one serialized shard. Supply only
    # that public model-metadata boundary; device/backend/kernel paths stay real.
    metadata = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(split_ngram_parts=1)
        )
    )
    monkeypatch.setattr(
        implementation, "get_current_vllm_config_or_none", lambda: metadata
    )
    torch.cuda.set_device(0)
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"file://{tmp_path / 'dist-store'}",
            backend="nccl",
        )
        initialize_model_parallel(1, 1)
        init_workspace_manager(torch.device("cuda:0"))
        try:
            yield
        finally:
            reset_workspace_manager()
            cleanup_dist_env_and_memory()


native = pytest.mark.skipif(
    os.environ.get("HCU_SLIMQUANT_LIVE") != "1",
    reason="explicit live format validation",
)


@pytest.mark.hcu
@native
def test_packed_swiglu_saturation_and_changed_input_graph(native_parallel):
    """Unit weights and normalized sums make both projections analytically checkable."""
    from types import SimpleNamespace as NS

    import torch
    from hcu_vllm_das.slimquant_packed_aiter import SlimQuantPackedAiterExperts as Packed

    e, k, n, topk = 72, 4096, 2048, 8
    layer = NS(_slimquant_geometry=(e, k, n), _slimquant_ready=True)
    method = NS(_use_ep=False, _legacy_moec=None, _aiter_activation="silu", _rejected_prefill_rows=set())
    for alpha, limit in ((None, None), (None, 6.5), (None, 10.0), (1.702, 7.0)):
        method._gemm1_alpha = alpha
        method._gemm1_limit = limit
        Packed.prepare(method)
        if limit is None:
            method._prepared = method._prepare_weights(
                torch.full((e, 2*n, k//2), 0x11, device="cuda", dtype=torch.uint8),
                torch.full((e, k, n//2), 0x11, device="cuda", dtype=torch.uint8),
                w1_scale=torch.full((e, 2*n, 1), 1/k, device="cuda"),
                w2_scale=torch.full((e, k, 1), 1/n, device="cuda"),
                quant_type=method._quant_type, quant_dtype_a=torch.int8,
                dtype=torch.bfloat16, activation="silu", topk=topk, backend="auto",
            )
        for m in (1, 64):
            x = torch.full((m, k), 20.0, device="cuda", dtype=torch.bfloat16)
            ids = torch.arange(topk, device="cuda", dtype=torch.int32).repeat(m, 1)
            scores = torch.full((m, topk), 1/topk, device="cuda", dtype=torch.float32)
            gate = limit or 20.0
            expected = torch.full_like(x, gate * (gate + (alpha is not None)))
            eager = Packed.apply(method, layer, x, scores, ids)
            torch.testing.assert_close(eager, expected, rtol=0.015, atol=0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = Packed.apply(method, layer, x, scores, ids)
            for value in (2.0, -0.5, -20.0, 20.0):
                x.fill_(value)
                graph.replay()
                gate = min(value, limit) if limit is not None else value
                up = max(-limit, gate) if limit is not None else value
                if alpha is None:
                    ref = torch.nn.functional.silu(torch.tensor(gate)).item() * up
                else:
                    ref = gate * torch.sigmoid(torch.tensor(alpha * gate)).item() * (up + 1)
                torch.testing.assert_close(out, torch.full_like(x, ref), rtol=0.02, atol=1e-8)


@pytest.mark.hcu
@native
def test_prepared_ep_prefill_and_changed_input_graph(native_parallel):
    """Compare one long EP prefill against independent small native calls."""
    from types import SimpleNamespace as NS

    import torch
    from aiter import QuantType
    from aiter.fused_moe import fused_moe
    from aiter.fused_moe_layout import fused_moe_prepare_weights
    from hcu_vllm_das.slimquant_packed_aiter import SlimQuantPackedAiterExperts

    e, k, n, topk, rows = 64, 6144, 2048, 8, 8192
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(17)
    params = dict(quant_type=QuantType.per_Token, quant_dtype_a=torch.int8,
                  dtype=torch.bfloat16, activation="silu")
    w1, w2, prepared = fused_moe_prepare_weights(
        torch.randint(256, (e, 2*n, k//2), generator=gen, dtype=torch.uint8, device=dev),
        torch.randint(256, (e, k, n//2), generator=gen, dtype=torch.uint8, device=dev),
        w1_scale=torch.full((e, 2*n, 1), 0.002, device=dev),
        w2_scale=torch.full((e, k, 1), 0.002, device=dev),
        topk=topk, backend="auto", **params,
    )
    method = NS(_use_ep=True, _aiter_activation="silu", _provider=fused_moe, _quant_type=params["quant_type"], _gemm1_limit=None,
                _legacy_moec=None, _prepared=(w1, w2, prepared), _rejected_prefill_rows=set())
    # A non-identity expert map catches accidental double remapping on retries.
    layer = NS(_slimquant_geometry=(e, k, n), _slimquant_ready=True,
               expert_map=torch.arange(e, device=dev, dtype=torch.int32).roll(5))
    x = torch.randn(rows, k, device=dev, generator=gen, dtype=torch.bfloat16) * 0.3
    scores, indices = torch.randn(rows, e, device=dev, generator=gen).topk(topk, dim=1)
    weights, ids = scores.softmax(1), indices.int()

    def run():
        return SlimQuantPackedAiterExperts.apply(method, layer, x, weights, ids)

    def check(result):
        local = layer.expert_map[ids.long()]
        ref = torch.cat([
            fused_moe(a, w1, w2, b, i, prepared=prepared, **params)
            for a, b, i in zip(x.split(512), weights.split(512), local.split(512))
        ])
        assert ref.abs().max().item() > 0 and torch.isfinite(result).all().item()
        error = (result.float() - ref.float()).norm() / ref.float().norm()
        assert error.item() < 0.03

    check(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    x.neg_()
    ids.copy_(ids.roll(1, dims=0))
    graph.replay()
    check(result)


@pytest.mark.hcu
@native
@pytest.mark.parametrize("activation", ["bfloat16", "float16"])
def test_legacy_dense_official_loader_and_changed_input_graph(
    native_parallel, activation
):
    import torch
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.utils import weights_already_processed

    dtype = getattr(torch, activation)
    with torch.device("cuda:0"):
        layer = ReplicatedLinear(
            256,
            128,
            bias=False,
            params_dtype=dtype,
            quant_config=SlimQuantConfig.from_config(checkpoint_config(legacy=True)),
            prefix="model.layers.0.self_attn.q_a_proj",
        )
        # DeepSeek constructs its router without quant_config. It must retain
        # its BF16/FP16 storage rather than inherit the dense INT8 default.
        gate = GateLinear(256, 4, params_dtype=dtype, prefix="model.layers.3.mlp.gate")
    assert gate.weight.dtype == dtype
    assert isinstance(layer.quant_method, CompressedTensorsLinearMethod)
    weight = (torch.arange(128 * 256).reshape(128, 256) % 15 - 7).to(torch.int8)
    scales = (torch.arange(128).reshape(128, 1) % 4 + 1).float() / 256
    layer.weight.weight_loader(layer.weight, weight)
    layer.weight_scale.weight_loader(layer.weight_scale, scales)
    assert layer.weight_scale.dtype == torch.float32
    layer.quant_method.process_weights_after_loading(layer)
    expected = (layer.weight.data_ptr(), layer.weight.stride(), layer.weight_scale.data_ptr())
    with torch.device("meta"):
        restored = ReplicatedLinear(
            256,
            128,
            bias=False,
            params_dtype=dtype,
            quant_config=SlimQuantConfig.from_config(checkpoint_config(legacy=True)),
            prefix="model.layers.0.self_attn.q_a_proj",
        )
    restored.weight = layer.weight
    restored.weight_scale = layer.weight_scale
    with weights_already_processed():
        restored.quant_method.process_weights_after_loading(restored)
    assert (restored.weight.data_ptr(), restored.weight.stride(),
            restored.weight_scale.data_ptr()) == expected
    layer = restored
    x = torch.empty((3, 256), device="cuda:0", dtype=dtype)
    x.copy_(torch.linspace(-0.5, 0.5, 256, device="cuda:0"))
    layer(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, _ = layer(x)
    address = output.data_ptr()
    for shift in (0.0, 0.25, -0.125):
        x.copy_(torch.linspace(-0.5, 0.5, 256, device="cuda:0") + shift)
        graph.replay()
        # Independent CPU dynamic-token INT8 quantization and FP64 GEMM.
        values = x.cpu().double()
        input_scale = values.abs().amax(dim=-1, keepdim=True) / 127
        quantized = (values / input_scale).round().clamp(-127, 127)
        reference = (quantized * input_scale) @ (weight.double() * scales.double()).T
        torch.testing.assert_close(
            output.cpu().double(), reference, rtol=0.01, atol=0.002
        )
        assert output.data_ptr() == address


@pytest.mark.hcu
@native
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("activation", ["bfloat16", "float16"])
def test_public_int8_ple_method_preserves_scales_and_changed_input_graph(
    native_parallel,
    pinned,
    activation,
):
    import torch
    from torch.nn import functional as F
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.models.qwen4_exp.common.ngram_embedding import (
        Qwen4ExpPLEDeviceEmbedding,
        Qwen4ExpPLEEmbeddingMethod,
        Qwen4ExpPLEPinnedHostEmbedding,
    )

    prefix = "model.layers.0.ple.ple_embedding.ngram_embedding"
    config = SlimQuantConfig.from_config(checkpoint_config())
    from hcu_vllm_das.qwen4.ple import from_quant_config

    # The model plugin binds this selector in qwen4.model.
    method = from_quant_config(config, prefix)
    assert isinstance(method, Qwen4ExpPLEEmbeddingMethod)
    cls = Qwen4ExpPLEPinnedHostEmbedding if pinned else Qwen4ExpPLEDeviceEmbedding
    dtype = getattr(torch, activation)
    with torch.device("cuda:0"):
        layer = cls(
            16,
            3,
            params_dtype=dtype,
            padding_size=8,
            prefix=prefix,
            embedding_method=method,
            num_ngram_heads=2,
            max_total_tokens=4,
        )
    weight = (torch.arange(48).reshape(16, 3) % 17 - 8).to(torch.int8)
    # FP32 scales deliberately exceed BF16 scale storage precision.
    scales = (torch.arange(16).reshape(16, 1).float() + 1) * 0.01234567
    assert (
        layer.weight.dtype == torch.int8 and layer.weight_scale.dtype == torch.float32
    )
    layer.weight_scale.weight_loader(layer.weight_scale, scales, checkpoint_start=0)
    layer.weight.weight_loader(layer.weight, weight, checkpoint_start=0)
    method.process_weights_after_loading(layer)
    ids = torch.tensor([[0, 15], [1, 2]], device="cuda:0")
    lookup = layer.sync_lookup if pinned else layer
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        lookup(ids)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = lookup(ids)
    address = output.data_ptr()
    for values in ([[0, 15], [1, 2]], [[3, 4], [15, 0]]):
        ids.copy_(torch.tensor(values, device="cuda:0"))
        graph.replay()
        reference = F.embedding(torch.tensor(values), weight.float() * scales).to(dtype)
        torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
        assert output.data_ptr() == address


@pytest.mark.hcu
@native
@pytest.mark.parametrize("legacy", [False, True])
def test_packed_experts_enter_official_loader_with_standard_scale_units(
    native_parallel,
    legacy,
):
    import torch
    from hcu_vllm_das.slimquant import SlimQuantConfig, SlimQuantInt8Experts
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory

    with torch.device("cuda:0"):
        runner = FusedMoEFactory(
            num_experts=4,
            top_k=2,
            hidden_size=256,
            intermediate_size=128,
            params_dtype=torch.bfloat16,
            prefix="model.layers.0.mlp.experts",
            quant_config=SlimQuantConfig.from_config(checkpoint_config(legacy=legacy)),
        )
    experts = runner.routed_experts
    assert isinstance(experts.quant_method, SlimQuantInt8Experts)
    weights = []
    references = {}
    for name, shape in (("gate_up_proj", (4, 256, 128)), ("down_proj", (4, 256, 64))):
        packed = (
            torch.arange(torch.tensor(shape).prod().item(), dtype=torch.int64)
            .reshape(shape)
            .to(torch.int8)
        )
        scales = (
            torch.arange(1, shape[0] * shape[1] + 1)
            .reshape(shape[0], shape[1], 1)
            .float()
            / 4096
        )
        weights.extend([(f"{name}.weight_scale", scales), (name, packed)])
        unsigned = packed.to(torch.int16) % 256
        high = unsigned // 16
        low = unsigned % 16
        references[name] = (
            torch.stack(
                (
                    torch.where(high < 8, high, high - 16),
                    torch.where(low < 8, low, low - 16),
                ),
                -1,
            )
            .flatten(-2)
            .to(torch.int8),
            scales,
        )
    loaded = set(experts.load_weights(weights))
    assert loaded == {"w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"}
    for attr, name in (("w13", "gate_up_proj"), ("w2", "down_proj")):
        weight, scale = references[name]
        torch.testing.assert_close(
            getattr(experts, f"{attr}_weight").cpu(), weight, rtol=0, atol=0
        )
        torch.testing.assert_close(
            getattr(experts, f"{attr}_weight_scale").cpu(), scale * 16, rtol=0, atol=0
        )


@pytest.mark.hcu
@native
@pytest.mark.parametrize("legacy", [False, True])
def test_expert_scale_domain_matches_independent_moe_reference_and_graph(
    native_parallel,
    legacy,
):
    """The serialized scale is 1/16 of the canonical signed-INT4 scale."""
    import torch
    from torch.nn import functional as F
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory

    with torch.device("cuda:0"):
        runner = FusedMoEFactory(
            num_experts=4,
            top_k=2,
            hidden_size=256,
            intermediate_size=128,
            params_dtype=torch.bfloat16,
            prefix="model.layers.0.mlp.experts",
            quant_config=SlimQuantConfig.from_config(checkpoint_config(legacy=legacy)),
        )
    layer = runner.routed_experts
    # Fixed bytes have known alternating values: 0x12 -> [1,2], 0x34 -> [3,4].
    gate = torch.full((4, 256, 128), 0x12, dtype=torch.int8)
    down = torch.full((4, 256, 64), 0x34, dtype=torch.int8)
    scales = torch.arange(1, 5, dtype=torch.float32)[:, None, None] / 4096
    gate_scales = scales.expand(4, 256, 1).contiguous()
    down_scales = gate_scales.clone()
    original = gate_scales.clone()
    list(
        layer.load_weights(
            [
                ("gate_up_proj", gate),
                ("gate_up_proj.weight_scale", gate_scales),
                ("down_proj", down),
                ("down_proj.weight_scale", down_scales),
            ]
        )
    )
    layer.quant_method.process_weights_after_loading(layer)
    torch.testing.assert_close(gate_scales, original, rtol=0, atol=0)
    torch.testing.assert_close(down_scales, original, rtol=0, atol=0)
    x = torch.linspace(0.125, 0.5, 256, device="cuda:0", dtype=torch.bfloat16)
    x = x.repeat(3, 1)
    ids = torch.tensor([[0, 1], [1, 2], [2, 3]], device="cuda:0", dtype=torch.int32)
    routes = torch.tensor([[0.25, 0.75]] * 3, device="cuda:0")

    def apply():
        return layer.quant_method.apply(layer, x, routes, ids, None, None)

    apply()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = apply()
    address = output.data_ptr()
    for multiplier in (1.0, 0.5):
        x.copy_(torch.linspace(0.125, 0.5, 256, device="cuda:0") * multiplier)
        graph.replay()
        reference = torch.zeros((3, 256), dtype=torch.float64)
        for row in range(3):
            for route, expert in zip((0.25, 0.75), ids[row].tolist()):
                # Independent effective scale: serialized (expert+1)/4096
                # maps to canonical weights (expert+1)/256.
                effective = (expert + 1) / 256
                first = torch.tensor([1.0, 2.0], dtype=torch.float64).repeat(128)
                gate_value = x[row].cpu().double().dot(first * effective)
                activated = (F.silu(gate_value) * gate_value).repeat(128)
                second = torch.tensor([3.0, 4.0], dtype=torch.float64).repeat(64)
                reference[row] += route * activated.dot(second * effective)
        assert torch.isfinite(output).all()
        torch.testing.assert_close(
            output.cpu().double(), reference, rtol=0.01, atol=0.001
        )
        assert output.data_ptr() == address


@pytest.mark.parametrize("quantized", [False, True])
def test_per_row_ple_api_only_required_by_selected_quantized_table(monkeypatch, quantized):
    from types import SimpleNamespace

    from hcu_vllm_das import slimquant
    from vllm.models.qwen4_exp.common import ngram_embedding

    monkeypatch.delattr(
        ngram_embedding, "Qwen4ExpPLEPerRowEmbeddingMethod", raising=False,
    )
    raw = checkpoint_config()
    if not quantized:
        raw["mixed_precision"].pop("ngram_embedding")
    config = slimquant.SlimQuantConfig.from_config(raw)
    context = SimpleNamespace(model_config=SimpleNamespace(
        hf_text_config=SimpleNamespace(split_ngram_parts=2),
    ))
    monkeypatch.setattr(slimquant, "get_current_vllm_config_or_none", lambda: context)
    prefix = "model.layers.0.ple.ple_embedding.ngram_embedding"
    if quantized:
        import torch
        from hcu_vllm_das.qwen4.ple import Qwen4ExpPLEPerRowEmbeddingMethod

        method = config.get_embedding_method(prefix, object)
        assert type(method) is Qwen4ExpPLEPerRowEmbeddingMethod
        assert method.storage_dtype == torch.int8
    else:
        assert isinstance(
            config.get_embedding_method(prefix, object),
            ngram_embedding.Qwen4ExpPLEUnquantizedEmbeddingMethod,
        )


def test_explicit_aiter_uses_raw_packed_expert_provider(monkeypatch):
    from types import SimpleNamespace

    import hcu_vllm_das.slimquant as slimquant
    from hcu_vllm_das import slimquant_packed_aiter

    class ExpertLayer:
        moe_config = SimpleNamespace(moe_backend="aiter")

    prepared = []
    sentinel = SimpleNamespace(prepare=lambda: prepared.append(True))
    monkeypatch.setattr(slimquant, "RoutedExperts", ExpertLayer)
    monkeypatch.setattr(slimquant_packed_aiter, "SlimQuantPackedAiterExperts",
                        lambda cfg: sentinel)
    config = slimquant.SlimQuantConfig.from_config(checkpoint_config(legacy=True))
    assert config.get_quant_method(ExpertLayer(), "model.layers.0.mlp.experts") is sentinel
    assert prepared == [True]


def test_master_rollback_keeps_core_loader_and_disables_local_providers(monkeypatch):
    from types import SimpleNamespace as NS

    from hcu_vllm_das import slimquant
    from hcu_vllm_das.models.hy_v4_flash.aiter_fp8_moe import HYV4FlashAiterFP8Method
    from hcu_vllm_das.models.hy_v4_flash.aiter_w4a8_moe import HYV4FlashAiterW4A8Method

    class Experts:
        moe_config = NS(moe_backend="aiter")

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setattr(slimquant, "RoutedExperts", Experts)
    monkeypatch.setattr(slimquant, "SlimQuantInt8Experts", lambda *args: "Core")
    config = slimquant.SlimQuantConfig(checkpoint_config(legacy=True))
    layer, prefix = Experts(), "model.layers.0.mlp.experts"
    with pytest.raises(ValueError, match="VLLM_HCU_USE_CUSTOM_OPS=0"):
        config.get_quant_method(layer, prefix)
    with pytest.raises(ValueError, match="VLLM_HCU_USE_CUSTOM_OPS=0"):
        HYV4FlashAiterW4A8Method(layer.moe_config)
    with pytest.raises(ValueError, match="VLLM_HCU_USE_CUSTOM_OPS=0"):
        HYV4FlashAiterFP8Method(None, None, layer.moe_config)
    for backend in ("auto", "triton"):
        layer.moe_config.moe_backend = backend
        assert config.get_quant_method(layer, prefix) == "Core"


def test_packed_aiter_rejects_cpu_offload_before_expert_allocation(monkeypatch):
    from types import SimpleNamespace as NS

    from hcu_vllm_das import slimquant_packed_aiter

    cfg = NS(offload_config=NS(uva=NS(cpu_offload_gb=4),
                               prefetch=NS(offload_group_size=0)))
    monkeypatch.setattr(slimquant_packed_aiter, "get_current_vllm_config_or_none", lambda: cfg)
    with pytest.raises(ValueError, match="resident expert weights"):
        slimquant_packed_aiter.SlimQuantPackedAiterExperts(None)


@pytest.fixture
def packed_ep(monkeypatch):
    from types import SimpleNamespace as NS

    import torch
    from hcu_vllm_das import slimquant_packed_aiter as packed

    parallel = NS(pcp_size=1, dp_size=1, ep_size=2, tp_size=1, sp_size=1,
                  use_ep=True, enable_eplb=False,
                  all2all_backend="allgather_reducescatter")
    moe = NS(moe_parallel_config=parallel, num_local_experts=2, num_experts=4,
             experts_per_token=2, activation="silu", is_act_and_mul=True,
             moe_backend="aiter", in_dtype=torch.bfloat16)
    monkeypatch.setattr(packed, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(packed.lifecycle, "check_health", lambda: None)
    return packed, moe


@pytest.mark.parametrize("limit,supported", [(None, False), (6.5, True), (10, True), (6.5, False)])
def test_packed_aiter_passes_swiglu_limit_to_provider(packed_ep, monkeypatch, limit, supported):
    import sys
    from types import SimpleNamespace as NS
    from unittest.mock import create_autospec

    import torch

    packed, moe = packed_ep
    moe.swiglu_limit = limit
    method = packed.SlimQuantPackedAiterExperts(moe)
    provider = create_autospec(
        (lambda *args, gemm1_limit=None, **kwargs: None) if supported else
        (lambda *args, swiglu_limit=None, **kwargs: None)
    )
    monkeypatch.setitem(sys.modules, "aiter", NS(QuantType=NS(per_Token=object())))
    monkeypatch.setitem(sys.modules, "aiter.fused_moe", NS(fused_moe=provider))
    monkeypatch.setitem(sys.modules, "aiter.fused_moe_layout", NS(fused_moe_prepare_weights=object()))
    if limit is not None and not supported:
        with pytest.raises(RuntimeError, match="gemm1_limit"):
            method.prepare()
        return
    method.prepare()
    method._rejected_prefill_rows = set()
    prepared = NS(layout="marlin", decision=NS(family="moe_c"))
    method._prepared = (object(), object(), prepared)
    layer = NS(_slimquant_geometry=(2, 8, 4), _slimquant_ready=True, swiglu_limit=limit,
               expert_map=torch.tensor([-1, -1, 0, 1], dtype=torch.int32))
    x = NS(is_cuda=True, dtype=moe.in_dtype, ndim=2, shape=(1, 8), is_contiguous=lambda: True)
    monkeypatch.setattr(packed, "prepare_packed_provider_inputs", lambda *args: args)
    method.apply(layer, x, torch.ones(1, 2), torch.tensor([[2, 3]], dtype=torch.int32))
    provider.assert_called_once()
    kwargs = provider.call_args.kwargs
    if limit is None:
        assert "gemm1_limit" not in kwargs
    else:
        assert type(kwargs["gemm1_limit"]) is float and kwargs["gemm1_limit"] == limit


def test_packed_aiter_rejects_inconsistent_clamp_before_allocation(packed_ep):
    import torch

    packed, moe = packed_ep
    moe.swiglu_limit = 6.5
    layer = torch.nn.Module()
    layer.swiglu_limit = 7.0
    with pytest.raises(ValueError, match="swiglu_limit"):
        packed.SlimQuantPackedAiterExperts(moe).create_weights(layer, 2, 8, 4, torch.bfloat16)
    assert not list(layer.parameters())


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf"), True, False])
def test_packed_aiter_rejects_invalid_swiglu_limit(packed_ep, limit):
    packed, moe = packed_ep
    moe.swiglu_limit = limit
    with pytest.raises(ValueError, match="swiglu_limit"):
        packed.SlimQuantPackedAiterExperts(moe)


@pytest.mark.parametrize("name", ["swiglu_alpha", "swiglu_beta", "activation_situ_beta",
                                  "activation_situ_linear_beta"])
def test_packed_aiter_clamp_does_not_enable_other_overrides(packed_ep, name):
    packed, moe = packed_ep
    moe.swiglu_limit = 6.5
    setattr(moe, name, 0.5)
    with pytest.raises(ValueError, match="Packed SlimQuant requires"):
        packed.SlimQuantPackedAiterExperts(moe)


def test_packed_aiter_ep_loads_global_shards_into_local_slots(packed_ep):
    import torch

    packed, moe = packed_ep
    method = packed.SlimQuantPackedAiterExperts(moe)
    layer = torch.nn.Module()
    layer.register_buffer("expert_map", torch.tensor([-1, -1, 0, 1], dtype=torch.int32))
    loaded = []

    def core_weight_loader(param, shard, name, shard_id, expert_id, return_success):
        loaded.append((shard_id, expert_id, return_success))
        return True

    method.create_weights(layer, 2, 8, 4, torch.bfloat16, weight_loader=core_weight_loader)
    param = layer.w13_weight
    shard = torch.empty((4, 4), dtype=torch.int8)
    assert param.weight_loader(param, shard, "w13_weight", "w1", 0, True) is False
    assert param.weight_loader(param, shard, "w13_weight", "w1", 2, True) is True
    assert param.weight_loader(param, shard, "w13_weight", "w3", 3, True) is True
    assert loaded == [("w1", 2, True), ("w3", 3, True)]
    assert layer._slimquant_loaded["w13_weight"] == {(0, "w1"), (1, "w3")}


def test_packed_aiter_ep_maps_off_rank_routes_before_padding():
    import torch
    from hcu_vllm_das.slimquant_packed_aiter import map_packed_ep_expert_ids

    experts = torch.tensor([-1, -1, 0, 1], dtype=torch.int32)
    ids = torch.tensor([[0, 3], [2, -1], [1, 3]], dtype=torch.int32)
    mapped = map_packed_ep_expert_ids(ids, experts)
    assert mapped.dtype == torch.int32
    assert mapped.tolist() == [[-1, 1], [0, -1], [-1, 1]]


@pytest.mark.parametrize(
    ("dp_size", "use_ep", "backend", "supported"),
    [
        (4, True, "allgather_reducescatter", True),
        (4, False, "allgather_reducescatter", False),
        (4, True, "passthrough", False),
        (1, True, "allgather_reducescatter", True),
        (1, True, "passthrough", False),
        (1, True, "deepep_high_throughput", False),
        (1, False, "allgather_reducescatter", True),
        (1, False, "passthrough", True),
    ],
)
def test_packed_aiter_dp_requires_core_expert_dispatch(dp_size, use_ep, backend, supported):
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

    from hcu_vllm_das.slimquant_packed_aiter import SlimQuantPackedAiterExperts

    ep_size = 4 if use_ep else 1
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=dp_size,
        ep_size=ep_size,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=use_ep,
        all2all_backend=backend,
        enable_eplb=False,
    )
    moe = SimpleNamespace(
        moe_parallel_config=parallel,
        num_local_experts=512 // ep_size,
        num_experts=512,
        experts_per_token=10,
        activation="silu",
        is_act_and_mul=True,
        moe_backend="aiter",
    )

    if supported:
        method = SlimQuantPackedAiterExperts(moe)
        assert not method.supports_internal_mk
    else:
        with pytest.raises(ValueError, match="Packed SlimQuant requires"):
            SlimQuantPackedAiterExperts(moe)


def _w4_dir_mapper(**overrides):
    from hcu_vllm_das.slimquant import SlimQuantConfig

    raw = dict(quant_method="slimquant_w4a8", w4_dir=True, weight_bits=4, sym=True, group_size=-1)
    return SlimQuantConfig({**raw, **overrides}).get_checkpoint_weight_mapper()


@pytest.mark.parametrize("proj", ["gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"])
def test_w4_dir_preserves_all_signed_codes_and_channel_values(proj):
    import torch

    mapper = _w4_dir_mapper()
    prefix = f"model.layers.3.mlp.experts.12.{proj}"
    packed = torch.arange(256, dtype=torch.uint8).reshape(4, 64)
    scales = torch.tensor([[2**-20], [0.003], [0.125], [1.25]], dtype=torch.float16)
    source = [(prefix + ".scales", scales), (prefix + ".qweight", packed)]
    converted = dict(mapper.apply(iter(source)))
    weight, scale = converted[prefix + ".weight"], converted[prefix + ".weight_scale"]
    assert weight.dtype == torch.int8 and weight.shape == packed.shape
    assert scale.dtype == torch.float32 and torch.equal(scale, scales.float() / 16)
    # Decode the checkpoint low-first and the kernel's shifted INT8 lanes independently.
    expected = torch.tensor([((byte >> shift) + 8) % 16 - 8
                             for byte in range(256) for shift in (0, 4)]).reshape(4, 128)
    shifted = torch.stack((weight & -16, weight << 4), dim=-1).flatten(-2)
    assert torch.equal(shifted * scale, expected * scales.float())
    assert torch.equal(packed.flatten(), torch.arange(256, dtype=torch.uint8))
    replay = dict(mapper.apply(iter(converted.items())))
    assert replay.keys() == converted.keys()
    assert all(replay[k] is v for k, v in converted.items())


def test_w4_dir_preserves_unrelated_weights_and_core_ignores():
    import torch
    from hcu_vllm_das.slimquant import SlimQuantConfig

    tensor = torch.ones(2, 1, dtype=torch.uint8)
    other = [(f"model.mlp.{name}", tensor) for name in (
        "shared_experts.gate_proj.qweight", "experts.alias.up_proj.scales",
        "experts.2.down_proj.weight", "experts.2.gate_proj.weight_scale",
    )]
    ignored = ("model.mlp.experts.2.down_proj.g_idx", tensor)
    assert list(_w4_dir_mapper().apply(iter([ignored, *other]))) == other
    plain = SlimQuantConfig(checkpoint_config(legacy=True)).get_checkpoint_weight_mapper()
    raw = ("model.mlp.experts.2.down_proj.qweight", tensor)
    assert list(plain.apply(iter([ignored, raw]))) == [raw]


@pytest.mark.parametrize("suffix,dtype,shape", [
    ("qweight", "int8", (2, 4)), ("qweight", "uint8", (2, 2, 4)),
    ("scales", "float32", (2, 1)), ("scales", "float16", (2, 2)),
    ("scales", "float16", (2,)),
])
def test_w4_dir_rejects_malformed_expert_tensor(suffix, dtype, shape):
    import torch

    name = f"model.mlp.experts.2.down_proj.{suffix}"
    tensor = torch.ones(shape, dtype=getattr(torch, dtype))
    with pytest.raises(ValueError):
        list(_w4_dir_mapper().apply(iter([(name, tensor)])))


@pytest.mark.parametrize("invalid", [
    {"group_size": 128}, {"sym": False}, {"sym": 1}, {"weight_bits": 8},
])
def test_w4_dir_rejects_incompatible_declaration(invalid):
    with pytest.raises(ValueError, match="w4_dir"):
        _w4_dir_mapper(**invalid)


@pytest.mark.parametrize("invalid", [[-1], [True], ["4"], 3, "2,4"])
def test_invalid_int8_expert_layers(invalid):
    with pytest.raises(ValueError, match="moe_int8_layers"):
        _w4_dir_mapper(moe_int8_layers=invalid)


def test_mixed_expert_layers_follow_config_and_preserve_int8(monkeypatch):
    from types import SimpleNamespace as NS

    import torch
    from hcu_vllm_das import slimquant, slimquant_packed_aiter

    class Experts:
        moe_config = NS(moe_backend="aiter")

    monkeypatch.setattr(slimquant, "RoutedExperts", Experts)
    monkeypatch.setattr(slimquant, "CompressedTensorsW8A8Int8MoEMethod", lambda *a: "int8")
    monkeypatch.setattr(slimquant, "UnquantizedFusedMoEMethod", lambda *a: "ignored")
    w4 = NS(prepare=lambda: None)
    monkeypatch.setattr(slimquant_packed_aiter, "SlimQuantPackedAiterExperts", lambda cfg: w4)
    prefix = "model.layers.7.mlp.experts"
    config = slimquant.SlimQuantConfig(dict(w4_dir=True, weight_bits=4, sym=True, group_size=-1,
                                             moe_int8_layers=[2, 7, 14], ignore=[prefix]))
    assert config.get_quant_method(Experts(), prefix) == "ignored"
    assert config.get_quant_method(Experts(), "model.layers.2.mlp.experts") == "int8"
    draft = "model.layers.14.mtp_block.mlp.experts"
    assert config.get_quant_method(Experts(), draft) == "int8"
    assert config.get_quant_method(Experts(), "model.layers.12.mlp.experts") is w4
    weights = [(draft + ".2.w1.weight", torch.ones(3, 4, dtype=torch.int8)),
               (draft + ".2.w1.weight_scale", torch.ones(3, 1, dtype=torch.float32))]
    assert list(config.get_checkpoint_weight_mapper().apply(iter(weights))) == weights


@pytest.mark.parametrize("case,expected", [
    ("legacy", "split"),
    ("explicit_qkv", "split"),
    ("ignore_fused", "plain"),
    ("ignore_all", "plain"),
    ("low_rank", "int8"),
    ("explicit_all", "int8"),
    ("explicit_fused", "int8"),
    ("fused_with_shard", "int8"),
    ("fused_partial_ignore", "conflict"),
    ("wildcard", "split"),
    ("path_glob", "split"),
    ("regex", "split"),
    ("explicit_and_glob", "conflict"),
    ("glob_partial", "reject"),
    ("partial_qkv", "reject"),
    ("quantized_gate", "reject"),
])
def test_slimquant_kda_method_selection(case, expected):
    import torch
    from hcu_vllm_das.quantization.slimquant_kda import SplitProjection
    from hcu_vllm_das.slimquant import SlimQuantConfig, SlimQuantInt8Linear
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, UnquantizedLinearMethod

    parent = "language_model.model.layers.0.self_attn."
    fused = parent + "in_proj_qkvgfab"
    branches = ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj")
    names = [parent + name for name in branches]
    included = {"explicit_qkv": names[:3], "explicit_all": names, "explicit_fused": [fused],
                "fused_partial_ignore": [fused], "fused_with_shard": [fused, names[0]],
                "partial_qkv": names[:2], "quantized_gate": names[:4]}
    patterns = {"wildcard": ["*"], "path_glob": ["language_model.model.layers.*.self_attn.*"],
                "regex": [r"re:.*\.self_attn\..*"], "explicit_and_glob": ["*", fused],
                "glob_partial": ["*"]}
    included.update(patterns)
    raw = checkpoint_config(legacy=case not in included)
    if case in included:
        raw["mixed_precision"]["w8a8_include"]["modules"] = included[case]
        if case == "fused_partial_ignore":
            raw["ignore"] = [names[1]]
        elif case in patterns:
            if case == "regex":
                raw["ignore"] = names[3:]
            else:
                excluded = branches[4:] if case == "glob_partial" else branches[3:]
                raw["modules_to_not_convert"] = ["self_attn." + name for name in excluded]
    else:
        excluded = branches if case == "ignore_all" else branches[3:]
        raw["modules_to_not_convert"] = ["self_attn." + name for name in excluded]
        if case == "ignore_fused":
            raw["ignore"] = [fused]

    layer = object.__new__(MergedColumnParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.replicated_shard_id = 4
    layer.shard_ids = tuple(range(5 if case == "low_rank" else 6))
    layer.has_bias = False
    layer.params_dtype = torch.bfloat16
    cfg = SlimQuantConfig.from_config(raw)
    if expected == "conflict":
        with pytest.raises(ValueError, match="conflicts with ignored shards"):
            cfg.get_quant_method(layer, fused)
    elif expected == "reject":
        with pytest.raises(ValueError, match="Unsupported SlimQuant KDA branch precisions"):
            cfg.get_quant_method(layer, fused)
    else:
        methods = {"split": SplitProjection, "plain": UnquantizedLinearMethod, "int8": SlimQuantInt8Linear}
        assert type(cfg.get_quant_method(layer, fused)) is methods[expected]


@pytest.fixture
def kda_split(monkeypatch, request):
    """Use Core's real shard loaders. Replace device kernels only."""
    from types import SimpleNamespace

    import torch
    from hcu_vllm_das.quantization import slimquant_kda
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
        _KimiGDNMergedColumnParallelLinear,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_w8a8_int8 as scheme,
    )
    from vllm.model_executor.models.utils import WeightsMapper

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=2, rank_in_group=1))
    monkeypatch.setattr(scheme, "init_int8_linear_kernel", lambda **kwargs: object())
    if getattr(request, "param", None) == "dummy":
        runtime = SimpleNamespace(load_config=SimpleNamespace(load_format="dummy"))
        monkeypatch.setattr(slimquant_kda, "get_current_vllm_config_or_none", lambda: runtime)
    form = getattr(request, "param", None)
    mapped = form in ("literal", "anchored", "pattern")
    raw = checkpoint_config(legacy=not mapped)
    names = ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj")
    if mapped:
        targets = ["text.layers.1.self_attn." + n for n in names[:3]]
        if form == "anchored":
            targets = ["re:^" + re.escape(t) + "$" for t in targets]
        elif form == "pattern":
            targets = [r"re:^text\.layers\.\d+\.self_attn\.[qkv]_proj$"]
        raw["mixed_precision"]["w8a8_include"]["modules"] = targets
    raw["modules_to_not_convert"] = list(names[3:])
    cfg = SlimQuantConfig(raw)
    rename = WeightsMapper(orig_to_new_prefix={"text.": "text.model."})
    cfg.apply_vllm_mapper(rename)
    parent = "text.model.layers.1.self_attn."
    prefix = parent + "in_proj_qkvgfab"
    widths = [8, 8, 8, 8, 3, 2]
    layer = _KimiGDNMergedColumnParallelLinear(
        4, widths, replicated_shard_id=4, tp_size=2, bias=False, params_dtype=torch.bfloat16,
        quant_config=cfg, prefix=prefix, padding_size=2,
    )
    tensors = {}
    for i, (name, n) in enumerate(zip(names, widths)):
        key = "text.layers.1.self_attn." + name + ".weight"
        tensors[key] = (torch.arange(n * 4).reshape(n, 4) + i).to(
            torch.int8 if i < 3 else torch.bfloat16
        )
        if i < 3:
            tensors[key + "_scale"] = (torch.arange(n, dtype=torch.float32) + i + 1).view(n, 1)

    def load(entries):
        mapper = rename | cfg.get_checkpoint_weight_mapper()
        params = dict(layer.named_parameters())
        for key, value in mapper.apply(entries):
            param = params[key.removeprefix(prefix + ".")]
            param.weight_loader(param, value)

    return layer, tensors, load


@pytest.mark.parametrize("kda_split", [None, "literal", "anchored", "pattern"], indirect=True)
def test_kda_real_shard_loaders_and_precision(kda_split):
    import torch
    from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key

    layer, tensors, load = kda_split
    load(reversed(tensors.items()))
    layer.process_weights_after_loading()
    assert get_input_quant_key(layer) is None
    assert not any(hasattr(w, "shard_id") for w in tensors.values())
    assert not layer.qkv.pop_missing_shards() and not layer.fp_gate.pop_missing_shards()
    assert set(dict(layer.named_parameters())) == {"qkv.weight", "qkv.weight_scale", "fp_gate.weight"}
    for suffix in ("weight", "weight_scale"):
        src = [w[4:] for key, w in tensors.items() if key.endswith(suffix) and w.dtype != torch.bfloat16]
        assert torch.equal(getattr(layer.qkv, suffix), torch.cat(src))
    g, fa, b = [w for w in tensors.values() if w.dtype == torch.bfloat16]
    assert torch.equal(layer.fp_gate.weight[:-2], torch.cat((g[4:], fa, b[1:])))
    assert not layer.fp_gate.weight[-2:].count_nonzero()
    assert layer(torch.empty(0, 4, dtype=torch.bfloat16))[0].shape == (0, 22)


@pytest.mark.parametrize("omit", range(9))
def test_kda_each_original_tensor_required_on_next_load(kda_split, omit):
    layer, tensors, load = kda_split
    load(tensors.items())
    layer.process_weights_after_loading()
    del tensors[list(tensors)[omit]]
    load(tensors.items())
    with pytest.raises(ValueError, match="Incomplete mixed projection"):
        layer.process_weights_after_loading()


def test_kda_bad_shards_and_duplicate_rejected_before_copy(kda_split):
    import torch

    layer, tensors, load = kda_split
    key, q = next(iter(tensors.items()))
    load([(key, q)])
    before = layer.qkv.weight.clone()
    for value in (q.float(), torch.cat((q, q[:1])), q[:, :-1]):
        with pytest.raises(ValueError, match="Invalid mixed projection"):
            load([(key, value)])
    with pytest.raises(ValueError, match="Duplicate mixed projection"):
        load([(key, -q)])
    assert torch.equal(before, layer.qkv.weight)


def test_kda_scope_and_plan_trace(kda_split):
    import torch

    layer, tensors, load = kda_split
    mapper = layer.quant_config.get_checkpoint_weight_mapper()
    key, q = next(iter(tensors.items()))
    full = key.replace("text.", "text.model.")
    for outsider in ("draft." + full, full.replace("layers.1", "layers.2"), full + "_other"):
        assert list(mapper.apply([(outsider, q)])) == [(outsider, q)]
    (mapped, shard), = mapper.apply([(full, q)])
    assert shard.shard_id == 0 and mapped.endswith(".in_proj_qkvgfab.qkv.weight")
    assert shard.data_ptr() == q.data_ptr()
    trace = q.to("meta")
    (_, meta), = mapper.apply([(full, trace)])
    assert meta.device.type == "meta" and meta is not trace
    assert list(mapper.apply([(mapped, shard)])) == [(mapped, shard)]


@pytest.mark.parametrize("kda_split", ["dummy"], indirect=True)
def test_kda_dummy_only_exempts_cold_start(kda_split, monkeypatch):
    from hcu_vllm_das.quantization import slimquant_kda

    layer, _, _ = kda_split
    monkeypatch.setattr(slimquant_kda, "get_current_vllm_config_or_none", lambda: None)
    layer.process_weights_after_loading()
    with pytest.raises(ValueError, match="Incomplete mixed projection"):
        layer.process_weights_after_loading()


def test_kda_restart_after_interrupted_transfer(kda_split):
    layer, tensors, load = kda_split
    load([next(iter(tensors.items()))])
    layer.quant_method.validate_weight_update(layer, operation="weight_transfer")
    load(tensors.items())
    layer.process_weights_after_loading()


def test_kda_preprocessed_does_not_bypass_partial_raw_load(kda_split, monkeypatch):
    from hcu_vllm_das.quantization import slimquant_kda

    layer, tensors, load = kda_split
    monkeypatch.setattr(slimquant_kda, "is_weights_pre_processed", lambda: True)
    layer.process_weights_after_loading()
    load([next(iter(tensors.items()))])
    with pytest.raises(ValueError, match="Incomplete mixed projection"):
        layer.process_weights_after_loading()


@pytest.mark.parametrize("omit", [None, "k_proj.weight_scale", "f_a_proj.weight", "qkv", "all"])
def test_kda_layerwise_reload_validates_children_after_finalize(kda_split, monkeypatch, omit):
    import torch
    from vllm.model_executor.model_loader.reload import (
        finish_reload, record_metadata_for_reloading, start_reload,
    )
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    layer, tensors, load = kda_split
    for child in (layer.qkv, layer.fp_gate):
        monkeypatch.setattr(child.quant_method, "process_weights_after_loading", lambda layer: None)
    record_metadata_for_reloading(layer)
    load(tensors.items())
    finalize_model_weights(layer)
    before = layer.qkv.weight.clone()
    start_reload(layer)
    assert layer.qkv.weight.is_meta
    for key, value in tensors.items():
        if omit == "all" or (omit == "qkv" and value.dtype != torch.bfloat16):
            continue
        if omit and key.endswith("." + omit):
            continue
        load([(key, -value)])
    if omit:
        with pytest.raises(ValueError, match="Incomplete mixed projection"):
            finish_reload(layer, None, torch.device("cpu"))
    else:
        finish_reload(layer, None, torch.device("cpu"))
        assert torch.equal(layer.qkv.weight, -before)


@pytest.fixture
def situ_layer(monkeypatch):
    from types import SimpleNamespace as NS

    import torch
    from hcu_adapter.bridges import vllm_model_load
    from hcu_vllm_das import slimquant
    from hcu_vllm_das.moe import slimquant_situ

    layer = object.__new__(slimquant.RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = NS(
        moe_backend="auto", activation="situ", activation_situ_beta=2.5,
        activation_situ_linear_beta=13., num_experts=2, num_local_experts=2,
        num_logical_experts=2, experts_per_token=2, in_dtype=torch.bfloat16,
        is_act_and_mul=True, has_bias=False, is_lora_enabled=False,
        has_hash_routing=False, swiglu_limit=None, swiglu_beta=None, swiglu_alpha=None,
        hidden_dim=8, hidden_dim_unpadded=8,
        intermediate_size_per_partition=4, intermediate_size_per_partition_unpadded=4,
        tp_rank=1, tp_shard_with_padding=False,
        moe_parallel_config=NS(tp_size=2, use_ep=False, enable_eplb=False, sp_size=1,
                               dp_size=1, pcp_size=1, all2all_backend="allgather_reducescatter"),
    )
    layer.quant_config = slimquant.SlimQuantConfig(checkpoint_config(legacy=True))
    layer.apply_router_weight_on_input = False
    layer.shared_expert_online_loader = None
    layer.global_num_experts = 2
    layer.expert_map_manager = NS(num_fused_shared_experts=0, map_global_to_local=lambda idx: idx)
    cfg = NS(load_config=NS(load_format="auto"), offload_config=NS(
        uva=NS(cpu_offload_gb=0), prefetch=NS(offload_group_size=0)))
    monkeypatch.setattr(slimquant_situ, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(vllm_model_load, "model_mutation_guard_unavailable_reason", lambda cfg: None)
    monkeypatch.setattr(slimquant, "SlimQuantInt8Experts", lambda *args: "fallback")
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    return layer, cfg, slimquant_situ


@pytest.mark.parametrize("case", [
    "off", "explicit", "silu", "legacy_worker", "missing_provider", "bias", "router_input",
    "offload", "dummy", "ipc_cache", "eplb", "ep_too_few", "deepep", "sp", "pcp",
    "odd_logical", "odd_padded", "hidden_pad", "short_storage", "weight_transfer",
])
def test_situ_skips_incompatible_route_before_provider_import(situ_layer, monkeypatch, case):
    from hcu_adapter.bridges import vllm_model_load

    layer, config, impl = situ_layer
    moe = layer.moe_config
    p = moe.moe_parallel_config
    monkeypatch.setattr(impl, "_provider", lambda: pytest.fail("unexpected BoltOps lookup"))
    if case == "off":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    elif case == "explicit":
        moe.moe_backend = "triton"
    elif case == "silu":
        moe.activation = "silu"
    elif case == "legacy_worker":
        monkeypatch.setattr(vllm_model_load, "validate_model_weight_update", None)
    elif case == "missing_provider":
        monkeypatch.setattr(impl, "_provider", lambda: None)
    elif case == "bias":
        moe.has_bias = True
    elif case == "router_input":
        layer.apply_router_weight_on_input = True
    elif case == "offload":
        config.offload_config.uva.cpu_offload_gb = 1
    elif case in ("dummy", "ipc_cache"):
        config.load_config.load_format = case
    elif case == "eplb":
        p.enable_eplb = True
    elif case == "ep_too_few":
        p.use_ep = True
        moe.num_local_experts = 1
    elif case == "deepep":
        p.use_ep, p.all2all_backend = True, "deepep_low_latency"
    elif case == "sp":
        p.sp_size = 2
    elif case == "pcp":
        p.pcp_size = 2
    elif case == "odd_logical":
        moe.intermediate_size_per_partition_unpadded = 3
    elif case == "odd_padded":
        moe.intermediate_size_per_partition = 5
    elif case == "hidden_pad":
        moe.hidden_dim = 10
    elif case == "weight_transfer":
        config.weight_transfer_config = object()
    elif case == "short_storage":
        moe.intermediate_size_per_partition = 2
    assert layer.quant_config.get_quant_method(layer, "model.layers.1.mlp.experts") == "fallback"


@pytest.mark.parametrize("beta,linear", [
    (None, 2), (True, 25), (0, None), (-1, 2), (float("nan"), 3), (2, 0), (2, float("inf")),
])
def test_situ_rejects_invalid_activation(situ_layer, beta, linear):
    layer, _, impl = situ_layer
    layer.moe_config.activation_situ_beta = beta
    layer.moe_config.activation_situ_linear_beta = linear
    with pytest.raises(ValueError, match="activation parameters"):
        impl.select_packed_situ(layer)


@pytest.mark.parametrize("linear", [None, 13.])
@pytest.mark.parametrize("padded", [4, 6])
def test_situ_packed_core_slices_and_weight_lifetime(situ_layer, monkeypatch, linear, padded):
    import torch

    layer, _, impl = situ_layer
    layer.moe_config.activation_situ_linear_beta = linear
    layer.moe_config.intermediate_size_per_partition = padded
    calls = []

    def provider(x, w1, w2, scores, ids, **kwargs):
        calls.append((x, scores, ids, kwargs))
        return x

    monkeypatch.setattr(impl, "_provider", lambda: provider)
    method = layer.quant_config.get_quant_method(layer, "model.layers.1.mlp.experts")
    assert isinstance(method, impl.PackedSituExperts)
    layer.quant_method = method
    method.create_weights(layer, 2, 8, padded, torch.bfloat16, weight_loader=layer.weight_loader)
    pointers = [p.data_ptr() for p in layer.parameters()]
    for expert in range(2):
        for shard, value in (("w3", 3), ("w2", 2), ("w1", 1)):
            name = ("w2" if shard == "w2" else "w13") + "_weight"
            for scale in (True, False):
                key = name + ("_scale" if scale else "")
                param = getattr(layer, key)
                data = torch.full((8, 1 if scale else 4), value, dtype=param.dtype)
                if shard != "w2":
                    data[:4] = -1
                elif not scale:
                    data[:, :2] = -1
                param.weight_loader(param, data, key, shard, expert)
                with pytest.raises(ValueError, match="Duplicate"):
                    param.weight_loader(param, data, key, shard, expert)
    method.process_weights_after_loading(layer)
    method.process_weights_after_loading(layer)
    assert [p.data_ptr() for p in layer.parameters()] == pointers
    assert layer.w13_weight.shape == (2, 2*padded, 4)
    assert layer.w2_weight.shape == (2, 8, padded//2)
    for half, value in enumerate((1, 3)):
        weights = layer.w13_weight.chunk(2, dim=1)[half]
        scales = layer.w13_weight_scale.chunk(2, dim=1)[half]
        assert torch.all(weights[:, :4] == value) and torch.all(scales[:, :4] == 16*value)
        assert not weights[:, 4:].count_nonzero()
    assert torch.all(layer.w2_weight_scale == 32)
    assert torch.all(layer.w2_weight[:, :, :2] == 2)
    assert not layer.w2_weight[:, :, 2:].count_nonzero()
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    x[1].fill_(float("nan"))
    ids = torch.tensor([[1, -1], [-1, -1]], dtype=torch.int32)
    scores = torch.ones(2, 2)
    assert layer.forward_modular(x[:0], scores[:0], ids[:0]).shape == (0, 8)
    layer.forward_modular(x, scores, ids)
    (clean, probs, indices, options), = calls
    assert not clean[1].count_nonzero() and not probs[1].count_nonzero()
    assert indices[0].tolist() == [1, 0] and probs[0].tolist() == [1., 0.]
    assert options["activation"] == "situ" and options["activation_situ_beta"] == 2.5
    assert options["activation_situ_linear_beta"] == linear
    assert options["w1_scale"].data_ptr() == layer.w13_weight_scale.data_ptr()
    with pytest.raises(RuntimeError, match="weight_transfer"):
        method.validate_weight_update(layer, operation="weight_transfer")
    layer.w2_weight = torch.nn.Parameter(layer.w2_weight.clone(), requires_grad=False)
    with pytest.raises(RuntimeError, match="parameters changed"):
        layer.forward_modular(x, scores, ids)


@pytest.fixture
def latent_mapper(monkeypatch):
    from types import SimpleNamespace as NS

    import torch
    from hcu_vllm_das import slimquant
    from vllm.model_executor.layers.linear import ReplicatedLinear

    def linear(name):
        obj = object.__new__(ReplicatedLinear)
        torch.nn.Module.__init__(obj)
        obj.prefix = "text.layers.1.mlp." + name
        obj.quant_method = slimquant.UnquantizedLinearMethod()
        obj.weight = torch.nn.Parameter(torch.empty(2, 3, dtype=torch.bfloat16))
        return obj

    config = checkpoint_config(legacy=True)
    config["ignore"] = ["text.layers.1.mlp.keep"]
    quant = slimquant.SlimQuantConfig(config)
    quant._source_prefixes = {"encoder.": "text."}
    inputs = linear("compress")
    outputs = torch.nn.ModuleList([linear("expand"), linear("keep"), linear("native")])
    outputs[-1].weight_scale = torch.ones(2, 1)
    runner = NS(routed_experts=NS(quant_config=quant), routed_input_transform=inputs,
                routed_output_transform=outputs)
    ctx = NS(compilation_config=NS(static_all_moe_layers=["x"],
                                   static_forward_context={"x": runner}))
    monkeypatch.setattr(slimquant, "get_current_vllm_config_or_none", lambda: ctx)
    return quant, runner


@pytest.mark.parametrize("switch", ["0", "1"])
@pytest.mark.parametrize("root", ["encoder", "text"])
@pytest.mark.parametrize("first", [True, False])
def test_latent_slimquant_converts_only_active_dense_targets(latent_mapper, monkeypatch, switch, root, first):
    import torch

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", switch)
    quant, runner = latent_mapper
    mapper = quant.get_checkpoint_weight_mapper()
    stem = root + ".layers.1.mlp."
    matrix = torch.arange(-3, 3, dtype=torch.int8).reshape(2, 3)
    scale = torch.tensor([[0.03125], [1.25]], dtype=torch.float32)
    keys = [stem + name + ".weight" for name in ("compress", "expand")]
    parts = [(keys[0], matrix), (keys[1] + "_scale", scale),
             (keys[0] + "_scale", scale), (keys[1], matrix)]
    untouched = [(stem + "native.weight", matrix), (stem + "keep.weight", matrix),
                 ("other." + keys[0], matrix), (keys[0].replace("layers.1", "layers.4"), matrix)]
    result = dict(mapper.apply((parts if first else parts[::-1]) + untouched))
    assert len(result) == 6
    for key in keys:
        assert torch.equal(result[key], (matrix.float() * scale).bfloat16())
        assert result[key].dtype == torch.bfloat16
    assert all(result[key] is value for key, value in untouched)
    runner.routed_experts.quant_config = object()
    assert dict(quant.get_checkpoint_weight_mapper().apply(parts))[keys[0]] is matrix


@pytest.mark.parametrize("case", ["missing", "repeat", "alias", "shape", "dtype", "floating"])
def test_latent_slimquant_rejects_partial_or_conflicting_data(latent_mapper, case):
    import torch

    mapper = latent_mapper[0].get_checkpoint_weight_mapper()
    name = "text.layers.1.mlp.expand.weight"
    weight = torch.ones(2, 3, dtype=torch.int8)
    scale = torch.ones(2, 1)
    items = [(name, weight), (name + "_scale", scale)]
    if case == "missing":
        items.pop()
    elif case == "repeat":
        items += items
    elif case == "alias":
        items += [(k.replace("text.", "encoder."), t) for k, t in items]
    elif case == "shape":
        items[-1] = (name + "_scale", torch.ones(1))
    elif case == "dtype":
        items[-1] = (name + "_scale", scale.half())
    else:
        items[0] = (name, weight.bfloat16())
    with pytest.raises(ValueError):
        list(mapper.apply(items))
    dense = weight.bfloat16()
    assert dict(mapper.apply([(name, dense)]))[name] is dense


def test_latent_transfer_skips_unrelated_slimquant_models(latent_mapper):
    from types import SimpleNamespace as NS

    from hcu_vllm_das import slimquant
    from hcu_vllm_das.quantization.channel_projections import uses_latent_transfer

    quant, runner = latent_mapper
    cfg = slimquant.get_current_vllm_config_or_none()
    cfg.quant_config = quant
    cfg.weight_transfer_config = object()
    ctx = NS(vllm_config=cfg)
    assert uses_latent_transfer(ctx)
    assert not hasattr(runner, "_hcu_projection_update")
    del runner.routed_input_transform, runner.routed_output_transform
    assert not uses_latent_transfer(ctx)
    cfg.compilation_config.static_all_moe_layers.clear()
    assert not uses_latent_transfer(ctx)


@pytest.mark.parametrize("scale_first", [True, False])
@pytest.mark.parametrize("abort", [True, False])
def test_latent_slimquant_transfer_is_scoped_to_one_update(latent_mapper, scale_first, abort):
    from types import SimpleNamespace as NS

    import torch
    from hcu_vllm_das import slimquant
    from hcu_vllm_das.quantization.channel_projections import bind_latent_transfer, uses_latent_transfer

    quant, runner = latent_mapper
    cfg = slimquant.get_current_vllm_config_or_none()
    cfg.quant_config = quant
    calls = []
    model = NS(_hcu_ple_weight_update=calls.append)
    context = NS(worker=NS(model_runner=NS(get_model=lambda: model)), vllm_config=cfg)
    assert not uses_latent_transfer(context)
    cfg.weight_transfer_config = object()
    assert uses_latent_transfer(context)
    bind_latent_transfer(context)
    bind_latent_transfer(context)
    update = model._hcu_ple_weight_update
    quant.is_quantized_linear = lambda name: pytest.fail(f"Repeated lookup for {name}")
    key = "text.layers.1.mlp.compress.weight"
    weight = torch.full((2, 3), -5, dtype=torch.int8)
    scales = torch.tensor([[.25], [.5]], dtype=torch.float32)
    parts = [(key, weight), (key + "_scale", scales)]
    if scale_first:
        parts.reverse()

    def receive(items):
        return list(quant.get_checkpoint_weight_mapper().apply(items))

    update("start")
    if abort:
        assert not receive(parts[:1])
        with pytest.raises(ValueError, match="Incomplete"):
            update("validate")
        update("abort")
        update("start")
    assert receive([(name, tensor.to("meta")) for name, tensor in parts])[0][1].is_meta
    expected = (weight.float() * scales).bfloat16()
    assert not receive(parts[:1])
    parts[0][1].zero_()
    (name, result), = receive(parts[1:])
    assert name == key and torch.equal(result, expected)
    update("validate")
    update("end")
    assert runner._hcu_projection_update.state is None
    assert calls == (["start", "validate", "abort"] if abort else []) + ["start", "validate", "end"]
