# SPDX-License-Identifier: Apache-2.0
"""Checkpoint and native IPC admission contracts for GLM-5.3 preload."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.model_loader.weight_cache.protocol import check_ipc_quant_support

from hcu_vllm_das.quantization.glm53_preload import (
    LOAD_FORMAT,
    RAW_LOAD_FORMAT,
    Glm53PreloadConfig,
    Glm53RawExperts,
    translate_weights,
)

PREFIX = "model.language_model.layers."


def test_target_and_mtp_expert_bytes_retained():
    target = f"{PREFIX}3.mlp.experts.0.gate_proj"
    mtp = f"{PREFIX}45.mlp.experts.287.down_proj"
    pack = torch.empty((2048, 2048), dtype=torch.uint8)
    packed_scale = torch.empty((2048, 1), dtype=torch.float16)
    int8 = torch.empty((4096, 2048), dtype=torch.int8)
    scale = torch.empty((4096, 1), dtype=torch.float32)
    out = dict(translate_weights([
        (f"{target}.qweight", pack), (f"{target}.scales", packed_scale),
        (f"{mtp}.weight", int8), (f"{mtp}.weight_scale", scale),
    ]))
    assert out[f"{target}.weight"] is pack
    assert out[f"{target}.weight_scale"] is packed_scale
    assert out[f"{mtp}.weight"] is int8
    assert out[f"{mtp}.weight_scale"] is scale


@pytest.mark.parametrize("projection", ["q_proj", "kv_b_proj"])
def test_dense_linear_translation_with_reversed_pair(projection):
    prefix = f"{PREFIX}0.self_attn.{projection}"
    packed = torch.tensor([[2, -3], [4, -6]], dtype=torch.int8)
    scale = torch.tensor([[0.5], [0.25]], dtype=torch.float32)
    output = list(translate_weights([(f"{prefix}.weight_scale", scale), (f"{prefix}.weight", packed)]))
    assert len(output) == 1
    assert output[0][0] == f"{prefix}.weight"
    torch.testing.assert_close(
        output[0][1], torch.tensor([[1, -1.5], [1, -1.5]], dtype=torch.bfloat16)
    )
    with pytest.raises(ValueError, match="unpaired"):
        list(translate_weights([(f"{prefix}.weight", packed)]))
    with pytest.raises(ValueError, match="per-channel"):
        list(translate_weights([(f"{prefix}.weight", packed), (f"{prefix}.weight_scale", scale.T)]))


def test_bf16_kv_b_projection_is_preserved():
    name = f"{PREFIX}0.self_attn.kv_b_proj.weight"
    weight = torch.empty((2, 2), dtype=torch.bfloat16)
    [(loaded_name, loaded_weight)] = translate_weights([(name, weight)])
    assert loaded_name == name
    assert loaded_weight is weight


@pytest.mark.parametrize("mtp", [False, True])
def test_raw_expert_shape_and_native_ipc_admission(mtp):
    moe = SimpleNamespace()
    layer = nn.Module()
    layer.quant_method = Glm53RawExperts(moe, mtp=mtp)
    layer.quant_method.create_weights(layer, 1, 4096, 256, torch.bfloat16,
                                      weight_loader=lambda *args: None)
    assert layer.w13_weight.shape == (1, 512, 4096 if mtp else 2048)
    assert layer.w2_weight.shape == (1, 4096, 256 if mtp else 128)
    assert layer.w13_weight.dtype == (torch.int8 if mtp else torch.uint8)
    assert layer.w13_weight_scale.dtype == (torch.float32 if mtp else torch.float16)
    check_ipc_quant_support(layer)
    with pytest.raises(RuntimeError, match="serving quantization"):
        layer.quant_method.apply(layer, None, None, None, None, None)


def test_refuses_incompatible_checkpoint_config():
    with pytest.raises(ValueError, match="audited"):
        Glm53PreloadConfig.from_config({"quant_method": "slimquant_w4a8"})


@pytest.mark.parametrize("mtp", [False, True])
def test_native_expert_loader_owns_tp_slice(mtp):
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    tp_size, tp_rank = 8, 7
    hidden, intermediate = 4096, 2048
    local = intermediate // tp_size
    width = 1 if mtp else 2
    dtype = torch.int8 if mtp else torch.uint8
    scale_dtype = torch.float32 if mtp else torch.float16
    expert = RoutedExperts.__new__(RoutedExperts)
    nn.Module.__init__(expert)
    expert.moe_config = SimpleNamespace(
        num_experts=1, tp_rank=tp_rank, tp_size=tp_size,
        is_act_and_mul=True, tp_shard_with_padding=False,
        moe_parallel_config=SimpleNamespace(tp_size=tp_size),
    )
    expert.expert_map_manager = SimpleNamespace(
        num_fused_shared_experts=0, map_global_to_local=lambda index: index,
    )
    expert.quant_config = Glm53PreloadConfig()
    expert.quant_method = Glm53RawExperts(expert.moe_config, mtp=mtp)
    expert._fused_shared_expert_quantizer = None
    expert.layer_name = "model.layers.45.mlp.experts" if mtp else "language_model.model.layers.3.mlp.experts"
    expert.quant_method.create_weights(
        expert, 1, hidden, local, torch.bfloat16, weight_loader=expert.weight_loader,
    )

    generator = torch.Generator().manual_seed(77)
    start = local * tp_rank
    for shard_id in ("w1", "w3", "w2"):
        down = shard_id == "w2"
        n, k = (hidden, intermediate) if down else (intermediate, hidden)
        weight = torch.randint(0, 128, (n, k // width), dtype=dtype, generator=generator)
        scale = torch.rand((n, 1), dtype=scale_dtype, generator=generator)
        stem = "w2" if down else "w13"
        for suffix, value in (("weight", weight), ("weight_scale", scale)):
            name = f"{stem}_{suffix}"
            assert expert.weight_loader(
                getattr(expert, name), value, name, shard_id, 0, return_success=True,
            )
        if down:
            assert torch.equal(expert.w2_weight[0], weight[:, start // width:])
            assert torch.equal(expert.w2_weight_scale[0], scale)
        else:
            offset = 0 if shard_id == "w1" else local
            assert torch.equal(expert.w13_weight[0, offset:offset + local], weight[start:])
            assert torch.equal(expert.w13_weight_scale[0, offset:offset + local], scale[start:])


def test_preload_dense_linear_has_an_explicit_native_method():
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    linear = LinearBase.__new__(LinearBase)
    nn.Module.__init__(linear)
    method = Glm53PreloadConfig().get_quant_method(linear, "language_model.model.layers.0.mlp.gate_up_proj")
    assert isinstance(method, UnquantizedLinearMethod)
    assert method.supports_pre_processed_weights


@pytest.mark.parametrize("load_format,pack_hipc", [(LOAD_FORMAT, True), (RAW_LOAD_FORMAT, False)])
def test_nested_text_and_mtp_resolve_separate_expert_storage(monkeypatch, load_format, pack_hipc):
    from hcu_vllm_das.quantization import glm53_preload
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    layer = RoutedExperts.__new__(RoutedExperts)
    nn.Module.__init__(layer)
    layer.moe_config = SimpleNamespace()
    hf_config = SimpleNamespace(model_type="glm5_next_text")
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        load_config=SimpleNamespace(load_format=load_format),
    )
    monkeypatch.setattr(glm53_preload, "get_current_vllm_config", lambda: vllm_config)
    config = Glm53PreloadConfig()
    target = config.get_quant_method(layer, "language_model.model.layers.3.mlp.experts")
    assert not target.mtp
    assert target.pack_hipc is pack_hipc
    hf_config.model_type = "glm5_next_mtp"
    draft = config.get_quant_method(layer, "model.layers.45.mlp.experts")
    assert draft.mtp


def test_mtp_iterates_layer_45_and_aliases_the_shared_embedding(monkeypatch):
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.models.glm5next.common.mtp import Glm5NextMTP
    from hcu_vllm_das.quantization.glm53_preload import Glm53PreloadLoader

    embed = torch.empty((5, 4096), dtype=torch.bfloat16, device="meta")
    mtp_layer = f"{PREFIX}45.enorm.weight"
    mtp_weight = torch.empty(4096, dtype=torch.bfloat16, device="meta")
    target_only = (f"{PREFIX}0.input_layernorm.weight", mtp_weight)
    entries = [(f"{PREFIX.removesuffix('layers.')}embed_tokens.weight", embed),
               target_only, (mtp_layer, mtp_weight)]
    monkeypatch.setattr(DefaultModelLoader, "get_all_weights", lambda *args: iter(entries))
    quant = dict(quant_method="slimquant_w4a8", weight_bits=4, group_size=-1, sym=True,
                 w4_dir=True, moe_int8_layers=[45])
    config = SimpleNamespace(hf_config=SimpleNamespace(model_type="glm5_next_mtp",
                                                       quantization_config=quant),
                             hf_text_config=SimpleNamespace(vocab_size=5))
    loader = Glm53PreloadLoader.__new__(Glm53PreloadLoader)
    weights = dict(loader.get_all_weights(config, None))
    alias = f"{PREFIX}45.embed_tokens.weight"
    assert set(weights) == {alias, mtp_layer}
    assert weights[alias] is embed
    native_name = alias.replace("model.language_model.", "model.", 1)
    assert Glm5NextMTP._rewrite_spec_layer_name(None, 45, native_name) == "model.embed_tokens.weight"

    config.hf_config.model_type = "glm5_next"
    weights = dict(loader.get_all_weights(config, None))
    assert set(weights) == {name for name, _ in entries}
    assert alias not in weights


def test_mtp_rejects_missing_or_separately_saved_embeddings():
    from hcu_vllm_das.quantization.glm53_preload import _draft_checkpoint_weights

    with pytest.raises(ValueError, match="no shared embedding"):
        list(_draft_checkpoint_weights([], 5))
    with pytest.raises(ValueError, match="separate"):
        list(_draft_checkpoint_weights([
            (f"{PREFIX}45.embed_tokens.weight", torch.empty(1)),
        ], 5))


def test_duplicate_expert_tensor_is_rejected():
    name = f"{PREFIX}3.mlp.experts.0.gate_proj.qweight"
    weight = torch.empty((2048, 2048), dtype=torch.uint8)
    with pytest.raises(ValueError, match="duplicate GLM-5.3 expert tensor"):
        list(translate_weights([(name, weight), (name, weight)]))


@pytest.mark.parametrize("shape", [(1, 31, 16), (1, 32, 0)])
def test_hipc_rejects_invalid_tiles_before_the_vendor_call(shape):
    from unittest.mock import Mock

    from hcu_vllm_das.quantization.glm53_packed_w4a8 import pack_glm53_hipc

    weight = torch.empty(shape, dtype=torch.uint8)
    scale = torch.empty((*shape[:2], 1), dtype=torch.float16)
    pack = Mock()
    with pytest.raises(ValueError, match="32 aligned channels"):
        pack_glm53_hipc(weight, scale, pack)
    pack.assert_not_called()


@pytest.mark.parametrize("packed", [False, True])
def test_preload_and_serving_reject_shared_quantization_registry(packed):
    from hcu_vllm_das import glm53_int8_reference_activation as serving
    from hcu_vllm_das import glm53_preload_activation as preload

    capability = serving.PACKED_CAPABILITY if packed else serving.CAPABILITY
    cfg = SimpleNamespace(vllm_version="0.33.0", requested_capabilities={preload.CAPABILITY, capability})
    with pytest.raises(RuntimeError, match="separate processes"):
        preload.activate(cfg)
    with pytest.raises(RuntimeError, match="exactly one"):
        (serving.activate_packed if packed else serving.activate)(cfg)


@pytest.mark.parametrize(("load_format", "model_type", "quant_method", "expected_format"), [
    ("auto", "glm5_next", "slimquant_w4a8", LOAD_FORMAT),
    ("auto", "glm5_next", "fp8", "auto"),
    ("auto", "llama", "slimquant_w4a8", "auto"),
    (LOAD_FORMAT, "glm5_next", "slimquant_w4a8", LOAD_FORMAT),
    (RAW_LOAD_FORMAT, "glm5_next", "slimquant_w4a8", RAW_LOAD_FORMAT),
    ("ipc_cache", "glm5_next", "slimquant_w4a8", "ipc_cache"),
])
def test_native_preload_registers_only_glm53_formats_in_parent_and_rank(
    monkeypatch, tmp_path, load_format, model_type, quant_method, expected_format,
):
    from vllm.entrypoints.cli import main, preload
    from vllm.model_executor.model_loader.weight_cache import daemon
    from vllm import plugins

    from hcu_vllm_das import glm53_preload_activation, glm53_preload_cli

    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": model_type,
        "quantization_config": {
            "quant_method": quant_method, "weight_bits": 4, "group_size": -1,
            "sym": True, "w4_dir": True, "moe_int8_layers": [45],
        },
    }))
    args = SimpleNamespace(
        model=str(tmp_path), revision=None, config_format="auto",
        load_format=load_format, prefill_context_parallel_size=1,
    )
    events = []
    monkeypatch.delenv("HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES", raising=False)
    monkeypatch.delenv("GLM53_PRELOAD_PCP8", raising=False)
    monkeypatch.setattr(plugins, "load_general_plugins", lambda: events.append("plugins"))
    monkeypatch.setattr(glm53_preload_activation, "register_preload_provider",
                        lambda: events.append("register"))

    stock_worker = daemon._run_daemon
    uses_glm53_loader = expected_format in (LOAD_FORMAT, RAW_LOAD_FORMAT)

    def native_cmd(args):
        worker = glm53_preload_cli._run_with_plugins if uses_glm53_loader else stock_worker
        assert daemon._run_daemon is worker
        events.append(("parent", args.load_format))

    def cli_main():
        preload.PreloadSubcommand.cmd(args)

    monkeypatch.setattr(preload.PreloadSubcommand, "cmd", staticmethod(native_cmd))
    monkeypatch.setattr(main, "main", cli_main)
    glm53_preload_cli.run_cli()
    assert preload.PreloadSubcommand.cmd is native_cmd
    assert daemon._run_daemon is stock_worker
    assert args.load_format == load_format

    setup = ["plugins", "register"] if uses_glm53_loader else []
    assert events == [*setup, ("parent", expected_format)]
    if uses_glm53_loader:
        cfg = SimpleNamespace(load_config=SimpleNamespace(load_format=expected_format))
        monkeypatch.setattr(daemon, "_run_daemon",
                            lambda g, l, config: events.append(("rank", config.load_config.load_format)))
        glm53_preload_cli._run_with_plugins(0, 0, cfg)
        assert events[-3:] == [*setup, ("rank", expected_format)]


@pytest.mark.parametrize("pcp", [1, 8])
def test_stock_cli_activates_glm53_preload_before_native_dispatch(monkeypatch, tmp_path, pcp):
    from vllm import plugins
    from vllm.entrypoints.cli import main, preload
    from vllm.model_executor.model_loader.weight_cache import daemon

    from hcu_vllm_das import glm53_preload_activation as activation, glm53_preload_cli as cli

    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "glm5_next",
        "quantization_config": {
            "quant_method": "slimquant_w4a8", "weight_bits": 4, "group_size": -1,
            "sym": True, "w4_dir": True, "moe_int8_layers": [45],
        },
    }))
    argv = ["vllm", "preload", "--model", str(tmp_path), "--enable-expert-parallel"]
    if pcp == 8:
        argv += ["--prefill-context-parallel-size", "8"]
    else:
        argv += ["--data-parallel-size", "8", "--data-parallel-size-local", "8"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.delenv("GLM53_PRELOAD_PCP8", raising=False)
    monkeypatch.setattr(plugins, "plugins_loaded", False)
    monkeypatch.setattr(cli, "_native_cli", None)
    monkeypatch.setattr(activation, "_native_cli_active", False)
    stock_worker = daemon._run_daemon
    seen = []

    def adapter_callback():
        spec = activation.extension_spec()
        spec.activate(SimpleNamespace(vllm_version="0.33.0", requested_capabilities=frozenset()))
        spec.check_health()
        seen.append("cli")

    discover = plugins.load_plugins_by_group

    def discover_plugins(group):
        if group == plugins.DEFAULT_PLUGINS_GROUP:
            return {"hcu_adapter": adapter_callback}
        return discover(group)

    def native_cmd(args):
        assert args.load_format == LOAD_FORMAT
        assert args.prefill_context_parallel_size == 1
        assert args.data_parallel_size == args.data_parallel_size_local == 8
        worker = cli._run_pcp8_with_plugins if pcp == 8 else cli._run_with_plugins
        assert daemon._run_daemon is worker
        seen.append("dispatch")

    monkeypatch.setattr(plugins, "load_plugins_by_group", discover_plugins)
    monkeypatch.setattr(activation, "register_preload_provider", lambda: seen.append("register"))
    monkeypatch.setattr(preload.PreloadSubcommand, "cmd", staticmethod(native_cmd))
    main.main()
    assert seen == ["cli", "register", "dispatch"]
    assert daemon._run_daemon is stock_worker
