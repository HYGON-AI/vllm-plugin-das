# SPDX-License-Identifier: Apache-2.0
"""Core DSA packed checkpoints must preserve both scale ownership and reload."""
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.quantization import indexer_weights as bridge


def _owner(layer=0):
    class Reader:
        def __init__(self):
            self.config = NS(quantization_config={
                "quant_method": "compressed-tensors", "format": "pack-quantized",
            })
            self.wk = NS(weight=torch.empty(2, 2, dtype=torch.bfloat16))

        def named_modules(self):
            return [(f"layers.{layer}.self_attn.indexer.wk", self.wk)]

        def load_weights(self, weights):
            return dict(weights)

    return Reader


def _grouped_config(default_format):
    def group(target, bits, fmt):
        return {
            "targets": [target], "format": fmt,
            "weights": dict(type="int", num_bits=bits, strategy="channel"),
            "input_activations": dict(type="int", num_bits=8, strategy="token", dynamic=True),
        }

    return {
        "quant_method": "compressed-tensors", "format": default_format,
        "config_groups": {
            "wk": group("model.layers.0.self_attn.indexer.wk", 8, "int-quantized"),
            "experts": group("re:.*[.]experts[.].*", 4, "pack-quantized"),
        },
    }


@pytest.mark.parametrize("layer", [0, 78])
@pytest.mark.parametrize("scale_first", [True, False])
@pytest.mark.parametrize("packed", [False, True])
def test_global_linear_w8a8_obeys_core_targets_and_reload(monkeypatch, layer, scale_first, packed):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    class ReplicatedLinear(NS):
        pass

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    owner = _owner(layer)
    bridge._bind_core_loader(owner)
    model = owner()
    model.wk = ReplicatedLinear(weight=model.wk.weight)
    prefix = f"model.layers.{layer}.self_attn.indexer."
    key = prefix + "wk.weight"
    linear = _grouped_config("int-quantized")["config_groups"]["wk"]
    linear["targets"] = ["Linear"]
    cfg = model.config.quantization_config = {
        "quant_method": "compressed-tensors", "format": "int-quantized",
        "config_groups": {"linear": linear},
    }
    if packed:
        cfg["config_groups"]["experts"] = _grouped_config("int-quantized")["config_groups"]["experts"]
    quant = model.quant_config = CompressedTensorsConfig.from_config(cfg)
    matrix = torch.tensor([[1, -4], [3, -8]], dtype=torch.int8)
    others = [("lm_head.weight", torch.ones(1)), (prefix + "wq_b.weight_scale", torch.ones(2, 1)),
              (prefix + "weights_proj.weight", torch.ones(1, 2, dtype=torch.bfloat16))]
    for multiplier in (1, 2):
        scale = torch.tensor([[0.25], [0.5]], dtype=torch.bfloat16) * multiplier
        pair = [(key, matrix), (key + "_scale", scale)]
        if scale_first:
            pair.reverse()
        loaded = model.load_weights(iter((pair[0], *others, pair[1])))
        assert key + "_scale" not in loaded
        assert all(loaded[name] is value for name, value in others)
        torch.testing.assert_close(loaded[key], (matrix.float() * scale).bfloat16(), rtol=0, atol=0)

    # Neither exact/regex ignore nor a more specific format may be swallowed
    # by the global Linear default.
    for pattern in (prefix + "wk", r"re:.*\.indexer\.wk$"):
        quant.ignore = [pattern]
        assert model.load_weights(iter(pair))[key + "_scale"] is scale
        quant.ignore = []
        quant.target_scheme_map[pattern] = dict(quant.target_scheme_map["Linear"], format="float-quantized")
        assert model.load_weights(iter(pair))[key + "_scale"] is scale
        del quant.target_scheme_map[pattern]


@pytest.mark.parametrize("layer", [0, 78])
@pytest.mark.parametrize("scale_first", [True, False])
@pytest.mark.parametrize("source", ["root", "text", "compression"])
def test_slimquant_w4a8_bf16_indexer(monkeypatch, layer, scale_first, source):
    from hcu_vllm_das.slimquant import SlimQuantConfig

    class ReplicatedLinear(NS):
        pass

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    owner = _owner(layer)
    bridge._bind_core_loader(owner)
    model = owner()
    cfg = {
        "activation_scheme": "dynamic", "quant_method": "slimquant_w4a8",
    }
    model.config = {
        "root": NS(quantization_config=cfg),
        "text": NS(text_config=NS(quantization_config=cfg)),
        "compression": NS(compression_config=cfg),
    }[source]
    quant = model.quant_config = SlimQuantConfig.from_config(cfg)
    prefix = f"model.layers.{layer}.self_attn.indexer."
    key = prefix + "wk.weight"
    wk = ReplicatedLinear(weight=model.wk.weight)
    module = (prefix + "wk").replace(".78.", ".78.mtp_block.")
    model.named_modules = lambda: [(module, wk)]
    matrix = torch.tensor([[1, -4], [3, -8]], dtype=torch.int8)
    scale = torch.tensor([[0.25], [0.5]], dtype=torch.float32)
    pair = [(key, matrix), (key + "_scale", scale)]
    if scale_first:
        pair.reverse()
    query = [(prefix + "wq_b.weight", matrix), (prefix + "wq_b.weight_scale", scale)]
    loaded = model.load_weights([pair[0], *query, pair[1]])
    assert key + "_scale" not in loaded
    assert all(loaded[k] is v for k, v in query)
    torch.testing.assert_close(loaded[key], (matrix.float() * scale).bfloat16(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="unpaired"):
        model.load_weights([pair[0]])

    quant.ignore = ["model.layers.*.self_attn.indexer.wk"]
    assert model.load_weights(pair)[key + "_scale"] is scale
    quant.ignore = []
    quant.legacy_format = False
    quant.dense_modules = [prefix + "wq_b"]
    assert model.load_weights(pair)[key + "_scale"] is scale
    quant.dense_modules = [prefix + "wk"]
    assert key + "_scale" not in model.load_weights(pair)
    wk.weight_scale = scale
    assert model.load_weights(pair)[key + "_scale"] is scale
    del wk.weight_scale
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    decoded = model.load_weights(pair)
    assert set(decoded) == {key}
    torch.testing.assert_close(decoded[key], loaded[key], atol=0, rtol=0)
    with pytest.raises(ValueError, match="unpaired"):
        model.load_weights([pair[0]])
    quant.ignore = [prefix + "wk"]
    assert model.load_weights(pair)[key + "_scale"] is scale


@pytest.mark.parametrize("source", ["root", "text", "compression", "ct"])
@pytest.mark.parametrize("scale_first", [False, True])
@pytest.mark.parametrize("layout,shape", [
    ("shared", (2, 3)), ("shared", (128, 6144)), ("separate", (2, 3)), ("mapped", (2, 3)),
])
@torch.no_grad()
def test_indexer_load_plan(monkeypatch, source, scale_first, layout, shape):
    """Build before the first callback. Keep the cold-start completeness check."""
    from vllm.distributed.weight_transfer import nccl_engine as nccl
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from vllm.model_executor.layers.sparse_attn_indexer import fuse_indexer_wk_weights_proj
    from vllm.model_executor.model_loader import utils
    from vllm.model_executor.model_loader.reload import direct, lifecycle
    from vllm.models.glm5next.common.model import Glm5NextForConditionalGeneration
    from hcu_vllm_das.slimquant import SlimQuantConfig

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)
    monkeypatch.setattr(nccl, "worker_init_process_group", lambda *args: NS())
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    rows, cols = shape
    prefix = "model.layers.0.self_attn.indexer."
    mapper = Glm5NextForConditionalGeneration.hf_to_vllm_mapper if layout == "mapped" else None
    target = prefix
    if mapper is not None:
        prefix = prefix.replace("model.", "model.language_model.")
        target = "language_model.model.layers.0.self_attn.indexer."
    key, proj = prefix + "wk.weight", prefix + "weights_proj.weight"
    scale = key + "_scale"

    class ReplicatedLinear(torch.nn.Module):
        quant_method = None

    class Reader(torch.nn.Module):
        def load_weights(self, weights):
            loaded = set()
            if mapper is not None:
                weights = mapper.apply(weights)
            for name, weight in weights:
                self.get_parameter(name).copy_(weight)
                loaded.add(name)
            return loaded

    bridge._bind_core_loader(Reader)
    model = Reader()
    if source == "ct":
        cfg = _grouped_config("mixed-precision")
        cfg["config_groups"]["wk"]["targets"] = [prefix + "wk"]
        model.config = NS(quantization_config=cfg)
        model.quant_config = CompressedTensorsConfig.from_config(cfg)
    else:
        cfg = {"activation_scheme": "dynamic", "quant_method": "slimquant_w4a8"}
        model.config = {
            "root": NS(quantization_config=cfg),
            "text": NS(text_config=NS(quantization_config=cfg)),
            "compression": NS(compression_config=cfg),
        }[source]
        model.quant_config = SlimQuantConfig.from_config(cfg)
    if mapper is not None:
        model.hf_to_vllm_mapper = mapper
        model.quant_config.apply_vllm_mapper(mapper)
    idx = model
    for part in target.rstrip(".").split("."):
        idx.add_module(part, torch.nn.Module())
        idx = getattr(idx, part)
    # Core exposes two checkpoint parameters as views of one fused allocation.
    fused = torch.zeros(rows + 1, cols, dtype=torch.bfloat16)
    idx.wk_weights_proj = NS(weight=fused)
    idx.wk, idx.weights_proj = ReplicatedLinear(), ReplicatedLinear()
    for layer, part in ((idx.wk, fused[:rows]), (idx.weights_proj, fused[rows:])):
        layer.weight = torch.nn.Parameter(part.clone() if layout == "separate" else part,
                                          requires_grad=False)
    model.norm = torch.nn.Parameter(torch.zeros(cols, dtype=torch.bfloat16), requires_grad=False)
    monkeypatch.setattr(utils, "process_weights_after_loading",
                        lambda *_: fuse_indexer_wk_weights_proj(idx))
    direct.track_loaded_params(model)
    model.load_weights([(key, torch.zeros_like(idx.wk.weight)),
                        (proj, torch.zeros_like(idx.weights_proj.weight)),
                        ("norm", torch.zeros_like(model.norm))])
    direct.record_checkpoint_layout(model)
    config = NS(model_config=NS(dtype=torch.bfloat16), parallel_config=NS())
    engine = nccl.NCCLWeightTransferEngine(NS(backend="nccl"), config, torch.device("cpu"), model)
    metadata = [(key, "int8", list(shape)), (scale, "float32", [rows, 1])]
    if scale_first:
        metadata.reverse()
    metadata.extend([(proj, "bfloat16", [1, cols]), ("norm", "bfloat16", [cols])])
    engine.init_transfer_engine(nccl.NCCLWeightTransferInitInfo(
        master_address="localhost", master_port=12345, rank_offset=1, world_size=2,
        use_load_plan=True, metadata=metadata))
    previous = None
    for step in (1, 2, 3):
        before = fused.clone()
        engine.start_weight_update()
        plan = engine._plan
        assert plan is not None and (previous is None or plan is previous)
        assert plan.get_dest(key) is None and plan.get_dest(scale) is None
        if layout == "separate":
            assert plan.get_dest(proj)
        else:
            assert plan.get_dest(proj) is None
        assert plan.get_dest("norm") and torch.equal(fused, before)
        model._hcu_ple_weight_update("start")
        tensors = {key: torch.arange(rows * cols).view(shape).to(torch.int8) - 3,
                   scale: torch.linspace(0.1, 0.7, rows)[:, None] * step,
                   proj: torch.full((1, cols), -step, dtype=torch.bfloat16),
                   "norm": torch.full((cols,), step, dtype=torch.bfloat16)}
        for name, dtype, size in metadata:
            if step == 2 and name == proj:
                continue
            engine.model_update_group.broadcast = lambda buf, t=tensors[name], **kw: buf.copy_(t)
            engine.receive_weights(nccl.NCCLWeightTransferUpdateInfo(
                names=[name], dtype_names=[dtype], shapes=[size]))
        model._hcu_ple_weight_update("validate")
        if step == 2:
            with pytest.raises(RuntimeError, match=r"did not load.*weights_proj"):
                engine.finish_weight_update()
            model._hcu_ple_weight_update("abort")
            continue
        engine.finish_weight_update()
        model._hcu_ple_weight_update("end")
        assert idx.wk_weights_proj.weight.data_ptr() == fused.data_ptr()
        expected = (tensors[key].float() * tensors[scale]).bfloat16()
        assert torch.equal(fused, torch.cat([expected, tensors[proj]]))
        assert torch.equal(model.norm, tensors["norm"])
        previous = plan


@pytest.mark.parametrize("explicit", [{}, {"quant_method": "fp8"}])
def test_indexer_quantization_config_precedence(monkeypatch, explicit):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    owner = _owner()
    model = owner()
    packed = model.config.quantization_config

    def selected(root, text, compression):
        model.config = NS(quantization_config=root, text_config=NS(quantization_config=text),
                          compression_config=compression)
        return bridge._selection(model) is not None

    assert selected(packed, explicit, explicit)
    assert not selected(explicit, packed, packed)
    assert selected(None, packed, explicit)
    assert not selected(None, explicit, packed)
    assert selected(None, None, packed)


@pytest.mark.parametrize("target", ["model.layers.0.self_attn.indexer.wk", r"re:.*\.indexer\.wk$"])
@pytest.mark.parametrize("native", [None, "weight_scale", "weight_scale_inv"])
def test_explicit_w8_without_linear_is_local_to_each_layer(monkeypatch, target, native):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    owner = _owner()
    bridge._bind_core_loader(owner)
    model = owner()
    cfg = model.config.quantization_config = _grouped_config("mixed-precision")
    del cfg["config_groups"]["experts"]
    cfg["config_groups"]["wk"]["targets"] = [target]
    model.quant_config = CompressedTensorsConfig.from_config(cfg)
    wk = "model.layers.0.self_attn.indexer.wk"
    second = wk.replace(".0.", ".1.")
    modules = [(wk, model.wk)]
    matrix = torch.tensor([[8, -3], [-7, 2]], dtype=torch.int8)
    scale = torch.tensor([[0.125], [0.75]])
    others = []
    if native:
        # A native FP8 layer may expose BF16 rows during a reload.
        other = NS(weight=torch.empty_like(model.wk.weight))
        setattr(other, native, scale)
        modules.append((second, other))
        others = [(second + ".weight", matrix), (second + ".weight_scale", scale)]
    model.named_modules = lambda: modules
    result = model.load_weights([(wk + ".weight_scale", scale), *others, (wk + ".weight", matrix)])
    assert wk + ".weight_scale" not in result
    torch.testing.assert_close(result[wk + ".weight"], (matrix.float() * scale).bfloat16())
    assert all(result[name] is value for name, value in others)
    with pytest.raises(ValueError, match="unpaired"):
        model.load_weights([(wk + ".weight", matrix)])


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("scale_first", [True, False])
def test_mtp_filtered_shards_ignore_only_unused_half_pairs(monkeypatch, tmp_path, packed, scale_first):
    from safetensors.torch import save_file
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from vllm.model_executor.model_loader.weight_utils import filter_safetensors_files_by_weight_name
    from vllm.model_executor.models.utils import get_spec_layer_idx_from_weight_name

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    owner = _owner()
    bridge._bind_core_loader(owner)
    model = owner()
    model.config.num_hidden_layers = 78
    model.config.num_nextn_predict_layers = 1
    model.is_unused_checkpoint_weight = lambda n: get_spec_layer_idx_from_weight_name(model.config, n) is None
    src = "model.layers.0.self_attn.indexer.wk"
    dst = src.replace(".0.", ".78.")
    model.named_modules = lambda: [(dst.replace(".78.", ".78.mtp_block."), model.wk)]
    if not packed:
        cfg = model.config.quantization_config = _grouped_config("int-quantized")
        del cfg["config_groups"]["experts"]
        cfg["config_groups"]["wk"]["targets"] = [src, dst]
        model.quant_config = CompressedTensorsConfig.from_config(cfg)
    pair = [(".weight", torch.tensor([[1, 2], [-3, 4]], dtype=torch.int8)),
            (".weight_scale", torch.tensor([[0.25], [0.5]]))]
    if scale_first:
        pair.reverse()
    first, last = (str(tmp_path / f"{i}.safetensors") for i in range(2))
    half = src + pair[0][0]
    mixed = {half: pair[0][1].clone(), **{dst + suffix: value for suffix, value in pair}}
    save_file(mixed, first)
    save_file({src + pair[1][0]: pair[1][1]}, last)
    assert filter_safetensors_files_by_weight_name([first, last], model.is_unused_checkpoint_weight) == [first]
    result = model.load_weights(iter(mixed.items()))
    assert result[half] is mixed[half]  # Core will discard the target-only key.
    assert dst + ".weight_scale" not in result
    torch.testing.assert_close(result[dst + ".weight"], torch.tensor(
        [[0.25, 0.5], [-1.5, 2.]], dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="unpaired"):
        model.load_weights([(dst + pair[0][0], pair[0][1])])


@pytest.mark.parametrize("default_format", ["pack-quantized", "mixed-precision", "int-quantized"])
@pytest.mark.parametrize("scale_first", [True, False])
def test_grouped_packed_selection_and_bf16_reload(monkeypatch, default_format, scale_first):
    from hcu_vllm_das import ct_w4a8_activation
    from hcu_vllm_das.quantization import channel_w4a8

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(channel_w4a8, "_is_hcu", lambda: True)
    monkeypatch.setattr(ct_w4a8_activation, "check_health", lambda: None)
    config = _grouped_config(default_format)
    assert channel_w4a8.ChannelW4A8Config.override_quantization_method(
        config, None, NS(model_type="glm_moe_dsa")
    ) == "hcu_channel_w4a8"
    owner = _owner()
    bridge._bind_core_loader(owner)
    model = owner()
    model.config.quantization_config = config
    key = "model.layers.0.self_attn.indexer.wk.weight"
    matrix = torch.tensor([[8, -3], [-7, 2]], dtype=torch.int8)
    for factor in (1, 2):
        scale = torch.tensor([[0.125], [0.75]]) * factor
        pair = [(key, matrix), (key + "_scale", scale)]
        if scale_first:
            pair.reverse()
        loaded = model.load_weights(iter(pair))
        assert set(loaded) == {key}
        torch.testing.assert_close(loaded[key], (matrix.float() * scale).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("native_scale_first", [True, False])
@pytest.mark.parametrize("int8_scale_first", [True, False])
def test_mixed_indexer_pairs_before_core_stage_filter(monkeypatch, native_scale_first, int8_scale_first):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    owner = _owner()
    bridge._bind_core_loader(owner)
    model = owner()
    model.config.quantization_config = _grouped_config("mixed-precision")
    key = "model.layers.0.self_attn.indexer.wk.weight"
    other = key.replace(".0.", ".78.")
    matrix = torch.tensor([[8, -3], [-7, 2]], dtype=torch.int8)
    scale = torch.tensor([[0.125], [0.75]])
    native = [(other, torch.empty(2, 2, dtype=torch.float8_e4m3fn)),
              (other + "_scale", torch.ones(1))]
    local = [(key, matrix), (key + "_scale", scale)]
    if native_scale_first:
        native.reverse()
    if int8_scale_first:
        local.reverse()
    for _ in range(2):
        loaded = model.load_weights(iter((native[0], local[0], native[1], local[1])))
        assert list(loaded) == [native[0][0], native[1][0], key]
        assert all(loaded[name] is value for name, value in native)
        torch.testing.assert_close(loaded[key], (matrix.float() * scale).bfloat16(), rtol=0, atol=0)


def test_float_indexer_is_streamed_and_cannot_claim_another_scale():
    key = "model.layers.0.self_attn.indexer.wk.weight"
    weight = torch.empty(2, 2, dtype=torch.bfloat16)
    orphan = (key.replace(".0.", ".78.") + "_scale", torch.ones(1))
    stream = bridge.bf16_indexer_weights([(key, weight), orphan])
    assert next(stream)[1] is weight
    with pytest.raises(ValueError, match="unpaired"):
        list(stream)
    with pytest.raises(ValueError, match="duplicate"):
        list(bridge.bf16_indexer_weights([orphan, orphan]))


@pytest.mark.parametrize("enabled", ["0", "1"])
@pytest.mark.parametrize("case", ["has_scale", "int8", "not_packed", "other_bits",
                                   "output_activations", "bad_groups", "other_method"])
def test_grouped_indexer_preserves_native_ownership(monkeypatch, case, enabled):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", enabled)
    owner = _owner()
    bridge._bind_core_loader(owner)
    model = owner()
    config = model.config.quantization_config = _grouped_config("mixed-precision")
    packed = config["config_groups"]["experts"]
    if case == "has_scale":
        model.wk.weight_scale = torch.ones(2, 1)
    elif case == "int8":
        model.wk.weight = model.wk.weight.to(torch.int8)
    elif case == "not_packed":
        packed["format"] = "int-quantized"
    elif case == "other_bits":
        packed["weights"]["num_bits"] = 8
    elif case == "output_activations":
        packed["output_activations"] = packed["input_activations"]
    elif case == "bad_groups":
        config["config_groups"] = [packed]
    elif case == "other_method":
        config["quant_method"] = "other"
    key = "model.layers.0.self_attn.indexer.wk.weight"
    pair = [(key, torch.ones(2, 2, dtype=torch.int8)), (key + "_scale", torch.ones(2, 1))]
    loaded = model.load_weights(iter(pair))
    assert all(loaded[name] is value for name, value in pair)


@pytest.mark.parametrize("enabled", [True, False])
def test_core_reader_registration(monkeypatch, enabled):
    """New architectures need no plugin registration. Preserve native owners."""
    from hcu_adapter.infra import post_import

    class Loader:
        def create_model(self, reader, *, prefix):
            return reader()

    def register(name, callback):
        assert name == "vllm.model_executor.model_loader.base_loader"
        callback(NS(BaseModelLoader=Loader))

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1" if enabled else "0")
    monkeypatch.setattr(post_import, "on_module_loaded", register)
    bridge.install()
    first = Loader.create_model
    bridge.install()
    assert first is Loader.create_model
    loader = Loader()
    reader = _owner()
    model = loader.create_model(reader, prefix="draft")
    key = "model.layers.0.self_attn.indexer.wk.weight"
    matrix = torch.tensor([[1, -4], [3, -8]], dtype=torch.int8)
    scale = torch.tensor([[0.25], [0.5]])
    pair = [(key + "_scale", scale), (key, matrix)]
    result = model.load_weights(iter(pair))
    assert set(result) == {key}
    torch.testing.assert_close(result[key], (matrix.float() * scale).bfloat16(), rtol=0, atol=0)
    model._hcu_ple_weight_update("start")
    assert model.load_weights(pair[:1]) == {}
    assert set(model.load_weights(pair[1:])) == {key}
    model._hcu_ple_weight_update("validate")
    model._hcu_ple_weight_update("end")

    class Native(_owner()):
        def __init__(self):
            super().__init__()
            self.wk.weight_scale = scale

    for owner in (Native, bridge.with_indexer_updates(_owner())):
        original = owner.load_weights
        assert loader.create_model(owner, prefix="").load_weights.__func__ is original


@pytest.mark.parametrize("layer", [0, 78])
@pytest.mark.parametrize("scale_first", [True, False])
def test_packed_dsa_core_load_and_reload(monkeypatch, layer, scale_first):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    owner = _owner(layer)
    bridge._bind_core_loader(owner)
    loader = owner.load_weights
    bridge._bind_core_loader(owner)
    assert owner.load_weights is loader
    model = owner()
    key = f"model.layers.{layer}.self_attn.indexer.wk.weight"
    matrix = torch.tensor([[1, -4], [3, -8]], dtype=torch.int8)
    for multiplier in (1, 2):
        scale = torch.tensor([[0.25], [0.5]]) * multiplier
        pair = [(key, matrix), (key + "_scale", scale)]
        if scale_first:
            pair.reverse()
        head = ("lm_head.weight", torch.ones(1))
        loaded = model.load_weights(iter((pair[0], head, pair[1])))
        assert set(loaded) == {key, head[0]}
        assert loaded[head[0]] is head[1]
        torch.testing.assert_close(loaded[key], (matrix.float() * scale).bfloat16(),
                                   rtol=0, atol=0)
    with pytest.raises(ValueError, match="unpaired"):
        model.load_weights(iter(pair[:1]))


@pytest.mark.parametrize("enabled", ["0", "1"])
@pytest.mark.parametrize("case", ["foreign", "unpacked", "has_scale", "int8", "no_indexer"])
def test_native_reader_owns_other_formats(monkeypatch, case, enabled):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", enabled)
    owner = _owner()
    bridge._bind_core_loader(owner)
    model = owner()
    if case == "foreign":
        model.config.quantization_config["quant_method"] = "other"
    if case == "unpacked":
        model.config.quantization_config["format"] = "float-quantized"
    if case == "has_scale":
        model.wk.weight_scale = torch.ones(2, 1)
    if case == "int8":
        model.wk.weight = model.wk.weight.to(torch.int8)
    if case == "no_indexer":
        model.named_modules = lambda: []
    key = "model.layers.0.self_attn.indexer.wk.weight"
    matrix = torch.ones(2, 2, dtype=torch.int8)
    assert model.load_weights(iter([(key, matrix)]))[key] is matrix


def _transfer_reader(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    owner = _owner()

    def load_weights(self, weights):
        received = dict(weights)
        self.received.update(received)
        return set(received)

    owner.load_weights = load_weights
    bridge._bind_core_loader(owner)
    model = owner()
    cfg = model.config.quantization_config = _grouped_config("int-quantized")
    del cfg["config_groups"]["experts"]
    group = cfg["config_groups"]["wk"]
    model.quant_config = NS(get_scheme_dict=lambda layer, name: group)
    model.received = {}
    return model, group["targets"][0] + ".weight"


@pytest.mark.parametrize("scale_first", [True, False])
def test_nccl_unpacked_indexer_update(monkeypatch, scale_first):
    """Use Core's actual no-plan receive loop and the paired Adapter lifecycle."""
    from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferEngine

    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: None)
    model, key = _transfer_reader(monkeypatch)
    hook = getattr(model, "_hcu_ple_weight_update", lambda action: None)
    engine = NS(model=model, _default_model=model, _plan=None, packed=False,
                _last_update_info={}, rank_offset=1, device=torch.device("cpu"))
    for multiplier in (1, 3):
        model.received.clear()
        hook("start")
        matrix = torch.tensor([[3, 4], [-5, 8]], dtype=torch.int8)
        scale = torch.tensor([[0.25], [0.5]]) * multiplier
        pair = [(key, "int8", matrix), (key + "_scale", "float32", scale)]
        if scale_first:
            pair.reverse()
        for i, (name, dtype, source) in enumerate(pair):
            buffers = []

            def broadcast(tensor, *, src, stream):
                buffers.append(tensor)
                tensor.copy_(source)

            engine.model_update_group = NS(broadcast=broadcast)
            info = NS(src=0, names=[name], dtype_names=[dtype], shapes=[source.shape])
            NCCLWeightTransferEngine.receive_weights(engine, info)
            # A transport may reuse the storage before the next chunk.
            for buffer in buffers:
                buffer.zero_()
            if not i:
                assert not model.received
        hook("validate")
        hook("end")
        assert set(model.received) == {key}
        torch.testing.assert_close(model.received[key], (matrix.float() * scale).bfloat16(),
                                   rtol=0, atol=0)
    with pytest.raises(ValueError, match="unpaired"):
        model.load_weights([(key, matrix)])


@pytest.mark.parametrize("scale_first", [True, False])
def test_update_incomplete_abort_and_retry(monkeypatch, scale_first):
    model, key = _transfer_reader(monkeypatch)
    hook = model._hcu_ple_weight_update
    pair = [(key, torch.ones(2, 2, dtype=torch.int8)), (key + "_scale", torch.ones(2, 1))]
    if scale_first:
        pair.reverse()
    for fragment in pair:
        hook("start")
        assert not model.load_weights([fragment])
        with pytest.raises(ValueError, match="unpaired"):
            hook("validate")
        hook("abort")
    hook("start")
    assert not model.load_weights(pair[:1])
    with pytest.raises(ValueError, match="duplicate"):
        model.load_weights(pair[:1])
    hook("abort")
    hook("start")
    assert not model.load_weights([(key, torch.ones(2, 2, dtype=torch.int8))])
    with pytest.raises(ValueError, match="per-output-channel"):
        model.load_weights([(key + "_scale", torch.ones(3, 1))])
    hook("abort")
    assert not model.received
    hook("start")
    assert model.load_weights(pair) == {key}
    hook("validate")
    hook("end")


@pytest.mark.parametrize("scale_first", [True, False])
def test_unpaired_indexer_returns_worker_kv_loan(monkeypatch, scale_first):
    """A failed Plugin validation precedes Core's normal finish path."""
    from contextlib import ExitStack
    from hcu_adapter.bridges import vllm_worker
    from vllm.v1.worker import extensible_kv_cache as kv

    model, key = _transfer_reader(monkeypatch)
    model.modules = lambda: (model, model.wk)
    pair = [(key, torch.ones(2, 2, dtype=torch.int8)), (key + "_scale", torch.ones(2, 1))]
    if scale_first:
        pair.reverse()
    events = []
    cache = NS(buffer=NS(physical_bytes=4096), torch_memory_limit=1024,
               release_physical=lambda: events.append("release"),
               recommit=lambda: events.append("recommit"))
    cache.set_torch_memory_limit = lambda limit: setattr(cache, "torch_memory_limit", limit)
    monkeypatch.setattr(kv, "current_platform", NS(free_device_memory=lambda: 0))
    monkeypatch.setattr(kv, "torch", NS(accelerator=NS(
        memory_reserved=lambda: 0, memory_allocated=lambda: 0, empty_cache=lambda: None)))
    monkeypatch.setattr(kv, "max_layer_reload_bytes", lambda model: 1024)
    monkeypatch.setattr(kv, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(vllm_worker, "_check_optimized_owners", lambda: None)

    worker = object.__new__(vllm_worker.Worker)
    worker.vllm_config = NS(parallel_config=NS(), model_config=NS(dtype=torch.bfloat16),
                            speculative_config=None, weight_transfer_config=NS(backend="nccl"),
                            load_config=NS(load_format="auto"))
    worker.model_runner = NS(get_model=lambda: model, extensible_kv_cache=cache,
                             on_target_weights_replaced=lambda: events.append("replaced"))
    worker._weight_update_active = False
    worker._weight_update_is_draft = False
    worker._incomplete_weight_updates = set()
    worker._kv_cache_reclaimable = True
    worker._weight_update_kv_cache_loan = ExitStack()
    worker.weight_transfer_engine = NS(
        model=model, start_weight_update=lambda: None, drain_pending=lambda: None,
        update_weights=lambda info: model.load_weights([pair[info["item"]]]),
        finish_weight_update=lambda: events.append("finish"),
        reset_weight_update_target=lambda: events.append("reset"),
    )
    worker.start_weight_update()
    assert cache.torch_memory_limit is None
    worker.update_weights({"item": 0})
    with pytest.raises(ValueError, match="unpaired"):
        worker.finish_weight_update()
    assert events == ["release", "recommit", "reset"]
    assert cache.torch_memory_limit == 1024 and not worker._weight_update_active
    assert worker._incomplete_weight_updates == {False} and not model.received

    events.clear()
    worker.start_weight_update()
    for index in (0, 1):
        worker.update_weights({"item": index})
    worker.finish_weight_update()
    assert events == ["release", "finish", "recommit", "reset", "replaced"]
    assert cache.torch_memory_limit == 1024 and not worker._incomplete_weight_updates
    assert set(model.received) == {key}


def test_updates_are_per_reader_and_chain_existing_hook(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    owner = _owner()

    def previous(self, action):
        self.events.append(action)

    owner._hcu_ple_weight_update = previous
    bridge._bind_core_loader(owner)
    bridge._bind_core_loader(owner)
    a, b = owner(), owner()
    cfg = _grouped_config("int-quantized")
    for reader in (a, b):
        reader.events = []
        reader.config.quantization_config = cfg
        reader.quant_config = NS(get_scheme_dict=lambda layer, name: cfg["config_groups"]["wk"])
        reader._hcu_ple_weight_update("start")
    key = "model.layers.0.self_attn.indexer.wk.weight"
    weight = (key, torch.ones(2, 2, dtype=torch.int8))
    scale = (key + "_scale", torch.ones(2, 1))
    assert not a.load_weights([weight])
    assert not b.load_weights([scale])
    assert set(a.load_weights([scale])) == {key}
    a._hcu_ple_weight_update("validate")
    a._hcu_ple_weight_update("end")
    b._hcu_ple_weight_update("abort")
    assert a.events == ["start", "validate", "end"]
    assert b.events == ["start", "abort"]
    for reader in (a, b):
        with pytest.raises(ValueError, match="unpaired"):
            reader.load_weights([weight])


@pytest.mark.parametrize("enabled", ["0", "1"])
@pytest.mark.parametrize("case", ["native_scale", "unused"])
def test_split_update_preserves_native_reader(monkeypatch, case, enabled):
    model, key = _transfer_reader(monkeypatch)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", enabled)
    if case == "native_scale":
        model.wk.weight_scale = torch.ones(2, 1)
    else:
        model.is_unused_checkpoint_weight = lambda name: name == key
    hook = model._hcu_ple_weight_update
    hook("start")
    scale = torch.ones(2, 1)
    model.load_weights([(key + "_scale", scale)])
    hook("validate")
    hook("end")
    assert model.received[key + "_scale"] is scale

@pytest.mark.parametrize("scale_first", [True, False])
def test_multimodal_core_loads_channel_indexer_before_grouping(monkeypatch, scale_first):
    from torch import nn
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from vllm.models.glm5next.common.model import Glm5NextForConditionalGeneration

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    source = "model.language_model.layers.0.self_attn.indexer.wk"
    target = "language_model.model.layers.0.self_attn.indexer.wk"

    class Reader(Glm5NextForConditionalGeneration):
        def __init__(self):
            nn.Module.__init__(self)
            cfg = _grouped_config("pack-quantized")
            cfg["config_groups"]["wk"]["targets"] = ["Linear"]
            self.config = NS(quantization_config=cfg)
            parent = self
            for part in target.split(".")[:-1]:
                parent.add_module(part, nn.Module())
                parent = getattr(parent, part)
            parent.wk = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
            self.language_model.quant_config = CompressedTensorsConfig.from_config(cfg)
            self.language_model.quant_config.apply_vllm_mapper(self.hf_to_vllm_mapper)
            self.visual = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)

    bridge._bind_core_loader(Reader)
    model = Reader()
    matrix = torch.tensor([[2, 4], [-3, 1]], dtype=torch.int8)
    scale = torch.tensor([[0.5], [2.0]])
    pair = [(source + ".weight", matrix), (source + ".weight_scale", scale)]
    if scale_first:
        pair.reverse()
    visual = torch.ones_like(model.visual.weight)
    names = model.load_weights(iter([pair[0], ("model.visual.weight", visual), pair[1]]))
    assert names == {target + ".weight", "visual.weight"}
    torch.testing.assert_close(model.get_submodule(target).weight, (matrix * scale).bfloat16())
    # Core applies the checkpoint mapper to ignore rules during construction.
    model.language_model.quant_config.ignore = [target]
    assert not bridge._selection(model)(source)


def _gate_model(prefix):
    from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod

    cfg = _grouped_config("int-quantized")
    cfg["config_groups"]["wk"]["targets"] = ["Linear"]
    cfg["ignore"] = [prefix]

    class Reader(torch.nn.Module):
        def load_weights(self, weights):
            return dict(weights)

    class Loader:
        def create_model(self):
            model = Reader()
            model.config = NS()
            model.vllm_config = NS(model_config=NS(hf_config=NS(compression_config=cfg)))
            model.model = torch.nn.Module()
            gate = ReplicatedLinear.__new__(ReplicatedLinear)
            torch.nn.Module.__init__(gate)
            gate.prefix = prefix
            gate.quant_method = UnquantizedLinearMethod()
            gate.weight = torch.nn.Parameter(torch.empty(1, 4, dtype=torch.bfloat16))
            model.model.shared_expert_gate = gate
            return model

    bridge._bind_model_factory(NS(BaseModelLoader=Loader))
    return Loader().create_model(), cfg


@pytest.mark.parametrize("enabled", ["0", "1"])
@pytest.mark.parametrize("prefix", [
    "mtp.layers.0.mlp.shared_expert_gate", "model.layers.22.mlp.shared_expert_gate",
])
@pytest.mark.parametrize("reverse", [False, True])
def test_dense_gate_decodes_storage_without_changing_ct_ignore(monkeypatch, enabled, prefix, reverse):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", enabled)
    model, cfg = _gate_model(prefix)
    key = prefix + ".weight"
    matrix = torch.tensor([[0, -7, 10, 127]], dtype=torch.int8)
    scale = torch.tensor([[0.001297]], dtype=torch.bfloat16)
    pair = [(key, matrix), (key + "_scale", scale)]
    if reverse:
        pair.reverse()
    expected = (matrix.float() * scale.float()).bfloat16()
    dense = torch.randn_like(expected)
    assert model.load_weights([(key, dense)])[key] is dense
    result = model.load_weights(iter(pair))
    assert set(result) == {key} and torch.equal(result[key], expected)
    assert cfg["ignore"] == [prefix]
    model._hcu_ple_weight_update("start")
    assert not model.load_weights(pair[:1])
    pair[0][1].zero_()
    assert torch.equal(model.load_weights(pair[1:])[key], expected)
    model._hcu_ple_weight_update("validate")
    model._hcu_ple_weight_update("end")


def test_dense_gate_respects_native_ownership_and_validates_pairs():
    prefix = "mtp.layers.0.mlp.shared_expert_gate"
    key = prefix + ".weight"
    model, cfg = _gate_model(prefix)
    matrix = torch.ones(1, 4, dtype=torch.int8)
    scale = torch.tensor([[0.25]])
    pair = [(key, matrix), (key + "_scale", scale)]
    with pytest.raises(ValueError, match="unpaired"):
        model.load_weights(pair[:1])
    with pytest.raises(ValueError, match="per-output-channel"):
        model.load_weights([pair[0], (key + "_scale", torch.ones(4, 1))])
    model._hcu_ple_weight_update("start")
    model.load_weights(pair[1:])
    with pytest.raises(ValueError, match="unpaired"):
        model._hcu_ple_weight_update("validate")
    model._hcu_ple_weight_update("abort")
    assert set(model.load_weights(pair)) == {key}
    gate = model.model.shared_expert_gate
    gate.weight_scale = scale
    assert model.load_weights(pair)[key] is matrix
    del gate.weight_scale
    cfg["config_groups"]["experts"]["targets"] = [prefix]
    assert model.load_weights(pair)[key] is matrix
    cfg["config_groups"]["experts"]["targets"] = ["other"]
    model.is_unused_checkpoint_weight = lambda name: name == key
    assert model.load_weights(pair)[key] is matrix
