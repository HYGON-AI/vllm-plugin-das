from types import SimpleNamespace

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs

from hcu_vllm_das.qwen4 import ple


def select(schemes):
    config = SimpleNamespace(get_scheme_dict=lambda linear, layer_name: schemes.pop(0))
    return ple._compressed_tensors_embedding_method(config, "test", len(schemes))


def test_channel_int8_requires_consistent_shards():
    weights = QuantizationArgs(num_bits=8, type="int", strategy="channel", symmetric=True)
    scheme = {"weights": weights, "format": "int-quantized"}
    method = select([scheme, scheme])
    assert type(method) is ple.Qwen4ExpPLEPerRowEmbeddingMethod
    assert method.storage_dtype == torch.int8
    assert select([{**scheme, "format": "pack-quantized"}]) is None
    with pytest.raises(ValueError, match="same weight scheme"):
        select([scheme, None])
    for field, value in (("num_bits", 4), ("dynamic", True), ("symmetric", False),
                         ("strategy", "tensor")):
        assert select([{**scheme, "weights": weights.model_copy(update={field: value})}]) is None
    floating = weights.model_copy(update={"type": "float"})
    method = select([{"weights": floating, "format": "float-quantized"}])
    assert type(method) is ple.Qwen4ExpPLEChannelFp8EmbeddingMethod


@pytest.mark.parametrize("field,value", [
    ("strategy", "tensor"), ("dynamic", True), ("symmetric", False),
    ("block_structure", [1, 128]), ("format", "pack-quantized"),
])
def test_inferred_int8_rejects_unsupported_storage(field, value):
    weights = QuantizationArgs(num_bits=8, type="int", strategy="channel", symmetric=True)
    scheme = {"weights": weights, "format": "int-quantized"}
    if field == "format":
        scheme[field] = value
    else:
        scheme["weights"] = weights.model_copy(update={field: value})
    config = SimpleNamespace(get_scheme_dict=lambda linear, layer_name: scheme)
    with pytest.raises(ValueError, match="uniform channelwise INT8"):
        ple._compressed_tensors_embedding_method(config, "test", 2, infer_int8=True)


@pytest.fixture
def int8_table(monkeypatch):
    from vllm.model_executor import parameter
    from vllm.models.qwen4_exp.common.ple import PLEVocabParallelEmbedding
    from hcu_vllm_das.qwen4.ple_loader import HcuQwen4NGramEmbedding

    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 2)
    layer = HcuQwen4NGramEmbedding.__new__(HcuQwen4NGramEmbedding)
    torch.nn.Module.__init__(layer)
    layer.split_ngram_parts = 2
    for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        layer.register_buffer(name, torch.zeros(1))
    table = layer.ngram_embedding = PLEVocabParallelEmbedding.__new__(PLEVocabParallelEmbedding)
    torch.nn.Module.__init__(table)
    table.org_vocab_size = 4
    table.shard_indices = SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=2)
    weights = QuantizationArgs(num_bits=8, type="int", strategy="channel", symmetric=True)
    table.quant_method = select([{"weights": weights, "format": "int-quantized"}] * 2)
    table.allocate_embedding_weight = lambda r, c, dtype: torch.zeros(r, c, dtype=dtype)
    table.quant_method.create_weights(
        table, 2, [2], 2, 4, torch.bfloat16, weight_loader=table.weight_loader,
    )
    return layer


@pytest.mark.parametrize("shared", [(), (0,), (1,), (0, 1)])
def test_ple_registration_retains_each_shared_backing(int8_table, shared):
    table = int8_table.ngram_embedding
    handles = []

    def allocate(rows, cols, dtype):
        data = torch.empty(rows, cols, dtype=dtype)
        if len(handles) in shared:
            data.shared_host_file = object()
        handles.append(getattr(data, "shared_host_file", None))
        return data

    table.allocate_embedding_weight = allocate
    table.quant_method.create_weights(
        table, 2, [2], 2, 4, torch.bfloat16, weight_loader=table.weight_loader,
    )
    assert len(handles) == 2
    for param, handle in zip((table.weight, table.weight_scale), handles):
        assert getattr(param, "shared_host_file", None) is handle


def test_ple_shared_storage_follows_core_and_preserves_overrides(monkeypatch):
    import vllm.distributed as dist
    from vllm.models.qwen4_exp.common import ngram_embedding as core
    from hcu_vllm_das.qwen4 import native_ple

    engram = SimpleNamespace(cpu_offload=True, dp_shared_memory=True, embedding_across_dp=False)
    runtime = SimpleNamespace(engram_config=engram, load_config=SimpleNamespace(load_format="auto"))
    module = SimpleNamespace(get_current_vllm_config=lambda: runtime,
                             Qwen4ExpPLEPinnedHostEmbedding=core.Qwen4ExpPLEPinnedHostEmbedding)
    monkeypatch.setattr(native_ple.hcu_env, "vllm_custom_ops_allowed", lambda: True)
    monkeypatch.setattr(dist, "get_engram_dp_group", lambda: object())
    assert native_ple._shared_host(module) is core.Qwen4ExpPLESharedHostEmbedding
    for owner, key, value in (
        (engram, "cpu_offload", False), (engram, "dp_shared_memory", False),
        (engram, "embedding_across_dp", True), (runtime, "engram_config", None),
        (runtime.load_config, "load_format", "ipc_cache"),
        (module, "Qwen4ExpPLEPinnedHostEmbedding", object()),
        (dist, "get_engram_dp_group", lambda: None),
        (native_ple.hcu_env, "vllm_custom_ops_allowed", lambda: False),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, key, value)
            assert native_ple._shared_host(module) is None
    module.Qwen4ExpPLESharedHostEmbedding = core.Qwen4ExpPLESharedHostEmbedding
    assert native_ple._shared_host(module) is None


@pytest.mark.parametrize("whole", [False, True])
def test_int8_ple_rejects_wrong_storage_before_cast(int8_table, whole):
    layer = int8_table
    name = "ngram_embedding.weight" if whole else "ngram_embedding.shard_0.weight"
    with pytest.raises(ValueError, match="Expected INT8 PLE weight"):
        layer.load_weights([(name, torch.full((4 if whole else 2, 2), 128., dtype=torch.bfloat16))])
    assert not layer.ngram_embedding.weight.any()
    rows = torch.tensor([[-128, 127], [-1, 0]], dtype=torch.int8)
    scales = torch.tensor([[0.5], [0.25]])
    layer.load_weights([("ngram_embedding.shard_0.weight", rows),
                        ("ngram_embedding.shard_0.weight_scale", scales)])
    assert torch.equal(layer.ngram_embedding.weight, rows)
    assert torch.equal(layer.ngram_embedding.weight_scale, scales)


@pytest.mark.parametrize("name,shape", [
    ("weight", (4, 1)),  # copy_ would silently broadcast the missing column.
    ("weight", (2, 2)),  # TP-local rows cannot stand in for the entire table.
    ("weight_scale", (4,)),
    ("weight_scale", (4, 2)),
])
def test_int8_ple_whole_table_checks_shape_before_copy(int8_table, name, shape):
    table = int8_table.ngram_embedding
    rows = torch.arange(8, dtype=torch.int8).reshape(4, 2)
    scales = torch.arange(1, 5, dtype=torch.float32).reshape(4, 1)
    valid = {"weight": rows, "weight_scale": scales}
    invalid = {**valid, name: torch.ones(shape, dtype=valid[name].dtype)}
    with pytest.raises(ValueError, match="Shape mismatch"):
        int8_table.load_weights([("ngram_embedding." + k, v) for k, v in invalid.items()])
    assert not table.weight.any() and torch.all(table.weight_scale < 0)
    int8_table.load_weights([("ngram_embedding." + k, v) for k, v in valid.items()])
    assert torch.equal(table.weight, rows[:2])
    assert torch.equal(table.weight_scale, scales[:2])


@pytest.mark.parametrize("name,invalid,reason", [
    ("shard_1.weight", torch.ones(2, 2, dtype=torch.uint8), "Expected INT8 PLE weight"),
    ("shard_1.weight", torch.ones(2, 1, dtype=torch.int8), "Shape mismatch"),
    ("shard_1.weight_scale", torch.ones(2, 2), "Shape mismatch"),
    ("weight", torch.ones(4, 1, dtype=torch.int8), "Shape mismatch"),
    ("weight_scale", torch.ones(4, 2), "Shape mismatch"),
])
def test_int8_ple_invalid_broadcast_drains_before_rejection(
    monkeypatch, int8_table, name, invalid, reason,
):
    from hcu_vllm_das.qwen4 import ple_loader

    layer = int8_table
    runtime = SimpleNamespace(weight_transfer_config=SimpleNamespace(backend="nccl"))
    monkeypatch.setattr(ple_loader, "get_current_vllm_config_or_none", lambda: runtime)
    ple_loader.ple_weight_update(layer, "start")
    try:
        # Both owned and non-local defects must be rejected only after the
        # transfer drains. Even complete subsequent rows must not be replayed.
        layer.load_weights([("ngram_embedding." + name, invalid)])
        layer.load_weights([("ngram_embedding.weight", torch.ones(4, 2, dtype=torch.int8))])
        layer.load_weights([("ngram_embedding.weight_scale", torch.ones(4, 1))])
        with pytest.raises(ValueError, match=reason):
            ple_loader.ple_weight_update(layer, "validate")
        assert not layer.ngram_embedding.weight.any()
        assert torch.all(layer.ngram_embedding.weight_scale < 0)
    finally:
        ple_loader.ple_weight_update(layer, "abort")


@pytest.mark.parametrize("mode", ["disk", "producer", "consumer"])
@pytest.mark.parametrize("declaration", ["declared", "omitted", "legacy"])
def test_slimquant_ple_explicit_int8(monkeypatch, mode, declaration):
    from hcu_vllm_das import slimquant
    from hcu_vllm_das.strict_preload import host_weights

    ns = SimpleNamespace
    cfg = ns(engram_config=ns(cpu_offload=True),
             load_config=ns(load_format="ipc_cache" if mode == "consumer" else "auto"),
             model_config=ns(hf_text_config=ns(split_ngram_parts=2)))
    for module in (ple, slimquant):
        monkeypatch.setattr(module, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(host_weights, "is_exporting_host_weights", lambda: mode == "producer")
    device = torch.device("meta" if mode == "consumer" else "cpu")
    monkeypatch.setattr(torch, "get_default_device", lambda: device)
    shards = ["table.shard_0", "table.shard_1"]
    raw = {"quant_method": "slimquant_w4a8", "activation_scheme": "dynamic"}
    if declaration != "legacy":
        raw["mixed_precision"] = {
            "experts": {"format": "pack-int4-nibble", "weight_bits": 4,
                        "scope": "per_channel", "modules": ["model.layers.*.mlp.experts.*"]},
        }
    if declaration == "declared":
        raw["mixed_precision"]["ngram_embedding"] = {
            "format": "int8", "weight_bits": 8, "scope": "per_channel", "modules": shards,
        }
    q = slimquant.SlimQuantConfig.from_config(raw)
    method = ple.from_quant_config(q, "table", "int8", split_ngram_parts=2)
    assert type(method) is ple.Qwen4ExpPLEPerRowEmbeddingMethod
    assert method.storage_dtype == torch.int8
    if declaration != "declared":
        return
    with pytest.raises(ValueError, match="shard count mismatch"):
        ple.from_quant_config(q, "table", "int8", split_ngram_parts=1)
    for modules, ignore, reason in [
        (["other.shard_0"], [], "conflicts"),
        (shards, ["table"], "conflicts"),
        (shards, shards, "conflicts"),
        (shards[:1], [], "partially declared"),
        (shards, shards[:1], "partially ignored"),
    ]:
        q.ngram_modules, q.ignore = modules, ignore
        with pytest.raises(ValueError, match=reason):
            ple.from_quant_config(q, "table", "int8", split_ngram_parts=2)


@pytest.mark.parametrize("dtype,enabled,expected", [
    ("int8", True, True),
    ("int8", False, True),
    ("fp8_e4m3", True, True),
    ("fp8_e4m3", False, True),
    ("float8_e4m3fn", True, False),
    (None, True, False),
])
def test_core_ple_owner(monkeypatch, dtype, enabled, expected):
    from hcu_vllm_das.qwen4 import native_ple, ple_loader

    monkeypatch.setattr(native_ple.hcu_env, "vllm_custom_ops_allowed", lambda: enabled)
    config = SimpleNamespace(ple_embedding_dtype=dtype)
    assert native_ple._needs_ple_loader(config) is expected
    assert native_ple._needs_ple_loader(SimpleNamespace(text_config=config)) is expected
    if not expected:
        def native(self, weights):
            assert ple_loader._PLE_CHECKPOINT_LOAD.get() is None
            return weights
        sentinel = object()
        owner = torch.nn.Module()
        owner.config = config
        assert native_ple._wrap_loader(native)(owner, sentinel) is sentinel


@pytest.mark.parametrize("enabled", [False, True])
def test_ct_sharded_embedding_without_dtype(monkeypatch, enabled):
    from hcu_vllm_das.qwen4 import native_ple

    quant = object.__new__(ple.CompressedTensorsConfig)
    weights = QuantizationArgs(num_bits=8, type="int", strategy="channel", symmetric=True)
    scheme = {"weights": weights, "format": "int-quantized"}
    quant.ignore = []
    quant.packed_modules_mapping = {}
    quant.target_scheme_map = {"Linear": scheme}
    monkeypatch.setattr(native_ple.hcu_env, "vllm_custom_ops_allowed", lambda: enabled)
    text = SimpleNamespace(split_ngram_parts=128)
    prefix = "model.layers.12.ple"
    table = f"{prefix}.ple_embedding.ngram_embedding"
    assert not native_ple._needs_ple_loader(text, quant, prefix)
    quant.target_scheme_map["re:.*other.ngram_embedding.*"] = scheme
    assert not native_ple._needs_ple_loader(text, quant, prefix)
    quant.target_scheme_map[r"re:.*\.ple_embedding\..*\.shard_\d+$"] = scheme
    assert native_ple._needs_ple_loader(text, quant, prefix)
    assert native_ple._needs_ple_loader(SimpleNamespace(text_config=text), quant, prefix)

    # Both positional and keyword Core calls must use the constructor's
    # configuration and exact layer path, even outside a global context.
    from vllm.models.qwen4_exp.amd import ple_layer

    class Layer(ple_layer.Qwen4ExpPLELayer):
        pass

    module = SimpleNamespace(
        Qwen4ExpPLELayer=Layer, Qwen4ExpNGramEmbedding=ple_layer.Qwen4ExpNGramEmbedding,
    )
    monkeypatch.setattr(native_ple, "_shared_host", lambda _: None)
    bound_tables = []

    def bind(function, bindings):
        if "Qwen4ExpNGramEmbedding" in bindings:
            return lambda *args, **kw: bound_tables.append(bindings["Qwen4ExpNGramEmbedding"])
        return function

    monkeypatch.setattr(native_ple, "bind_native", bind)
    native_ple._bind(module)
    runtime = SimpleNamespace(quant_config=quant)
    Layer(text, runtime, 12, 0, prefix)
    Layer(text, vllm_config=runtime, prefix=prefix)
    assert len(bound_tables) == 2 and bound_tables[0] is bound_tables[1]
    method = ple.from_quant_config(quant, table, split_ngram_parts=128)
    assert method.storage_dtype == torch.int8
    quant.ignore = [f"{table}.shard_127"]
    with pytest.raises(ValueError, match="same weight scheme"):
        ple.from_quant_config(quant, table, split_ngram_parts=128)
    quant.ignore = [r"re:.*\.shard_\d+$"]
    assert not native_ple._needs_ple_loader(text, quant, prefix)
    quant.ignore = []
    text.ple_embedding_dtype = "float8_e4m3fn"
    assert not native_ple._needs_ple_loader(text, quant, prefix)
    text.ple_embedding_dtype = None
    assert native_ple._needs_ple_loader(text, quant, prefix)


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_ple_master_off_uses_torch_for_device_and_pinned(monkeypatch, dtype):
    monkeypatch.setattr(ple.hcu_env, "vllm_custom_ops_allowed", lambda: False)
    monkeypatch.setattr(ple, "_lookup_scaled_ple_embedding_kernel", None)
    method = ple.Qwen4ExpPLEPerRowEmbeddingMethod(dtype)
    weight = torch.tensor([[4, -6], [-128, 120]]).to(dtype)
    scale = torch.tensor([[0.5], [0.25]])
    layer = SimpleNamespace(
        params_dtype=torch.bfloat16, embedding_dim=2, weight=weight,
        weight_scale=scale, _uva_weight=weight,
        shard_indices=SimpleNamespace(org_vocab_start_index=10, org_vocab_end_index=12),
    )
    method._uva_weight_scale = scale
    ids = torch.tensor([[-1, 1], [0, 2]], dtype=torch.int32)
    expected = torch.tensor([[[0, 0], [-32, 30]], [[2, -3], [0, 0]]], dtype=torch.bfloat16)
    torch.testing.assert_close(method.embedding(layer, ids), expected)
    output = torch.empty_like(expected)
    method.lookup_from_pinned(layer, ids.flatten() + 10, output)
    torch.testing.assert_close(output, expected)
    layer.shard_indices.org_vocab_end_index = 10
    method.lookup_from_pinned(layer, ids.flatten() + 10, output)
    torch.testing.assert_close(output, torch.zeros_like(output))


@pytest.fixture
def split_fp8(monkeypatch, tmp_path):
    from hcu_vllm_das.qwen4 import native_ple

    monkeypatch.setattr(native_ple.hcu_env, "vllm_custom_ops_allowed", lambda: True)
    quant = ple.CompressedTensorsConfig.from_config(dict(
        quant_method="compressed-tensors", format="float-quantized",
        config_groups={"FP8_DYNAMIC": dict(
            targets=["Linear"], weights=dict(type="float", num_bits=8, strategy="channel"),
            input_activations=dict(type="float", num_bits=8, strategy="token", dynamic=True))},
        ignore=[r"re:.*\.ple\.(?!ple_embedding\.ngram_embedding\.shard_\d+$).*"],
    ))
    quant.packed_modules_mapping = {}
    runtime = SimpleNamespace(
        model_config=SimpleNamespace(model=str(tmp_path), revision=None),
        load_config=SimpleNamespace(load_format="safetensors", ignore_patterns=[], download_dir=None),
        quant_config=quant,
    )
    text = SimpleNamespace(split_ngram_parts=2)
    prefix = "language_model.model.layers.1.ple"
    table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    tensors = {}
    for i in range(2):
        tensors[f"{table}.shard_{i}.weight"] = torch.full((2, 2), i + 1.).to(torch.float8_e4m3fn)
        tensors[f"{table}.shard_{i}.weight_scale"] = torch.tensor([[0.25], [0.5]], dtype=torch.bfloat16)

    def needs(path=prefix):
        return native_ple._needs_ple_loader(text, quant, path, runtime=runtime)

    return SimpleNamespace(tensors=tensors, runtime=runtime, text=text, prefix=prefix,
                           table=table, needs=needs, path=tmp_path / "model.safetensors")


@pytest.mark.parametrize("enabled", [False, True])
def test_linear_fp8_uses_proven_ple_rows(split_fp8, int8_table, monkeypatch, enabled):
    from safetensors.torch import save_file
    from hcu_vllm_das.qwen4 import fp8_ple

    case = split_fp8
    monkeypatch.setattr(ple.hcu_env, "vllm_custom_ops_allowed", lambda: enabled)
    case.tensors[case.table + ".shard_0.hashstats_counts"] = torch.ones(2)
    case.tensors[case.table + ".token_lookup"] = torch.arange(2)
    save_file(case.tensors, str(case.path))
    assert case.needs()
    monkeypatch.setattr(fp8_ple, "_read_tables", lambda _: pytest.fail("rescanned checkpoint"))
    assert not case.needs("language_model.model.layers.2.ple")
    assert case.needs("model.layers.1.ple")
    method = ple.from_quant_config(case.runtime.quant_config,
                                   case.prefix + ".ple_embedding.ngram_embedding",
                                   split_ngram_parts=2)
    assert type(method) is ple.Qwen4ExpPLEChannelFp8EmbeddingMethod
    table = int8_table.ngram_embedding
    table.quant_method = method
    method.create_weights(table, 2, [2], 2, 4, torch.bfloat16, weight_loader=table.weight_loader)
    loaded = int8_table.load_weights((name.split(".ple_embedding.")[1], value)
                                     for name, value in case.tensors.items())
    assert loaded == {"ngram_embedding.weight", "ngram_embedding.weight_scale"}
    assert torch.equal(table.weight.float(), torch.ones(2, 2))
    assert torch.equal(table.weight_scale, torch.tensor([[0.25], [0.5]]))


@pytest.mark.parametrize("case", ["bf16", "missing", "mixed", "scalar", "ambiguous", "unknown"])
def test_linear_fp8_never_guesses_ple_storage(split_fp8, case):
    from safetensors.torch import save_file

    fixture = split_fp8
    tensors = fixture.tensors
    last = fixture.table + ".shard_1"
    if case == "bf16":
        tensors = {k: v.bfloat16() for k, v in tensors.items() if k.endswith(".weight")}
    elif case == "missing":
        del tensors[last + ".weight_scale"]
    elif case == "mixed":
        tensors[last + ".weight"] = torch.ones((2, 2), dtype=torch.bfloat16)
    elif case == "scalar":
        tensors[last + ".weight_scale"] = torch.ones(1)
    elif case == "unknown":
        tensors[last + ".token_lookup_extra"] = torch.arange(2)
    else:
        tensors["language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight"] = torch.ones(2, 2)
    save_file(tensors, str(fixture.path))
    if case == "bf16":
        assert not fixture.needs()
    else:
        with pytest.raises(ValueError, match="FP8 PLE"):
            fixture.needs()


@pytest.mark.parametrize("enabled", [False, True])
def test_linear_fp8_respects_ple_overrides(split_fp8, monkeypatch, enabled):
    from hcu_vllm_das.qwen4 import fp8_ple, native_ple

    monkeypatch.setattr(native_ple.hcu_env, "vllm_custom_ops_allowed", lambda: enabled)
    monkeypatch.setattr(fp8_ple, "_read_tables", lambda _: pytest.fail("unexpected header scan"))
    case = split_fp8
    quant = case.runtime.quant_config
    name = case.prefix + ".ple_embedding.ngram_embedding.shard_1"
    quant.target_scheme_map[name] = quant.target_scheme_map["Linear"]
    assert not case.needs()
    del quant.target_scheme_map[name]
    quant.ignore.append(name)
    assert not case.needs()
    quant.ignore.pop()
    case.text.ple_embedding_dtype = "float8_e4m3fn"
    assert not case.needs()
    case.text.ple_embedding_dtype = None
    for fmt in ("dummy", "ipc_cache"):
        case.runtime.load_config.load_format = fmt
        assert not case.needs()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("missing", [None, "row scales", "embedding rows"])
@pytest.mark.parametrize("dtype", ["int8", None])
def test_core_ple_loader_reentry(monkeypatch, int8_table, missing, dtype, enabled):
    from hcu_vllm_das.qwen4 import native_ple, ple_loader

    monkeypatch.setattr(native_ple.hcu_env, "vllm_custom_ops_allowed", lambda: enabled)
    config = SimpleNamespace(ple_embedding_dtype=dtype, split_ngram_parts=2)
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: None)

    class Owner(torch.nn.Module):
        @native_ple._wrap_loader
        def load_weights(self, groups):
            for group in groups:
                self.table.load_weights(group)
            return "loaded"

    model = Owner()
    model.config = SimpleNamespace(text_config=config)
    model.table = int8_table
    rows = torch.tensor([[-128, 127], [-1, 0]], dtype=torch.int8)
    scales = torch.tensor([[0.5], [0.25]])
    groups = []
    if missing != "embedding rows":
        groups.append([("ngram_embedding.shard_0.weight", rows)])
    if missing != "row scales":
        groups.append([("ngram_embedding.shard_0.weight_scale", scales)])
    if missing is None:
        assert model.load_weights(iter(groups)) == "loaded"
        assert model.load_weights(iter(reversed(groups))) == "loaded"
        assert torch.equal(model.table.ngram_embedding.weight, rows)
        assert torch.equal(model.table.ngram_embedding.weight_scale, scales)
    else:
        with pytest.raises(ValueError, match=f"missing {missing}"):
            model.load_weights(iter(groups))
    assert ple_loader._PLE_CHECKPOINT_LOAD.get() is None
