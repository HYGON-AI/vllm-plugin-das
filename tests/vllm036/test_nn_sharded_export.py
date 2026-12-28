"""Real Core saver/loader round trips for the opted-in physical NN layout."""

import importlib
import importlib.util
import os
from types import SimpleNamespace
import weakref

import pytest
import torch


METHODS = [
    (module, method) for module, method in (
        ("distill_qwen_dense", "DistillNNLinearMethod"), ("qwq_dense", "QwQNNMethod"),
    ) if importlib.util.find_spec("hcu_vllm_das." + module) is not None
]


@pytest.fixture
def exporter(monkeypatch):
    from hcu_adapter.extensions import ExtensionCommitError
    from hcu_vllm_das import nn_export
    from hcu_vllm_das.adapter_api import adapter_module
    from vllm.model_executor.model_loader import sharded_state_loader as core
    import vllm.distributed as distributed

    original = core.ShardedStateLoader.save_model
    original = getattr(original, "__wrapped__", original)
    monkeypatch.setattr(core.ShardedStateLoader, "save_model", staticmethod(original))
    original_load = core.ShardedStateLoader.load_weights
    original_load = getattr(original_load, "__wrapped__", original_load)
    monkeypatch.setattr(core.ShardedStateLoader, "load_weights", original_load)
    monkeypatch.setattr(nn_export, "_publication", None)
    monkeypatch.setattr(nn_export, "_lifecycle", adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
        runtime_action="qwen2-nn-export", error_type=ExtensionCommitError,
    ))
    for name in ("get_tensor_model_parallel_rank", "get_pipeline_model_parallel_rank"):
        monkeypatch.setattr(distributed, name, lambda: 0)
    for name in ("get_tp_group", "get_pp_group"):
        monkeypatch.setattr(distributed, name, lambda: SimpleNamespace(world_size=1))
    return nn_export, core, original


def make_model(tied):
    model = torch.nn.Module()
    model.projection = torch.nn.Linear(4, 3, bias=True, dtype=torch.bfloat16)
    with torch.no_grad():
        model.projection.weight.copy_(torch.arange(12).reshape(3, 4))
        model.projection.bias.copy_(torch.arange(3))
    model.register_buffer("buffer", torch.arange(2))
    if tied:
        model.alias = model.projection.weight
    return model


@pytest.mark.parametrize("module_name,method_name", METHODS)
@pytest.mark.parametrize("tied", [False, True])
def test_real_sharded_export_reload_preserves_logical_values_and_live_nn_layout(
    exporter, tmp_path, module_name, method_name, tied,
):
    from vllm.config import LoadConfig

    owner, core, original = exporter
    method_type = getattr(importlib.import_module("hcu_vllm_das." + module_name), method_name)
    model = make_model(tied)
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    method = method_type()
    method.process_weights_after_loading(model.projection)
    weight = model.projection.weight
    pointer, stride = weight.data_ptr(), weight.stride()
    assert stride == (1, 3)
    # Core 0.36 computes storage ranges from strides and materializes the
    # individual tensors on save. Check the original path before installing.
    native = tmp_path / "native"
    native.mkdir()
    original(model, str(native))
    native_loader = core.ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    native_state = dict(native_loader.iterate_over_files(
        sorted(str(path) for path in native.glob("*.safetensors"))
    ))
    assert "projection.weight" in native_state
    for name, tensor in native_state.items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
    assert (weight.data_ptr(), weight.stride()) == (pointer, stride)
    owner.install()
    owner.install()
    core.ShardedStateLoader.save_model(model, str(tmp_path), max_size=32)
    assert len(list(tmp_path.glob("*.safetensors"))) > 1
    assert model.projection.weight is weight
    assert (weight.data_ptr(), weight.stride()) == (pointer, stride)
    loader = core.ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    exported = dict(loader.iterate_over_files(sorted(str(path) for path in tmp_path.glob("*.safetensors"))))
    for name, tensor in exported.items():
        assert tensor.is_contiguous()
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
    assert len(exported) == len(core.ShardedStateLoader._filter_subtensors(make_model(tied).state_dict()))
    restored = make_model(tied)
    with torch.no_grad():
        for parameter in restored.parameters():
            parameter.zero_()
    loader.load_weights(restored, SimpleNamespace(model=str(tmp_path), revision=None, model_weights=None))
    for name, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
    method.process_weights_after_loading(restored.projection)
    inputs = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    actual = method.apply(restored.projection, inputs, restored.projection.bias)
    reference = torch.nn.functional.linear(inputs, expected["projection.weight"], expected["projection.bias"])
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert restored.projection.weight.stride() == stride
    if tied:
        assert restored.alias is restored.projection.weight


def test_unmarked_model_passes_through_without_state_copies(exporter, tmp_path, monkeypatch):
    owner, core, original = exporter
    model = make_model(False)
    observed = []
    original_filter = core.ShardedStateLoader._filter_subtensors

    def inspect_state(state):
        observed.append(state["projection.weight"].data_ptr())
        return original_filter(state)

    monkeypatch.setattr(core.ShardedStateLoader, "_filter_subtensors", staticmethod(inspect_state))
    owner.install()
    core.ShardedStateLoader.save_model(model, str(tmp_path))
    assert observed == [model.projection.weight.data_ptr()]


def test_state_dict_only_checkpoint_keeps_official_saver_contract(exporter, tmp_path):
    from safetensors.torch import load_file

    owner, core, original = exporter
    state = {"projection.weight": torch.arange(12).reshape(3, 4), "buffer": torch.arange(2)}

    class LogicalCheckpoint:
        def state_dict(self):
            return state

    reference = tmp_path / "reference"
    reference.mkdir()
    actual = tmp_path / "actual"
    actual.mkdir()
    original(LogicalCheckpoint(), str(reference), max_size=96)
    owner.install()
    core.ShardedStateLoader.save_model(LogicalCheckpoint(), str(actual), max_size=96)
    assert sorted(path.name for path in actual.iterdir()) == sorted(path.name for path in reference.iterdir())
    for path in actual.iterdir():
        expected = load_file(str(reference / path.name))
        exported = load_file(str(path))
        assert exported.keys() == expected.keys()
        for name in expected:
            torch.testing.assert_close(exported[name], expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("weights_per_shard", [1, 2])
@pytest.mark.parametrize("mixed", [False, True])
def test_nn_cpu_copies_are_released_between_shards(
    exporter, tmp_path, monkeypatch, weights_per_shard, mixed,
):
    import safetensors.torch

    owner, core, original = exporter
    model = torch.nn.Module()
    for index in range(8):
        weight = torch.arange(1024, dtype=torch.bfloat16).reshape(32, 32) + index
        marked = not mixed or index % 2 == 0
        parameter = torch.nn.Parameter(weight.t().contiguous().t() if marked else weight)
        parameter._hcu_qwen2_nn_layout = marked
        model.register_parameter("weight_" + str(index), parameter)
    tracked = {}
    original_to = torch.Tensor.to
    original_contiguous = torch.Tensor.contiguous

    def track(source, result):
        if result.data_ptr() != source.data_ptr() and result.is_contiguous():
            tracked[id(result)] = weakref.ref(result)
        return result

    def convert(source, *args, **kwargs):
        return track(source, original_to(source, *args, **kwargs))

    def contiguous(source, *args, **kwargs):
        return track(source, original_contiguous(source, *args, **kwargs))

    monkeypatch.setattr(torch.Tensor, "to", convert)
    monkeypatch.setattr(torch.Tensor, "contiguous", contiguous)
    saved_counts = []
    original_save = safetensors.torch.save_file

    def save_shard(state, path):
        live = sum(reference() is not None for reference in tracked.values())
        assert live <= weights_per_shard
        assert live == len(state)
        saved_counts.append(live)
        original_save(state, path)

    monkeypatch.setattr(safetensors.torch, "save_file", save_shard)
    owner.install()
    core.ShardedStateLoader.save_model(model, str(tmp_path), max_size=2048 * weights_per_shard)
    assert saved_counts == [weights_per_shard] * (8 // weights_per_shard)
    assert all(reference() is None for reference in tracked.values())
    exported = {}
    for path in tmp_path.glob("*.safetensors"):
        exported.update(safetensors.torch.load_file(str(path)))
    assert exported.keys() == model.state_dict().keys()
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(exported[name], tensor, rtol=0, atol=0)
        expected_stride = (1, 32) if not mixed or int(name.split("_")[-1]) % 2 == 0 else (32, 1)
        assert tensor.stride() == expected_stride


def assert_mixed_export_stages_cpu_copies(exporter, tmp_path, monkeypatch, device, max_size, tied):
    import safetensors.torch
    from vllm.config import LoadConfig

    owner, core, original = exporter
    model = make_model(tied).to(device)
    model.embedding = torch.nn.Embedding(5, 4, dtype=torch.bfloat16, device=device)
    model.norm = torch.nn.LayerNorm(4, dtype=torch.bfloat16, device=device)
    reference = tmp_path / "reference"
    actual = tmp_path / "actual"
    reference.mkdir()
    actual.mkdir()
    original(model, str(reference), max_size=max_size)
    model.projection.weight.data = model.projection.weight.data.t().contiguous().t()
    model.projection.weight._hcu_qwen2_nn_layout = True
    expected = {name: tensor.to(device="cpu", copy=True) for name, tensor in model.state_dict().items()}
    snapshots = {name: (parameter, parameter.untyped_storage(), parameter.stride())
                 for name, parameter in model.named_parameters(remove_duplicate=False)}
    live_state = model.state_dict()
    staged = []
    saved_names = set()
    original_save = safetensors.torch.save_file

    def save_shard(state, path):
        assert all(reference() is None for reference in staged)
        for name, tensor in state.items():
            assert tensor.device.type == "cpu"
            assert tensor.is_contiguous()
            assert tensor.untyped_storage().data_ptr() != live_state[name].untyped_storage().data_ptr()
            assert tensor.dtype == live_state[name].dtype
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
            staged.append(weakref.ref(tensor))
        saved_names.update(state)
        original_save(state, path)

    monkeypatch.setattr(safetensors.torch, "save_file", save_shard)
    owner.install()
    core.ShardedStateLoader.save_model(model, str(actual), max_size=max_size)
    assert all(reference() is None for reference in staged)
    assert {path.name for path in actual.iterdir()} == {path.name for path in reference.iterdir()}
    for path in actual.iterdir():
        baseline = safetensors.torch.load_file(str(reference / path.name))
        exported = safetensors.torch.load_file(str(path))
        assert exported.keys() == baseline.keys()
        for name in exported:
            torch.testing.assert_close(exported[name], baseline[name], rtol=0, atol=0)
    assert saved_names == set(expected) - ({"projection.weight"} if tied else set())
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(-7)
    loader = core.ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    loader.load_weights(model, SimpleNamespace(model=str(actual), revision=None, model_weights=None))
    for name, parameter in model.named_parameters(remove_duplicate=False):
        original_parameter, storage, stride = snapshots[name]
        assert parameter is original_parameter
        assert parameter.untyped_storage() is storage and parameter.stride() == stride
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor.cpu(), expected[name], rtol=0, atol=0)
    assert model.projection.weight._hcu_qwen2_nn_layout is True
    if tied:
        assert model.alias is model.projection.weight


@pytest.mark.parametrize("max_size", [None, 16, 32, 96])
@pytest.mark.parametrize("tied", [False, True])
def test_mixed_nn_export_stages_independent_cpu_copies(exporter, tmp_path, monkeypatch, max_size, tied):
    assert_mixed_export_stages_cpu_copies(exporter, tmp_path, monkeypatch, "cpu", max_size, tied)


@pytest.mark.hcu
@pytest.mark.skipif(os.getenv("VLLM036_HCU_TEST") != "1", reason="requires prepared HCU")
@pytest.mark.parametrize("max_size", [None, 16, 32, 96])
@pytest.mark.parametrize("tied", [False, True])
def test_hcu_mixed_nn_export_stages_cpu_copies_and_reloads(exporter, tmp_path, monkeypatch, max_size, tied):
    assert_mixed_export_stages_cpu_copies(exporter, tmp_path, monkeypatch, "cuda", max_size, tied)


@pytest.mark.parametrize("max_size", [None, 16, 32, 96, 1000])
@pytest.mark.parametrize("pattern", [None, "tp-{rank}-chunk-{part}.safetensors"])
def test_streaming_export_matches_core_shard_boundaries(exporter, tmp_path, max_size, pattern):
    from safetensors.torch import load_file

    owner, core, original = exporter
    model = make_model(True)
    reference = tmp_path / "reference"
    reference.mkdir()
    actual = tmp_path / "actual"
    actual.mkdir()
    original(model, str(reference), pattern=pattern, max_size=max_size)
    model.projection.weight.data = model.projection.weight.data.t().contiguous().t()
    model.projection.weight._hcu_qwen2_nn_layout = True
    owner.install()
    core.ShardedStateLoader.save_model(model, str(actual), pattern=pattern, max_size=max_size)
    assert sorted(path.name for path in actual.iterdir()) == sorted(path.name for path in reference.iterdir())
    for path in actual.iterdir():
        expected = load_file(str(reference / path.name))
        exported = load_file(str(path))
        assert exported.keys() == expected.keys()
        for name in expected:
            torch.testing.assert_close(exported[name], expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("partial", [False, True])
def test_buffer_alias_is_preserved_or_rejected_before_serialization(exporter, tmp_path, partial):
    owner, core, original = exporter
    model = make_model(False)
    model.projection.weight.data = model.projection.weight.data.t().contiguous().t()
    model.projection.weight._hcu_qwen2_nn_layout = True
    weight = model.projection.weight
    model.register_buffer("alias_buffer", weight.detach()[:2] if partial else weight.detach())
    owner.install()
    if partial:
        with pytest.raises(RuntimeError, match="identical aliases or disjoint"):
            core.ShardedStateLoader.save_model(model, str(tmp_path))
        assert not list(tmp_path.glob("*.safetensors"))
    else:
        from safetensors.torch import load_file

        core.ShardedStateLoader.save_model(model, str(tmp_path))
        state = load_file(str(next(tmp_path.glob("*.safetensors"))))
        assert "projection.weight" not in state
        torch.testing.assert_close(state["alias_buffer"], weight, rtol=0, atol=0)
    assert model.projection.weight is weight and weight.stride() == (1, 3)


@pytest.mark.parametrize("preserve_metadata", [False, True])
def test_foreign_exporter_is_rejected_and_failure_latches(exporter, monkeypatch, preserve_metadata):
    from functools import wraps
    from hcu_adapter.extensions import ExtensionCommitError

    owner, core, original = exporter
    foreign = lambda model, path, pattern=None, max_size=None: None
    if preserve_metadata:
        foreign = wraps(original)(foreign)
    monkeypatch.setattr(core.ShardedStateLoader, "save_model", staticmethod(foreign))
    with pytest.raises(ExtensionCommitError, match="official v0.33"):
        owner.install()
    assert core.ShardedStateLoader.save_model is foreign
    monkeypatch.setattr(core.ShardedStateLoader, "save_model", staticmethod(original))
    with pytest.raises(ExtensionCommitError, match="official v0.33"):
        owner.check_health()


def test_exporter_health_rejects_late_replacement(exporter, monkeypatch):
    from hcu_adapter.extensions import ExtensionCommitError

    owner, core, original = exporter
    owner.install()
    monkeypatch.setattr(core.ShardedStateLoader, "save_model", staticmethod(original))
    with pytest.raises(ExtensionCommitError, match="changed owner"):
        owner.check_health()


@pytest.mark.parametrize("module_name,method_name", METHODS)
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("max_size", [None, 32])
@pytest.mark.parametrize("pattern", [None, "tp-{rank}-chunk-{part}.safetensors"])
def test_sharded_reload_updates_live_nn_storage(
    exporter, tmp_path, module_name, method_name, tied, max_size, pattern,
):
    from vllm.config import LoadConfig

    owner, core, original = exporter
    method_type = getattr(importlib.import_module("hcu_vllm_das." + module_name), method_name)
    model = make_model(tied)
    method = method_type()
    method.process_weights_after_loading(model.projection)
    weight = model.projection.weight
    storage = weight.untyped_storage()
    pointer, stride = weight.data_ptr(), weight.stride()
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    owner.install()
    core.ShardedStateLoader.save_model(model, str(tmp_path), pattern=pattern, max_size=max_size)
    loader = core.ShardedStateLoader(LoadConfig(
        load_format="sharded_state", model_loader_extra_config={"pattern": pattern},
    ))
    config = SimpleNamespace(model="unused-model-path", revision=None, model_weights=str(tmp_path))
    for replacement in (-7, -11):
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(replacement)
        loader.load_weights(model, config)
        assert model.projection.weight is weight
        assert weight.untyped_storage() is storage
        assert (weight.data_ptr(), weight.stride()) == (pointer, stride)
        assert weight._hcu_qwen2_nn_layout is True
        if tied:
            assert model.alias is weight
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
        inputs = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
        torch.testing.assert_close(
            method.apply(model.projection, inputs, model.projection.bias),
            torch.nn.functional.linear(inputs, expected["projection.weight"], expected["projection.bias"]),
            rtol=0, atol=0,
        )


def test_nn_reload_retains_core_padding_dtype_and_errors(exporter, tmp_path):
    from safetensors.torch import save_file
    from vllm.config import LoadConfig

    owner, core, original = exporter
    model = make_model(False)
    model.projection.weight.data = model.projection.weight.data.t().contiguous().t()
    model.projection.weight._hcu_qwen2_nn_layout = True
    weight = model.projection.weight
    pointer, stride = weight.data_ptr(), weight.stride()
    checkpoint = {"projection.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
                  "projection.bias": torch.arange(3, dtype=torch.float32),
                  "buffer": model.buffer.clone()}
    path = tmp_path / "model-rank-0-part-0.safetensors"
    save_file(checkpoint, str(path))
    owner.install()
    loader = core.ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    config = SimpleNamespace(model=str(tmp_path), revision=None, model_weights=None)
    with torch.no_grad():
        weight.fill_(-7)
    loader.load_weights(model, config)
    expected = torch.full_like(weight, -7)
    expected[:2, :3].copy_(checkpoint["projection.weight"])
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)
    assert model.projection.weight is weight
    assert (weight.data_ptr(), weight.stride()) == (pointer, stride)
    save_file({name: tensor for name, tensor in checkpoint.items() if name != "projection.bias"}, str(path))
    with pytest.raises(ValueError, match="Missing keys.*projection.bias"):
        loader.load_weights(model, config)
    path.unlink()
    with pytest.raises(ValueError, match="Could not find checkpoint files"):
        loader.load_weights(model, config)
    owner.check_health()


def test_concurrent_nn_and_ordinary_reload_do_not_patch_loader_state(exporter, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from vllm.config import LoadConfig

    owner, core, original = exporter
    packed = make_model(False)
    ordinary = make_model(False)
    packed.projection.weight.data = packed.projection.weight.data.t().contiguous().t()
    packed.projection.weight._hcu_qwen2_nn_layout = True
    owner.install()
    core.ShardedStateLoader.save_model(packed, str(tmp_path))
    loader = core.ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    original_iterator = loader.iterate_over_files
    original_filter = core.ShardedStateLoader._filter_subtensors
    barrier = Barrier(2, timeout=30)
    snapshots = [(model.projection.weight, model.projection.weight.untyped_storage(),
                  model.projection.weight.stride()) for model in (packed, ordinary)]

    def iterate(paths):
        assert core.ShardedStateLoader._filter_subtensors is original_filter
        assert "_filter_subtensors" not in loader.__dict__
        barrier.wait()
        yield from original_iterator(paths)

    monkeypatch.setattr(loader, "iterate_over_files", iterate)
    config = SimpleNamespace(model=str(tmp_path), revision=None, model_weights=None)
    with torch.no_grad():
        packed.projection.weight.zero_()
        ordinary.projection.weight.zero_()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(loader.load_weights, model, config) for model in (packed, ordinary)]
        for future in futures:
            future.result(timeout=60)
    expected = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    for model, (weight, storage, stride) in zip((packed, ordinary), snapshots):
        assert model.projection.weight is weight
        assert weight.untyped_storage() is storage and weight.stride() == stride
        torch.testing.assert_close(weight, expected, rtol=0, atol=0)
    assert core.ShardedStateLoader._filter_subtensors is original_filter
    assert "_filter_subtensors" not in loader.__dict__
    owner.check_health()


def test_nn_reload_iterator_failure_keeps_ordinary_loader_and_core_filter(exporter, tmp_path, monkeypatch):
    from vllm.config import LoadConfig

    owner, core, original = exporter
    model = make_model(False)
    model.projection.weight.data = model.projection.weight.data.t().contiguous().t()
    model.projection.weight._hcu_qwen2_nn_layout = True
    owner.install()
    core.ShardedStateLoader.save_model(model, str(tmp_path))
    loader = core.ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    original_filter = core.ShardedStateLoader._filter_subtensors
    original_iterator = loader.iterate_over_files

    def failure(paths):
        raise RuntimeError("iterator failure")

    monkeypatch.setattr(loader, "iterate_over_files", failure)
    config = SimpleNamespace(model=str(tmp_path), revision=None, model_weights=None)
    with pytest.raises(RuntimeError, match="iterator failure"):
        loader.load_weights(model, config)
    assert core.ShardedStateLoader._filter_subtensors is original_filter
    assert "_filter_subtensors" not in loader.__dict__
    monkeypatch.setattr(loader, "iterate_over_files", original_iterator)
    loader.load_weights(make_model(False), config)
    loader.load_weights(model, config)
    owner.check_health()


@pytest.mark.parametrize("preserve_metadata", [False, True])
def test_foreign_loader_is_rejected_before_any_publication(exporter, monkeypatch, preserve_metadata):
    from functools import wraps
    from hcu_adapter.extensions import ExtensionCommitError

    owner, core, original = exporter
    original_load = core.ShardedStateLoader.load_weights
    foreign = lambda self, model, model_config: None
    if preserve_metadata:
        foreign = wraps(original_load)(foreign)
    monkeypatch.setattr(core.ShardedStateLoader, "load_weights", foreign)
    with pytest.raises(ExtensionCommitError, match="official v0.33 sharded loader"):
        owner.install()
    assert core.ShardedStateLoader.load_weights is foreign
    assert core.ShardedStateLoader.save_model is original
    monkeypatch.setattr(core.ShardedStateLoader, "load_weights", original_load)
    with pytest.raises(ExtensionCommitError, match="official v0.33 sharded loader"):
        owner.check_health()


def test_health_rejects_late_loader_replacement(exporter, monkeypatch):
    from hcu_adapter.extensions import ExtensionCommitError

    owner, core, original = exporter
    original_load = core.ShardedStateLoader.load_weights
    owner.install()
    monkeypatch.setattr(core.ShardedStateLoader, "load_weights", original_load)
    with pytest.raises(ExtensionCommitError, match="changed owner"):
        owner.check_health()


@pytest.mark.parametrize("partial", [False, True])
def test_reload_buffer_aliases_are_preserved_or_rejected_before_writes(exporter, tmp_path, partial):
    from vllm.config import LoadConfig

    owner, core, original = exporter
    model = make_model(False)
    model.projection.weight.data = model.projection.weight.data.t().contiguous().t()
    model.projection.weight._hcu_qwen2_nn_layout = True
    weight = model.projection.weight
    model.register_buffer("alias_buffer", weight.detach())
    expected = weight.detach().clone()
    owner.install()
    core.ShardedStateLoader.save_model(model, str(tmp_path))
    if partial:
        model.alias_buffer = weight.detach()[:2]
    with torch.no_grad():
        weight.fill_(-7)
    loader = core.ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    config = SimpleNamespace(model=str(tmp_path), revision=None, model_weights=None)
    if partial:
        with pytest.raises(RuntimeError, match="identical aliases or disjoint"):
            loader.load_weights(model, config)
        assert torch.all(weight == -7)
    else:
        loader.load_weights(model, config)
        torch.testing.assert_close(weight, expected, rtol=0, atol=0)
        torch.testing.assert_close(model.alias_buffer, expected, rtol=0, atol=0)
    assert model.alias_buffer.untyped_storage() is weight.untyped_storage()


@pytest.mark.parametrize("module_name,method_name", METHODS)
def test_mixed_nn_and_uva_reload_preserves_both_storages(exporter, tmp_path, module_name, method_name):
    from vllm.config import LoadConfig

    owner, core, original = exporter
    model = make_model(False)
    model.offloaded = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
    model.offloaded.weight._vllm_is_uva_offloaded = True
    method_type = getattr(importlib.import_module("hcu_vllm_das." + module_name), method_name)
    method_type().process_weights_after_loading(model.projection)
    method_type().process_weights_after_loading(model.offloaded)
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    snapshots = {name: (parameter, parameter.untyped_storage(), parameter.stride())
                 for name, parameter in model.named_parameters()}
    owner.install()
    core.ShardedStateLoader.save_model(model, str(tmp_path))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    loader = core.ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    loader.load_weights(model, SimpleNamespace(model=str(tmp_path), revision=None, model_weights=None))
    for name, parameter in model.named_parameters():
        original_parameter, storage, stride = snapshots[name]
        assert parameter is original_parameter
        assert parameter.untyped_storage() is storage and parameter.stride() == stride
        torch.testing.assert_close(parameter, expected[name], rtol=0, atol=0)
    assert model.offloaded.weight._vllm_is_uva_offloaded is True
    assert not getattr(model.offloaded.weight, "_hcu_qwen2_nn_layout", False)
    assert model.projection.weight._hcu_qwen2_nn_layout is True
