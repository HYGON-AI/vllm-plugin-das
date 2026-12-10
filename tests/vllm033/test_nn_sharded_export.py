"""Real Core saver/loader round trips for the opted-in physical NN layout."""

import importlib
import importlib.util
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
    with pytest.raises(RuntimeError, match="view size is not compatible"):
        original(model, str(tmp_path))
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
    loader.load_weights(restored, SimpleNamespace(model=str(tmp_path), model_weights=None))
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
def test_nn_cpu_copies_are_released_between_shards(exporter, tmp_path, monkeypatch, weights_per_shard):
    import safetensors.torch

    owner, core, original = exporter
    model = torch.nn.Module()
    for index in range(8):
        weight = torch.arange(1024, dtype=torch.bfloat16).reshape(32, 32) + index
        parameter = torch.nn.Parameter(weight.t().contiguous().t())
        parameter._hcu_qwen2_nn_layout = True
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
        assert tensor.stride() == (1, 32)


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
