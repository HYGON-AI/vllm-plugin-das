"""Real Core sharded reload into fresh and already-packed GLM4 parameters."""

from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das import glm4_nn
from tests.vllm033.test_nn_sharded_export import exporter
from vllm.config import LoadConfig
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.model_loader import ShardedStateLoader
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.v1.worker.gpu_worker import Worker


def make_model(monkeypatch, tied):
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1)
    model = torch.nn.Module()
    model.projection = torch.nn.Module()
    model.projection.weight = ModelWeightParameter(
        data=torch.randn(6, 4, dtype=torch.bfloat16), input_dim=1, output_dim=0,
        weight_loader=lambda parameter, loaded: parameter.data.copy_(loaded),
    )
    model.projection.bias = torch.nn.Parameter(torch.randn(6, dtype=torch.bfloat16))
    model.projection.quant_method = UnquantizedLinearMethod()
    from vllm.platforms import current_platform
    if current_platform.is_cpu():
        model.projection._cpu_skip_gemm_dispatch = True
        model.projection.quant_method.process_weights_after_loading(model.projection)
    model.register_buffer("buffer", torch.arange(3))
    if tied:
        model.alias = model.projection
    return model


def install_worker(model):
    worker = object.__new__(Worker)
    worker.model_runner = SimpleNamespace(model=model)
    glm4_nn._install_sharded_state_export(worker)
    return worker


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("qwen_hook_first", [False, True])
@pytest.mark.parametrize("max_size", [32, 48, 64, None])
@pytest.mark.parametrize("saver", ["worker", "core"])
def test_same_directory_export_keeps_core_shard_boundaries_and_cold_reload(
    exporter, tmp_path, monkeypatch, tied, qwen_hook_first, max_size, saver,
):
    from safetensors.torch import load_file

    owner, core, original = exporter
    if qwen_hook_first:
        owner.install()
    model = make_model(monkeypatch, tied)
    del model.buffer
    del model.projection.bias
    worker = object.__new__(Worker)
    worker.model_runner = SimpleNamespace(model=model)
    worker.save_sharded_state(str(tmp_path), max_size=max_size)
    initial_shards = {
        filename.name: set(load_file(filename))
        for filename in tmp_path.glob("*.safetensors")
    }
    if max_size == 32:
        assert initial_shards["model-rank-0-part-0.safetensors"] == set()
    glm4_nn.pack_linear(model.projection)
    glm4_nn._install_sharded_state_export(worker)
    with torch.no_grad():
        model.projection.weight.add_(1)
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    if saver == "worker":
        worker.save_sharded_state(str(tmp_path), max_size=max_size)
    else:
        ShardedStateLoader.save_model(model, str(tmp_path), max_size=max_size)
    final_shards = {
        filename.name: set(load_file(filename))
        for filename in tmp_path.glob("*.safetensors")
    }
    restored = make_model(monkeypatch, tied)
    del restored.buffer
    del restored.projection.bias
    with torch.no_grad():
        for tensor in restored.state_dict().values():
            tensor.zero_()
    loader = ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    loader.load_weights(restored, SimpleNamespace(model=str(tmp_path), model_weights=None, revision=None))
    assert final_shards == initial_shards
    for name, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
    if tied:
        assert restored.alias.weight is restored.projection.weight


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("same_model", [False, True])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("qwen_hook_first", [False, True])
def test_sharded_reload_preserves_values_storage_and_dispatch(
    exporter, tmp_path, monkeypatch, packed, same_model, tied, qwen_hook_first,
):
    from safetensors.torch import load_file, save_file

    owner, core, original = exporter
    if qwen_hook_first:
        owner.install()
    model = make_model(monkeypatch, tied)
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    if packed:
        glm4_nn.pack_linear(model.projection)
        worker = install_worker(model)
        worker.save_sharded_state(str(tmp_path), max_size=48)
    else:
        ShardedStateLoader.save_model(model, str(tmp_path), max_size=48)
    restored = model if same_model else make_model(monkeypatch, tied)
    weight = restored.projection.weight
    storage, pointer, stride = weight.untyped_storage(), weight.data_ptr(), weight.stride()
    weight_loader = weight.weight_loader
    dispatch = restored.projection.quant_method._gemm_impl
    loader = ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    loader_state = dict(loader.__dict__)
    filtering = ShardedStateLoader._filter_subtensors
    for wave in range(2):
        if wave:
            for filename in tmp_path.glob("*.safetensors"):
                state = load_file(filename)
                save_file({name: tensor + 1 for name, tensor in state.items()}, filename)
            expected = {name: tensor + 1 for name, tensor in expected.items()}
        with torch.no_grad():
            for tensor in restored.state_dict().values():
                tensor.zero_()
        loader.load_weights(restored, SimpleNamespace(model=str(tmp_path), model_weights=None, revision=None))
        assert restored.projection.weight is weight
        assert weight.untyped_storage() is storage
        assert (weight.data_ptr(), weight.stride()) == (pointer, stride)
        assert weight.weight_loader is weight_loader
        assert (weight.input_dim, weight.output_dim) == (1, 0)
        assert restored.projection.quant_method._gemm_impl is dispatch
        assert bool(getattr(weight, "_hcu_glm4_nn_layout", False)) == (packed and same_model)
        assert loader.__dict__ == loader_state
        assert ShardedStateLoader._filter_subtensors is filtering
        for name, tensor in restored.state_dict().items():
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
        if tied:
            assert restored.alias.weight is weight
        inputs = torch.randn(3, 4, dtype=torch.bfloat16)
        torch.testing.assert_close(
            restored.projection.quant_method.apply(restored.projection, inputs, restored.projection.bias),
            torch.nn.functional.linear(inputs, expected["projection.weight"], expected["projection.bias"]),
            rtol=0.02, atol=0.03125,
        )


def test_glm_reload_keeps_core_padding_dtype_and_missing_key_semantics(exporter, tmp_path, monkeypatch):
    from safetensors.torch import save_file

    model = make_model(monkeypatch, False)
    glm4_nn.pack_linear(model.projection)
    install_worker(model)
    weight = model.projection.weight
    pointer, stride = weight.data_ptr(), weight.stride()
    checkpoint = {"projection.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
                  "projection.bias": torch.arange(6, dtype=torch.float32), "buffer": model.buffer.clone()}
    filename = tmp_path / "model-rank-0-part-0.safetensors"
    save_file(checkpoint, filename)
    with torch.no_grad():
        weight.fill_(-1)
    loader = ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    config = SimpleNamespace(model=str(tmp_path), model_weights=None, revision=None)
    loader.load_weights(model, config)
    expected = torch.full((6, 4), -1, dtype=torch.bfloat16)
    expected[:2, :3] = checkpoint["projection.weight"]
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)
    assert (weight.data_ptr(), weight.stride()) == (pointer, stride)
    checkpoint.pop("projection.bias")
    save_file(checkpoint, filename)
    with pytest.raises(ValueError, match="Missing keys"):
        loader.load_weights(model, config)
    assert (weight.data_ptr(), weight.stride()) == (pointer, stride)


def test_glm_and_qwen_nn_parameters_share_one_loader_hook(exporter, tmp_path, monkeypatch):
    from hcu_vllm_das.distill_qwen_dense import DistillNNLinearMethod

    owner, core, original = exporter
    model = make_model(monkeypatch, False)
    model.qwen = torch.nn.Linear(4, 6, dtype=torch.bfloat16)
    DistillNNLinearMethod().process_weights_after_loading(model.qwen)
    glm4_nn.pack_linear(model.projection)
    worker = install_worker(model)
    wrapper = ShardedStateLoader.load_weights
    owner.install()
    assert ShardedStateLoader.load_weights is wrapper
    worker.save_sharded_state(str(tmp_path), max_size=48)
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    with torch.no_grad():
        model.projection.weight.zero_()
        model.qwen.weight.zero_()
    loader = ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    loader.load_weights(model, SimpleNamespace(model=str(tmp_path), model_weights=None, revision=None))
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
