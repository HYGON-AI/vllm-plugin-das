"""Single-device NN reload/Graph contract, not GLM4 hardware admission."""

from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das import glm4_nn
from tests.vllm033.test_nn_sharded_export import exporter

pytestmark = pytest.mark.hcu


@torch.inference_mode()
def test_live_glm_nn_reload_preserves_changed_input_graph(exporter, tmp_path):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires an allocated HCU device")
    from safetensors.torch import save_file
    from vllm.config import LoadConfig
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.model_loader import ShardedStateLoader
    from vllm.v1.worker.gpu_worker import Worker

    torch.cuda.set_device(0)
    model = torch.nn.Module()
    model.projection = torch.nn.Linear(16, 24, bias=True, device="cuda", dtype=torch.bfloat16)
    model.projection.quant_method = UnquantizedLinearMethod()
    glm4_nn.pack_linear(model.projection)
    worker = object.__new__(Worker)
    worker.model_runner = SimpleNamespace(model=model)
    glm4_nn._install_sharded_state_export(worker)
    worker.save_sharded_state(str(tmp_path))
    weight, bias = model.projection.weight, model.projection.bias
    storage, pointer, stride = weight.untyped_storage(), weight.data_ptr(), weight.stride()
    inputs = torch.randn(8, 16, device="cuda", dtype=torch.bfloat16)
    method = model.projection.quant_method
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for warmup in range(3):
            method.apply(model.projection, inputs, bias)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = method.apply(model.projection, inputs, bias)
    loader = ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    filename = next(tmp_path.glob("*.safetensors"))
    for wave in range(2):
        checkpoint = {
            "projection.weight": torch.randn(24, 16, dtype=torch.bfloat16) / 8,
            "projection.bias": torch.randn(24, dtype=torch.bfloat16) / 8,
        }
        save_file(checkpoint, filename)
        loader.load_weights(model, SimpleNamespace(model=str(tmp_path), model_weights=None, revision=None))
        assert model.projection.weight is weight
        assert weight.untyped_storage() is storage
        assert (weight.data_ptr(), weight.stride()) == (pointer, stride)
        assert weight._hcu_glm4_nn_layout
        for replay in range(3):
            inputs.normal_()
            graph.replay()
            torch.cuda.synchronize()
            expected = torch.nn.functional.linear(
                inputs.float(), checkpoint["projection.weight"].cuda().float(),
                checkpoint["projection.bias"].cuda().float(),
            )
            torch.testing.assert_close(output.float(), expected, rtol=0.02, atol=0.03125)
