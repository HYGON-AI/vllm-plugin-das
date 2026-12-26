"""Run GLM4 selection through the real Adapter registration/dispatch seam."""
from types import SimpleNamespace

import pytest

from hcu_adapter import model_load
from hcu_adapter.bridges import vllm_model_load
from hcu_adapter.extensions import ExtensionContext
from hcu_vllm_das import glm4_nn


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(model_load, "_callbacks", model_load._Callbacks())
    monkeypatch.setattr(glm4_nn, "_active", False)
    monkeypatch.setattr(glm4_nn, "_compile_publication", None)
    from vllm import envs
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    envs.environment_variables.pop(glm4_nn.FACTOR, None)
    monkeypatch.setenv("HCU_DISABLE_OPS", "")
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3_moe"),
            quantization=None, dtype=object(), enable_sleep_mode=False,
            runner_type="generate",
        ),
        parallel_config=SimpleNamespace(
            worker_cls=vllm_model_load.POST_MODEL_LOAD_WORKER,
            distributed_executor_backend="mp", enable_elastic_ep=True,
            pipeline_parallel_size=1,
        ),
    )
    return SimpleNamespace(vllm_config=config)


@pytest.mark.parametrize("backend,elastic", [("ray", False), ("mp", True)])
@pytest.mark.parametrize("model_type", ["llama", "qwen3_moe"])
def test_unrelated_models_keep_the_same_dispatch_before_and_after_activation(
    worker, monkeypatch, backend, elastic, model_type,
):
    config = worker.vllm_config
    config.model_config.hf_config.model_type = model_type
    config.parallel_config.distributed_executor_backend = backend
    config.parallel_config.enable_elastic_ep = elastic
    vllm_model_load.dispatch_post_model_load(worker, load_dummy_weights=False)
    glm4_nn.activate(ExtensionContext("0.0.1", "0.36.0"))
    monkeypatch.setattr(vllm_model_load, "require_post_model_load",
                        lambda config: pytest.fail("unrelated model reached host admission"))
    vllm_model_load.dispatch_post_model_load(worker, load_dummy_weights=False)
    glm4_nn.check_health()


@pytest.mark.parametrize("backend,elastic,error", [
    ("ray", False, "uni or mp"), ("mp", True, "elastic model loading"),
])
def test_selected_owner_still_requires_supported_host_loading(
    worker, monkeypatch, backend, elastic, error,
):
    worker.vllm_config.parallel_config.distributed_executor_backend = backend
    worker.vllm_config.parallel_config.enable_elastic_ep = elastic
    monkeypatch.setattr(glm4_nn, "applies_to", lambda context: True)
    glm4_nn.activate(ExtensionContext("0.0.1", "0.36.0"))
    with pytest.raises(model_load.PostModelLoadError, match=error):
        vllm_model_load.dispatch_post_model_load(worker, load_dummy_weights=False)


@pytest.mark.parametrize("pp,batch_invariant", [(2, False), (1, True), (2, True)])
def test_gfx936_unsupported_modes_skip_adapter_admission(worker, monkeypatch, pp, batch_invariant):
    import torch
    from vllm import envs

    config = worker.vllm_config
    config.model_config.hf_config.model_type = "glm4"
    config.model_config.dtype = torch.bfloat16
    config.parallel_config.enable_elastic_ep = False
    config.parallel_config.pipeline_parallel_size = pp
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    monkeypatch.setattr("hcu_adapter.bridges.vllm.detect_hcu",
                        lambda: SimpleNamespace(detected=True, architecture="gfx936"))
    glm4_nn.activate(ExtensionContext("0.0.1", "0.36.0"))
    monkeypatch.setattr(vllm_model_load, "require_post_model_load",
                        lambda config: pytest.fail("Core execution reached NN admission"))
    vllm_model_load.dispatch_post_model_load(worker, load_dummy_weights=False)
    assert not hasattr(config, "additional_config")
    glm4_nn.check_health()


def test_sleep_mode_skips_the_callback_before_host_or_model_access(worker, monkeypatch):
    worker.vllm_config.model_config.hf_config.model_type = "glm4"
    worker.vllm_config.model_config.enable_sleep_mode = True
    glm4_nn.activate(ExtensionContext("0.0.1", "0.36.0"))
    monkeypatch.setattr(vllm_model_load, "require_post_model_load",
                        lambda config: pytest.fail("sleep mode reached NN admission"))
    vllm_model_load.dispatch_post_model_load(worker, load_dummy_weights=False)


@pytest.mark.parametrize("cpu_offload_gb,offload_group_size", [(1, 0), (0, 1)])
def test_offload_skips_the_callback_before_host_or_model_access(
    worker, monkeypatch, cpu_offload_gb, offload_group_size,
):
    import torch

    worker.vllm_config.model_config.hf_config.model_type = "glm4"
    worker.vllm_config.model_config.dtype = torch.bfloat16
    worker.vllm_config.offload_config = SimpleNamespace(
        uva=SimpleNamespace(cpu_offload_gb=cpu_offload_gb),
        prefetch=SimpleNamespace(offload_group_size=offload_group_size),
    )
    monkeypatch.setattr("hcu_adapter.bridges.vllm.detect_hcu",
                        lambda: pytest.fail("offload reached hardware detection"))
    glm4_nn.activate(ExtensionContext("0.0.1", "0.36.0"))
    monkeypatch.setattr(vllm_model_load, "require_post_model_load",
                        lambda config: pytest.fail("offload reached NN admission"))
    vllm_model_load.dispatch_post_model_load(worker, load_dummy_weights=False)


@pytest.mark.parametrize("head_dtype", [None, "model"])
def test_pooling_with_core_score_head_skips_nn_before_host_admission(
    worker, monkeypatch, head_dtype,
):
    import torch
    from vllm.config.model import _get_head_dtype
    from vllm.model_executor import parameter as parameter_module
    from vllm.model_executor.layers.linear import ReplicatedLinear

    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_world_size", lambda: 1)
    config = worker.vllm_config.model_config
    config.hf_config.model_type = "glm4"
    config.hf_config.head_dtype = head_dtype
    config.dtype = torch.bfloat16
    config.runner_type = "pooling"
    config.head_dtype = _get_head_dtype(config.hf_config, config.dtype, config.runner_type)
    assert config.head_dtype == (torch.float32 if head_dtype is None else torch.bfloat16)
    score = ReplicatedLinear(4, 1, bias=False, params_dtype=config.head_dtype,
                             prefix="score", disable_tp=True)
    score._cpu_skip_gemm_dispatch = True
    score.quant_method.process_weights_after_loading(score)
    model = torch.nn.Module()
    model.score = score
    worker.model_runner = SimpleNamespace(model=model)
    score.weight.data.fill_(1)
    inputs = torch.ones(1, 4, dtype=config.head_dtype)
    expected = torch.nn.functional.linear(inputs, score.weight)
    weight = score.weight
    strides = weight.stride()
    method = score.quant_method
    glm4_nn.activate(ExtensionContext("0.0.1", "0.36.0"))
    monkeypatch.setattr("hcu_adapter.bridges.vllm.detect_hcu",
                        lambda: pytest.fail("pooling reached hardware detection"))
    monkeypatch.setattr(vllm_model_load, "require_post_model_load",
                        lambda config: pytest.fail("pooling reached NN host admission"))

    vllm_model_load.dispatch_post_model_load(worker, load_dummy_weights=False)

    assert score.weight is weight
    assert score.weight.stride() == strides
    assert score.quant_method is method
    torch.testing.assert_close(score(inputs)[0], expected, rtol=0, atol=0)
