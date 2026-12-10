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
    monkeypatch.setenv("HCU_DISABLE_OPS", "")
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3_moe"),
            quantization=None, dtype=object(), enable_sleep_mode=False,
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
    glm4_nn.activate(ExtensionContext("0.0.1", "0.33.0"))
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
    glm4_nn.activate(ExtensionContext("0.0.1", "0.33.0"))
    with pytest.raises(model_load.PostModelLoadError, match=error):
        vllm_model_load.dispatch_post_model_load(worker, load_dummy_weights=False)


def test_sleep_mode_skips_the_callback_before_host_or_model_access(worker, monkeypatch):
    worker.vllm_config.model_config.hf_config.model_type = "glm4"
    worker.vllm_config.model_config.enable_sleep_mode = True
    glm4_nn.activate(ExtensionContext("0.0.1", "0.33.0"))
    monkeypatch.setattr(vllm_model_load, "require_post_model_load",
                        lambda config: pytest.fail("sleep mode reached NN admission"))
    vllm_model_load.dispatch_post_model_load(worker, load_dummy_weights=False)
