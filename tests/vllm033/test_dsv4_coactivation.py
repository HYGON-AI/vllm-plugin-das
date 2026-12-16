"""Real Adapter extension/runner registries with CPU-only Core configuration.

Set HCU_DSV4_PEER_SOURCE to the peer PR's adapter_extension/src for a two-PR
integration run. A merged package needs no peer path. Native execution is not
claimed by these publication and dispatch checks.
"""
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace as S

import pytest


_FP8 = pytest.mark.dsv4_fp8
_ORDERS = [
    ("mixed",),
    pytest.param(("fp8",), marks=_FP8),
    pytest.param(("mixed", "fp8"), marks=_FP8),
    pytest.param(("fp8", "mixed"), marks=_FP8),
]


def optional_peer(monkeypatch):
    peer = os.environ.get("HCU_DSV4_PEER_SOURCE")
    if peer:
        for suffix in ("", ".quantization", ".models", ".moe"):
            module = importlib.import_module("hcu_vllm_das" + suffix)
            directory = Path(peer) / "hcu_vllm_das" / suffix.lstrip(".").replace(".", "/")
            monkeypatch.setattr(module, "__path__", [*module.__path__, str(directory)])


@pytest.fixture
def publication(monkeypatch):
    optional_peer(monkeypatch)
    from hcu_adapter.extensions import ExtensionContext, activate_extensions
    from hcu_adapter.bridges import vllm_model_runner as runners, vllm_all2all
    from hcu_vllm_das import dsv4_registration as shared, dsv4_graph as graph
    from hcu_vllm_das.adapter_api import adapter_module
    from vllm import envs
    from vllm.model_executor.models.registry import ModelRegistry

    monkeypatch.setattr(shared, "_publication", None)
    monkeypatch.setattr(shared, "_failed", False)
    monkeypatch.setattr(runners, "_factories", {})
    monkeypatch.setattr(runners, "_frozen", False)
    monkeypatch.setattr(vllm_all2all, "_providers", {})
    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    for name, class_name in shared._MODELS.items():
        ModelRegistry.register_model(name, "vllm.models.deepseek_v4:" + class_name)
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    monkeypatch.setattr(graph, "create_runner", lambda config, device: ("owned", config.quant_config))
    modules = {}
    for short, module_name in (("mixed", "dsv4_slimquant_activation"), ("fp8", "dsv4_activation")):
        try:
            module = importlib.import_module("hcu_vllm_das." + module_name)
        except ModuleNotFoundError as error:
            if error.name != "hcu_vllm_das." + module_name:
                raise
            continue
        modules[short] = module
        monkeypatch.setattr(module, "_publication", None)
        monkeypatch.setattr(module, "_runner_registration", None)
        monkeypatch.setattr(module, "_lifecycle", adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
            runtime_action="dsv4-slimquant" if short == "mixed" else "dsv4-channel-fp8",
            error_type=RuntimeError,
        ))
        envs.environment_variables.pop(module._FACTOR, None)
    return S(modules=modules, shared=shared, graph=graph, runners=runners,
             registry=ModelRegistry, activate=activate_extensions,
             context=ExtensionContext(adapter_version="0.5.22", vllm_version="0.33.0"))


def activate_order(state, order):
    if any(name not in state.modules for name in order):
        pytest.skip("peer source not installed; set HCU_DSV4_PEER_SOURCE for integration")
    points = [S(name=f"test-{i}", load=lambda m=state.modules[name]: m.extension_spec)
              for i, name in enumerate(order)]
    reports = state.activate(state.context, points)
    assert len(reports) == len(order)
    assert all(report.status.value == "active" for report in reports)
    for name in order:
        state.modules[name].check_health()
    # The second health/activation pass must retain the exact publication.
    entries, token = state.shared.require_publication()
    assert state.activate(state.context, points) == reports
    assert all(state.registry.models[name] is entry for name, entry in entries.items())
    assert state.shared.require_publication()[1] is token


def fork_probe(callback):
    import signal

    reader, writer = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(reader)
        signal.alarm(30)
        try:
            result = {'ok': callback()}
        except BaseException as error:
            result = {'error': f'{type(error).__name__}: {error}'}
        os.write(writer, json.dumps(result).encode())
        os.close(writer)
        os._exit(0)
    os.close(writer)
    data = bytearray()
    while chunk := os.read(reader, 65536):
        data.extend(chunk)
    os.close(reader)
    _, status = os.waitpid(child, 0)
    assert status == 0
    result = json.loads(data)
    assert 'error' not in result, result
    return result['ok']


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='requires fork')
@pytest.mark.parametrize("order", _ORDERS)
def test_inherited_active_runner_fails_closed_and_latches_in_child(publication, order):
    activate_order(publication, order)
    entries, token = publication.shared.require_publication()

    def child_activation():
        failures = []
        for name in order:
            module = publication.modules[name]
            with pytest.raises(RuntimeError, match='inherited across fork; use spawn') as error:
                module.activate(publication.context)
            failures.append(str(error.value))
            with pytest.raises(RuntimeError, match='inherited across fork; use spawn'):
                module._lifecycle.require_runtime_healthy()
            with pytest.raises(RuntimeError, match='inherited across fork; use spawn'):
                module.activate(publication.context)
        return failures

    assert len(fork_probe(child_activation)) == len(order)
    for name in order:
        publication.modules[name].check_health()
    assert publication.shared.require_publication()[1] is token
    assert all(publication.registry.models[name] is entry for name, entry in entries.items())


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='requires fork')
@pytest.mark.parametrize("order", _ORDERS)
def test_child_can_activate_before_parent_publishes_any_runner(publication, order):
    if any(name not in publication.modules for name in order):
        pytest.skip('peer source not installed')

    def child_activation():
        activate_order(publication, order)
        return len(publication.runners._factories)

    assert fork_probe(child_activation) == 1
    assert not publication.runners._factories
    assert publication.shared._publication is None


def quant_config(name):
    from hcu_vllm_das.dsv4_registration import _QUANT_CONFIGS
    module, cls = _QUANT_CONFIGS[name]
    return getattr(importlib.import_module("hcu_vllm_das.quantization." + module), cls).__new__(
        getattr(importlib.import_module("hcu_vllm_das.quantization." + module), cls))


@pytest.mark.parametrize("order", _ORDERS)
def test_extension_activation_and_single_runner(publication, order):
    activate_order(publication, order)
    assert len(publication.runners._factories) == 1
    quant_names = dict(mixed="hcu_dsv4_slimquant_w4a8", fp8="hcu_dsv4_channel_fp8")
    for owner in order:
        quant = quant_config(quant_names[owner])
        config = S(model_config=S(hf_config=S(model_type="deepseek_v4")),
                   parallel_config=S(all2all_backend="deepep_auto"), quant_config=quant)
        assert publication.runners.create_model_runner(config, "cpu", default=lambda: "core") == ("owned", quant)
        config.model_config.hf_config.model_type = "qwen2"
        assert publication.runners.create_model_runner(config, "cpu", default=lambda: "core") == "core"
        config.model_config.hf_config.model_type = "deepseek_v4"
        config.quant_config = None
        assert publication.runners.create_model_runner(config, "cpu", default=lambda: "core") == "core"


@pytest.mark.parametrize("order", [("mixed", "fp8"), ("fp8", "mixed")])
@pytest.mark.dsv4_fp8
def test_coactivation_health_rejects_foreign_replacement(publication, order):
    activate_order(publication, order)
    publication.registry.models["DeepseekV4ForCausalLM"] = object()
    for name in order:
        with pytest.raises(Exception, match="publication changed"):
            publication.modules[name].check_health()


def test_shared_registration_refuses_unknown_owner(publication):
    publication.registry.models["DSparkDraftModel"] = object()
    with pytest.raises(RuntimeError, match="unknown existing owner"):
        publication.shared.publish()
    assert not publication.runners._factories


def test_config_name_alone_cannot_enable_channel_aliases(publication):
    assert not publication.shared.is_channel_quantization(None)
    assert not publication.shared.is_channel_quantization(S(get_name=lambda: "compressed-tensors"))
    available = next(iter(publication.modules))
    name = "hcu_dsv4_slimquant_w4a8" if available == "mixed" else "hcu_dsv4_channel_fp8"
    assert not publication.shared.is_channel_quantization(S(get_name=lambda: name))


@pytest.mark.parametrize("role", ["main", "draft"])
@pytest.mark.parametrize("owner", ["mixed", pytest.param("fp8", marks=_FP8), "core"])
def test_model_alias_scope_uses_actual_quant_config(publication, monkeypatch, role, owner):
    if owner != "core" and owner not in publication.modules:
        pytest.skip("peer source not installed")
    from hcu_vllm_das.models import dsv4_dispatch as models
    from vllm.models.deepseek_v4.amd import model as core, dspark
    quant = None if owner == "core" else quant_config(
        "hcu_dsv4_slimquant_w4a8" if owner == "mixed" else "hcu_dsv4_channel_fp8")
    core_cls = core.DeepseekV4Model if role == "main" else dspark.DSparkDeepseekV4ForCausalLM
    cls = models.ChannelDeepseekV4Model if role == "main" else models.DSparkDeepseekV4ForCausalLM
    monkeypatch.setattr(core_cls, "__init__", lambda self, **kwargs: None)
    model = cls(vllm_config=S(quant_config=quant))
    assert model._hcu_channel_scales is (owner != "core")
    monkeypatch.setattr(core_cls, "load_weights", lambda self, weights: ("core", tuple(weights)))
    monkeypatch.setattr(models, "load_channel_scales", lambda self, loader, weights: ("channel", tuple(weights)))
    weights = [("sentinel", object())]
    assert model.load_weights(iter(weights)) == ("core" if owner == "core" else "channel", tuple(weights))


@pytest.mark.parametrize("owner,kind", [("mixed", "dsv4_slimquant"), pytest.param("fp8", "dsv4_channel_fp8", marks=_FP8)])
def test_both_quantizations_retain_owned_dspark_scope(publication, owner, kind):
    if owner not in publication.modules:
        pytest.skip("peer source not installed")
    from hcu_vllm_das import dspark_agrs, dspark_graph
    quant = quant_config("hcu_dsv4_slimquant_w4a8" if owner == "mixed" else "hcu_dsv4_channel_fp8")
    config = S(quant_config=quant, model_config=S(hf_config=S(model_type="deepseek_v4")),
               parallel_config=S(all2all_backend="deepep_auto", tensor_parallel_size=1,
                   prefill_context_parallel_size=1, pipeline_parallel_size=1,
                   decode_context_parallel_size=1, data_parallel_size=8, enable_expert_parallel=True),
               speculative_config=S(method="dspark"))
    assert dspark_agrs._owned_quant_kind(config) == kind
    assert dspark_graph.native_decode_dspark(config)
    config.quant_config = None
    assert dspark_agrs._owned_quant_kind(config) is None
    assert not dspark_graph.native_decode_dspark(config)
