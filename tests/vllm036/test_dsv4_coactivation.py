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
    from vllm.config import VllmConfig
    from vllm.model_executor.models.registry import ModelRegistry

    # Activation registers a graph policy on the shared Core config class.
    policy = "_uses_breakable_cudagraph_by_default"
    monkeypatch.setattr(VllmConfig, policy, getattr(VllmConfig, policy))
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
             context=ExtensionContext(adapter_version="0.5.22", vllm_version="0.36.0"))


@pytest.mark.parametrize('role_name,by_capability', [
    ('prefill', False), ('prefill', True), ('decode', False), ('decode', True), (None, False),
])
@pytest.mark.parametrize('requested', [None, 'compressed-tensors'])
def test_ct_quantization_follows_published_role(publication, monkeypatch, role_name,
                                               by_capability, requested):
    from hcu_adapter.extensions import ExtensionContext
    from hcu_vllm_das import _seams, ct_w4a8_activation as ct, dsv4_decode, dsv4_prefill
    from hcu_vllm_das.quantization import dsv4_channel_fp8 as fp8
    from test_dsv4_channel_fp8 import schema
    from test_dsv4_decode import decode_config
    from test_dsv4_prefill import config
    from vllm.config import model as core
    from vllm.model_executor.layers import quantization

    monkeypatch.setattr(dsv4_prefill, '_entry', None)
    monkeypatch.setattr(dsv4_decode, '_entries', {})
    monkeypatch.setattr(dsv4_prefill.profile_worker, 'install', lambda platform: True)
    monkeypatch.setattr(fp8, '_is_hcu', lambda: True)
    monkeypatch.setattr(_seams, '_bound', set())
    for name in ('_publication', '_failure', '_config_provider'):
        monkeypatch.setattr(ct, name, None)
    for name in ('_additional_config_providers', '_additional_publications'):
        monkeypatch.setattr(ct, name, {})
    monkeypatch.setattr(ct.registry, '_RECORDS', {})
    monkeypatch.setattr(ct.registry, '_BOUND', {})
    monkeypatch.setattr(quantization, 'QUANTIZATION_METHODS', list(quantization.QUANTIZATION_METHODS))
    monkeypatch.setattr(quantization, '_CUSTOMIZED_METHOD_TO_QUANT_CONFIG',
                        dict(quantization._CUSTOMIZED_METHOD_TO_QUANT_CONFIG))
    monkeypatch.setattr(core, 'current_platform', S(verify_quantization=lambda name: None))
    points = [S(name='das_hcu_ct_w4a8', load=lambda: ct.extension_spec),
              S(name='das_hcu_dsv4_channel_fp8', load=lambda: publication.modules['fp8'].extension_spec)]
    role = {'prefill': dsv4_prefill, 'decode': dsv4_decode}.get(role_name)
    if role:
        points.append(S(name=role.ENTRY, load=lambda: role.extension_spec))
    context = ExtensionContext('test', '0.36.0',
        requested_extensions={role.ENTRY} if role and not by_capability else (),
        requested_capabilities={role.CAPABILITY} if by_capability else ())
    reports = publication.activate(context, points)
    statuses = {report.entry_point_name: report.status.value for report in reports}
    assert statuses['das_hcu_ct_w4a8'] == 'active'
    assert statuses['das_hcu_dsv4_channel_fp8'] == ('skipped' if role else 'active')
    assert quantization.get_quantization_config(fp8.NAME) is fp8.HcuDSV4ChannelFP8Config
    cfg = config('deep_gemm') if role is dsv4_prefill else decode_config()
    if not role:
        cfg.parallel_config.all2all_backend = 'deepep_auto'
        cfg.speculative_config.num_speculative_tokens = 7
        cfg.model_config.hf_config.dspark_block_size = 7
    model = cfg.model_config
    model.quantization = requested
    model.model_arch_config = S(quantization_config=schema())
    model.quantization_config = None
    core.ModelConfig._verify_quantization(model)
    assert model.quantization == ('compressed-tensors' if role else fp8.NAME)
    if role:
        assert statuses[role.ENTRY] == 'active'
        role.validate(cfg)
    if role is not dsv4_prefill:
        model.hf_config = S(model_type='deepseek_v4_dspark')
        core.ModelConfig._verify_quantization(model)
        assert model.quantization == ('compressed-tensors' if role else fp8.NAME)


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
@pytest.mark.parametrize('order', [('mixed',), ('fp8',), ('mixed', 'fp8'), ('fp8', 'mixed')])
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
@pytest.mark.parametrize('order', [('mixed',), ('fp8',), ('mixed', 'fp8'), ('fp8', 'mixed')])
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


@pytest.mark.parametrize("reverse", [False, True])
def test_pro_tp16_breakable_default(monkeypatch, reverse):
    from inspect import unwrap
    import torch
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
    from vllm.config import vllm as core
    from hcu_adapter.bridges import vllm as bridge
    from hcu_vllm_das import dsv4_slimquant_activation as mixed
    from hcu_vllm_das.graph_defaults import register_breakable_architectures

    class Config(S):
        _uses_breakable_cudagraph_by_default = unwrap(
            core.VllmConfig._uses_breakable_cudagraph_by_default)

    hcu = type("HCU", (), {"__module__": "hcu_adapter.bridges.vllm"})
    module = S(VllmConfig=Config, current_platform=hcu(),
               default_breakable_cudagraph_architectures=lambda: frozenset({"native"}))
    monkeypatch.setattr(core, "default_breakable_cudagraph_architectures",
                        module.default_breakable_cudagraph_architectures)
    monkeypatch.setattr(bridge, "detect_hcu", lambda: S(detected=True, architecture="gfx936"))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    hf = S(model_type="deepseek_v4", hidden_size=7168, index_topk=1024,
           index_n_heads=64, index_head_dim=128, n_routed_experts=384,
           moe_intermediate_size=3072, swiglu_limit=10)
    model = S(architectures=["DeepseekV4ForCausalLM"], hf_config=hf,
              dtype=torch.bfloat16, enforce_eager=False)
    parallel = S(tensor_parallel_size=16, pipeline_parallel_size=1, data_parallel_size=1,
                 enable_expert_parallel=False, prefill_context_parallel_size=1,
                 decode_context_parallel_size=1, enable_dbo=False, enable_eplb=False,
                 enable_elastic_ep=False)
    quant = quant_config("hcu_dsv4_slimquant_w4a8")
    cfg = Config(model_config=model, parallel_config=parallel, quant_config=quant,
                 compilation_config=CompilationConfig(), cache_config=S(cache_dtype="fp8_ds_mla"))
    assert not cfg._uses_breakable_cudagraph_by_default()
    if reverse:
        register_breakable_architectures(module, {"other"})
    mixed.register_graph_defaults(module)
    if not reverse:
        register_breakable_architectures(module, {"other"})
    policy = Config._uses_breakable_cudagraph_by_default
    mixed.register_graph_defaults(module)
    assert Config._uses_breakable_cudagraph_by_default is policy
    assert policy(cfg)
    for obj, key, value in (
        (cfg, "quant_config", S(get_name=quant.get_name)),
        (cfg, "quant_config", None),
        (model, "architectures", ["DSparkDraftModel"]),
        (model, "architectures", ["DeepseekV41ForCausalLM"]),
        (model, "enforce_eager", True),
        (hf, "hidden_size", 4096),
        (hf, "n_routed_experts", 256),
        (hf, "moe_intermediate_size", 2048),
        (parallel, "tensor_parallel_size", 8),
        (parallel, "pipeline_parallel_size", 2),
        (parallel, "enable_expert_parallel", True),
        (cfg.cache_config, "cache_dtype", "auto"),
        (cfg.compilation_config, "mode", CompilationMode.VLLM_COMPILE),
        (cfg.compilation_config, "cudagraph_mode", CUDAGraphMode.FULL_DECODE_ONLY),
        (module, "current_platform", object()),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            assert not policy(cfg), key
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    assert not core.VllmConfig._maybe_enable_breakable_cudagraph(cfg)
    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH")
    assert core.VllmConfig._maybe_enable_breakable_cudagraph(cfg)
    assert cfg.compilation_config.mode == CompilationMode.NONE
    # DSpark reconstructs VllmConfig using the target's resolved config.
    cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    draft = Config(**vars(cfg))
    assert core.VllmConfig._maybe_enable_breakable_cudagraph(draft)
    assert cfg.compilation_config.use_breakable_cudagraph is True
    with monkeypatch.context() as patch:
        patch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
        assert not core.VllmConfig._maybe_enable_breakable_cudagraph(draft)
    assert not policy(cfg)
    cfg.compilation_config = CompilationConfig()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not policy(cfg)
    model.architectures = ["native"]
    assert policy(cfg)
    model.architectures = ["other"]
    assert not policy(cfg)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert policy(cfg)


@pytest.mark.parametrize("order", [("mixed",), ("fp8",), ("mixed", "fp8"), ("fp8", "mixed")])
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
@pytest.mark.parametrize("owner", ["mixed", "fp8", "core"])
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


@pytest.mark.parametrize("owner,kind", [("mixed", "dsv4_slimquant"), ("fp8", "dsv4_channel_fp8")])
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
