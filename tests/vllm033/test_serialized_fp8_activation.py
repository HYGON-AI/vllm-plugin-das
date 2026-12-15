"""CPU admission and registry-to-loader regression for serialized projections."""

import json
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_adapter.extensions import ExtensionCommitError, ExtensionContext
from hcu_adapter.kernels import pcp_fork
from hcu_vllm_das import v41_pcp, v41_pcp_activation as activation
from hcu_vllm_das.models import v41_pcp as model
from vllm import envs, platforms
from vllm.model_executor.models import ModelRegistry


@pytest.fixture
def channel_publication(monkeypatch):
    selectors = []
    cpu_platform = platforms.current_platform

    class HcuAdmissionPlatform:
        device_name = "hcu"

        def is_rocm(self):
            return True

        def register_worker_selector(self, fn):
            selectors.append(fn)

        def __getattr__(self, name):
            return getattr(cpu_platform, name)

    monkeypatch.setattr(platforms, "current_platform", HcuAdmissionPlatform())
    for name, value in (("_state", None), ("_failure", None), ("_publishing", False)):
        monkeypatch.setattr(activation, name, value)
    monkeypatch.setattr(v41_pcp, "_bound", False)
    if hasattr(pcp_fork, "_automatic_defaults"):
        monkeypatch.setattr(pcp_fork, "_automatic_defaults", False)
    for name in ("_reference", "_engram_validator", "_forward_context_resolver",
                 "_kv_transfer_validator", "_forward_mqa_provider",
                 "_q_rope_provider", "_q_rope_binding", "_q_rope_failure"):
        monkeypatch.setattr(pcp_fork, name, None)
    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    envs.environment_variables.pop(activation._FACTOR, None)
    monkeypatch.setenv("VLLM_HCU_DSV41_PCP_ATTENTION", "0")
    monkeypatch.setenv("VLLM_HCU_DSV41_ENGRAM_HOST", "0")
    monkeypatch.setenv("HCU_VLLM_FP4_INDEXER_IMPL", "stock")
    monkeypatch.setenv("HCU_VLLM_DSV41_CHANNEL_FP8_IMPL", "native")
    monkeypatch.setenv("HCU_VLLM_PCP_IMPL", "stock")
    monkeypatch.setenv("HCU_DISABLE_OPS", "")
    assert activation._key(ModelRegistry.models[activation._ARCH]) == activation._NATIVE
    assert not torch.cuda.is_initialized()
    yield ExtensionContext("0.5.22", "0.33.0"), selectors
    assert not torch.cuda.is_initialized()


def test_channel_admission_publishes_owner_without_enabling_other_features(
        channel_publication, monkeypatch):
    context, selectors = channel_publication
    calls = []
    register = ModelRegistry.register_model

    def publish(model_arch, model_cls):
        calls.append((model_arch, model_cls))
        return register(model_arch, model_cls)

    monkeypatch.setattr(ModelRegistry, "register_model", publish)
    activation.activate_extension(context)
    activation.activate_extension(context)
    assert calls == [(activation._ARCH, ":".join(activation._PLUGIN))]
    assert activation.channel_fp8_enabled()
    assert not activation.pcp_enabled() and not activation.host_enabled()
    assert not activation.fp4_selected()
    assert not selectors
    assert "dsv41-pcp-megamoe" not in activation.extension_spec().capabilities
    assert envs.environment_variables[activation._FACTOR]() == (False, False, "channel_fp8")
    assert activation._adapter_bindings_valid()


@pytest.mark.parametrize("disabled", ["stock", "kill_switch"])
def test_disabled_channel_admission_keeps_native_owner_and_cache_identity(
        channel_publication, monkeypatch, disabled):
    context, _ = channel_publication
    if disabled == "stock":
        monkeypatch.setenv("HCU_VLLM_DSV41_CHANNEL_FP8_IMPL", "stock")
    else:
        monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_dsv41_channel_fp8")
    original = ModelRegistry.models[activation._ARCH]
    activation.activate_extension(context)
    assert ModelRegistry.models[activation._ARCH] is original
    assert not activation.channel_fp8_enabled()
    assert activation.policy_factor() == (False, False)


@pytest.mark.parametrize("initial,changed", [("native", "stock"), ("stock", "native")])
def test_channel_policy_drift_is_latched_and_requires_restart(
        channel_publication, monkeypatch, initial, changed):
    context, _ = channel_publication
    monkeypatch.setenv("HCU_VLLM_DSV41_CHANNEL_FP8_IMPL", initial)
    activation.activate_extension(context)
    factor = activation.policy_factor()
    monkeypatch.setenv("HCU_VLLM_DSV41_CHANNEL_FP8_IMPL", changed)
    assert activation.policy_factor() == factor
    with pytest.raises(ExtensionCommitError, match="restart"):
        activation.check_health()
    monkeypatch.setenv("HCU_VLLM_DSV41_CHANNEL_FP8_IMPL", initial)
    with pytest.raises(ExtensionCommitError, match="restart"):
        activation.activate_extension(context)


@pytest.mark.parametrize("changed", ["kill_switch", "binding"])
def test_channel_only_owner_health_checks_admission_and_adapter_binding(
        channel_publication, monkeypatch, changed):
    context, _ = channel_publication
    activation.activate_extension(context)
    if changed == "kill_switch":
        monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_dsv41_channel_fp8")
    else:
        monkeypatch.setattr(pcp_fork, "_reference", None)
    with pytest.raises(ExtensionCommitError, match="restart"):
        activation.check_health()


def test_channel_admission_does_not_change_non_hcu_registry(channel_publication, monkeypatch):
    context, _ = channel_publication
    monkeypatch.setattr(platforms, "current_platform", NS(
        is_rocm=lambda: False, device_name="cpu"))
    original = ModelRegistry.models[activation._ARCH]
    activation.activate_extension(context)
    assert activation._state is None
    assert ModelRegistry.models[activation._ARCH] is original
    assert activation._FACTOR not in envs.environment_variables


def test_channel_admission_refuses_foreign_model_owner(channel_publication, monkeypatch):
    context, _ = channel_publication
    foreign = NS(module_name="foreign.model", class_name="OtherV41")
    monkeypatch.setitem(ModelRegistry.models, activation._ARCH, foreign)
    with pytest.raises(ExtensionCommitError, match="publication failed"):
        activation.activate_extension(context)
    assert ModelRegistry.models[activation._ARCH] is foreign


@pytest.mark.parametrize("serialized,channel_config", [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize("auto_fallback", [False, True])
def test_public_registry_constructor_binds_and_loads_only_channel_checkpoint_projections(
        channel_publication, tmp_path, monkeypatch, serialized, channel_config, auto_fallback):
    from hcu_vllm_das.quantization import v41_fp8_projections as projections
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    import vllm.model_executor.parameter as parameters

    monkeypatch.setattr(parameters, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameters, "get_tensor_model_parallel_world_size", lambda: 1)
    head = ParallelLMHead(8, 4, params_dtype=torch.bfloat16, padding_size=1, disable_tp=True)
    wo_a = torch.nn.Module()
    wo_a.weight = torch.nn.Parameter(torch.empty(4, 4, dtype=torch.bfloat16))
    wo_a.weight.weight_loader = default_weight_loader
    wo_a.input_size_per_partition = wo_a.input_size = 4
    wo_a.output_partition_sizes, wo_a.output_size = [4], 4
    wo_a.params_dtype, wo_a.weight_loader = torch.bfloat16, default_weight_loader
    wo_a.quant_method = original_wo_a_method = object()
    original_head_method = head.quant_method
    original_o_proj = lambda *args: None

    def construct_native_tree(instance, **kwargs):
        # Allocation boundary only: keep the real registered plugin constructor,
        # projection detection/binding, Core mapper and AutoWeightsLoader.
        torch.nn.Module.__init__(instance)
        instance.language_model = torch.nn.Module()
        instance.language_model.model = torch.nn.Module()
        layer = torch.nn.Module()
        layer.attn = torch.nn.Module()
        layer.attn.wo_a = wo_a
        layer.attn._o_proj = original_o_proj
        instance.language_model.model.layers = torch.nn.ModuleList([layer])
        instance.language_model.lm_head = head
        instance.hf_to_vllm_mapper = model.native_vl._make_deepseek_v4_vl_weights_mapper(
            "fp8", "weight_scale_inv")

    monkeypatch.setattr(model.native_vl.DeepseekV41ForCausalLM, "__init__", construct_native_tree)
    # The allocation double changes the source identity checked by this guard.
    monkeypatch.setattr(model, "check_native_contract", lambda: None)
    monkeypatch.setattr("hcu_vllm_das.dspark_ll.install_model_entry_reset", lambda *args: None)
    keys = {"layers.0.attn.wo_a.weight": "weights.safetensors", "head.weight": "weights.safetensors"}
    if serialized:
        keys.update({"layers.0.attn.wo_a.weight_scale_inv": "weights.safetensors",
                     "head.weight_scale_inv": "weights.safetensors"})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": keys}))
    quant = (projections.HcuDSV41ChannelFP8Config.__new__(projections.HcuDSV41ChannelFP8Config)
             if channel_config else object())
    cfg = NS(parallel_config=NS(prefill_context_parallel_size=1), additional_config={},
             model_config=NS(model=str(tmp_path), model_impl="vllm"), quant_config=quant)
    context, _ = channel_publication
    if auto_fallback:
        if not callable(getattr(pcp_fork, "enable_automatic_pcp", None)):
            pytest.skip("Automatic PCP fallback requires the companion Adapter")
        monkeypatch.delenv("VLLM_HCU_DSV41_PCP_ATTENTION")
        cfg.parallel_config.prefill_context_parallel_size = 2
        # This is outside the automatic PCP4/8 serving profile. The native
        # allocation boundary is doubled above; projection binding and loading
        # must still run without enabling an unrelated PCP optimization.
    activation.activate_extension(context)
    if auto_fallback:
        assert activation.registration_is_auto_only()
        assert not activation.pcp_enabled_for(cfg)
    cls, arch = ModelRegistry.resolve_model_cls(activation._ARCH, cfg.model_config)
    assert arch == activation._ARCH and cls is model.HcuV41PcpForCausalLM
    outer = cls(vllm_config=cfg)
    bound = serialized and channel_config
    assert outer._hcu_fp8_lm_head is bound
    assert isinstance(head.quant_method, projections.ChannelFP8ProjectionMethod) is bound
    assert isinstance(wo_a.quant_method, projections.ChannelFP8ProjectionMethod) is bound
    if not bound:
        assert head.quant_method is original_head_method
        assert wo_a.quant_method is original_wo_a_method
        assert outer.language_model.model.layers[0].attn._o_proj is original_o_proj
    dtype = torch.float8_e4m3fn if bound else torch.bfloat16
    head_weight = torch.arange(32, dtype=torch.float32).view(8, 4).to(dtype)
    wo_a_weight = torch.arange(16, dtype=torch.float32).view(4, 4).to(dtype)
    checkpoint = [("head.weight", head_weight), ("layers.0.attn.wo_a.weight", wo_a_weight)]
    expected = {"language_model.lm_head.weight", "language_model.model.layers.0.attn.wo_a.weight"}
    if bound:
        head_scale = torch.arange(1, 9, dtype=torch.float32).view(8, 1)
        wo_a_scale = torch.arange(1, 5, dtype=torch.float32).view(4, 1)
        checkpoint += [("head.weight_scale_inv", head_scale),
                       ("layers.0.attn.wo_a.weight_scale_inv", wo_a_scale)]
        expected |= {"language_model.lm_head.weight_scale_inv",
                     "language_model.model.layers.0.attn.wo_a.weight_scale_inv"}
    assert outer.load_weights(iter(checkpoint)) == expected
    assert torch.equal(head.weight.view(torch.uint8), head_weight.view(torch.uint8))
    assert torch.equal(wo_a.weight.view(torch.uint8), wo_a_weight.view(torch.uint8))
    if bound:
        assert torch.equal(head.weight_scale_inv, head_scale)
        assert torch.equal(wo_a.weight_scale_inv, wo_a_scale)
    else:
        assert not hasattr(head, "weight_scale_inv")
        assert not hasattr(wo_a, "weight_scale_inv")
