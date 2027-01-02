from __future__ import annotations

import inspect
import math
import os
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

PLUGIN_SOURCE_ROOT = (
    Path(__file__).resolve().parents[2] / "adapter_extension" / "src"
)
if os.environ.get("HCU_V036_VERIFY_INSTALLED") == "0" and os.environ.get("HCU_ADAPTER_SOURCE_ROOT"):
    adapter_root = Path(os.environ["HCU_ADAPTER_SOURCE_ROOT"]).resolve()
    assert (adapter_root / "hcu_adapter/extensions.py").is_file()
    sys.path[:0] = [os.fspath(PLUGIN_SOURCE_ROOT), os.fspath(adapter_root)]

from hcu_adapter.extensions import ExtensionCommitError, ExtensionContext, ExtensionSpec
from hcu_vllm_das import extension
from hcu_vllm_das.adapter_api import adapter_module as _adapter_module


def context(version: str | None = "0.36.0") -> ExtensionContext:
    return ExtensionContext(adapter_version="0.1.0.dev0", vllm_version=version)


@pytest.fixture(autouse=True)
def reset_activation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(extension, "_activated", False)
    monkeypatch.setattr(extension, "_provider_health", None)
    monkeypatch.setattr(extension, "_gdn_conv1d_module", None)
    monkeypatch.setattr(extension, "_gdn_prefill_module", None)
    monkeypatch.setattr(extension, "_gdn_decode_module", None)
    # Existing ABI tests exercise explicit opt-in; OFF is covered separately.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "0")
    monkeypatch.setenv("VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED", "0")
    from hcu_vllm_das import rms_provider
    ProcessLocalLifecycle = _adapter_module('runtime_lifecycle').ProcessLocalLifecycle
    monkeypatch.setattr(rms_provider, "_lifecycle", ProcessLocalLifecycle(
        runtime_action=rms_provider._ACTION, error_type=extension.DasExtensionError))
    monkeypatch.setattr(rms_provider, "_providers", {})
    monkeypatch.setattr(rms_provider, "_gemma_lifecycle", ProcessLocalLifecycle(
        runtime_action=rms_provider._GEMMA_ACTION, error_type=extension.DasExtensionError))
    monkeypatch.setattr(rms_provider, "_gated_lifecycle", ProcessLocalLifecycle(
        runtime_action=rms_provider._GATED_ACTION, error_type=extension.DasExtensionError))


_MODEL_INSTALLERS = (
    "hcu_vllm_das.offline_placement",
    "hcu_vllm_das.mtp_checkpoint",
    "hcu_vllm_das.models.ling_csa.registration",
    "hcu_vllm_das.models.minimax_m3_kv",
    "hcu_vllm_das.quantization.mixed_projection",
    "hcu_vllm_das.quantization.channel_qkv",
    "hcu_vllm_das.quantization.triton_quant_activation",
    "hcu_vllm_das.router_topk_softmax",
    "hcu_vllm_das.attention.fused_gate_quant",
    "hcu_vllm_das.attention.fused_gated_norm_quant",
)


def successful_importer(calls: list[str]):
    class RMSNorm:
        register_oot = staticmethod(lambda value: value)

    class MoeQuantType:
        W8A8 = "int8_w8a8"

    class Int8Oracle:
        installs = 0

        @classmethod
        def install(cls):
            cls.installs += 1
            return cls.installs == 1

    def get_aiter_moe_config(
        M,
        E,
        N1,
        N2,
        K,
        top_k,
        block_size,
        dtype,
        quant_type,
        activation="silu",
        gated=None,
        spec_sol_type=None,
        use_shuffle=0,
    ):
        return False, None

    def aiter_moe(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        moe_config,
        inplace=False,
        activation="silu",
        w1_scale=None,
        w2_scale=None,
        w1_zp=None,
        w2_zp=None,
        a1_scale=None,
        a2_scale=None,
        block_shape=None,
        global_num_experts=-1,
        expert_map=None,
        routed_scaling_factor=1.0,
        use_weight_shuffle=False,
        output_dtype=None,
        gemm1_alpha=None,
        gemm1_limit=None,
    ):
        return hidden_states

    modules = {
        "lightop.norm": SimpleNamespace(
            fused_add_rms_norm=lambda x, residual, weight, eps: (x, residual),
            rms_norm=lambda x, weight, eps, out: out,
            gemma_rmsnorm=lambda x, weight, eps, *, out: None,
            gemma_fused_add_rmsnorm=lambda x, residual, weight, eps: None,
            layer_norm_fwd_1pass_opt=lambda *args: None,
        ),
        "vllm.model_executor.layers.layernorm": SimpleNamespace(RMSNorm=RMSNorm),
        "vllm.utils.torch_utils": SimpleNamespace(
            direct_register_custom_op=lambda **kwargs: None
        ),
        "vllm.envs": SimpleNamespace(
            environment_variables={}, compile_factors=dict
        ),
        "aiter.moe": SimpleNamespace(
            MoeQuantType=MoeQuantType,
            get_aiter_moe_config=get_aiter_moe_config,
            aiter_moe=aiter_moe,
        ),
        "hcu_vllm_das.rms_norm": SimpleNamespace(),
        "hcu_vllm_das.gemma_rms_norm": SimpleNamespace(),
        "hcu_vllm_das.rms_norm_gated": SimpleNamespace(),
        "hcu_vllm_das.gdn_conv1d": SimpleNamespace(install=lambda transaction: True),
        "hcu_vllm_das.gdn_prefill": SimpleNamespace(
            install=lambda transaction: True, check_health=lambda: None,
        ),
        "hcu_vllm_das.gdn_decode": SimpleNamespace(
            install=lambda transaction: True, check_health=lambda: None,
        ),
        **{name: SimpleNamespace(install=lambda: True) for name in _MODEL_INSTALLERS},
        "hcu_vllm_das.qwen3_vl_tie_embeddings": SimpleNamespace(
            install=lambda: True, check_health=lambda: None,
        ),
        "hcu_vllm_das.moe.int8_oracle": Int8Oracle,
    }

    def import_module(name: str):
        calls.append(name)
        return modules[name]

    import_module.int8_oracle = Int8Oracle
    return import_module


def test_factory_declares_the_adapter_api_and_migrated_capabilities() -> None:
    spec = extension.extension_spec()

    assert isinstance(spec, ExtensionSpec)
    assert spec.name == "das-hcu"
    assert spec.api_version == 1
    assert spec.priority == 100
    assert spec.capabilities == frozenset(
        {"lightop-rms-norm", "qwen3vl-tie-word-embeddings"}
    )
    assert spec.activate is extension.activate_extension


def test_operator_activation_does_not_require_or_modify_int8_routing(monkeypatch):
    calls = []
    base = successful_importer(calls)

    def importer(name):
        if name == "aiter.moe" or name.startswith("hcu_vllm_das.moe"):
            raise AssertionError("Official INT8 routing must remain independent")
        return base(name)

    monkeypatch.setattr(extension, "_import_module", importer)
    extension.activate_extension(context())
    assert extension._activated is True
    assert "hcu_vllm_das.rms_norm" in calls


def test_extension_does_not_advertise_int8_without_public_registration():
    assert "aiter-int8-moe" not in extension.extension_spec().capabilities


def test_factory_does_not_claim_a_future_adapter_api() -> None:
    code = f"""
import sys
from types import ModuleType

adapter = ModuleType("hcu_adapter")
adapter.__path__ = []
extensions = ModuleType("hcu_adapter.extensions")
extensions.EXTENSION_API_VERSION = 2
extensions.ExtensionContext = object

class ExtensionSpec:
    def __init__(self, *, name, api_version, priority, capabilities, activate, check_health=None):
        self.name = name
        self.api_version = api_version
        self.priority = priority
        self.capabilities = capabilities
        self.activate = activate

extensions.ExtensionSpec = ExtensionSpec
sys.modules["hcu_adapter"] = adapter
sys.modules["hcu_adapter.extensions"] = extensions
sys.path.insert(0, {os.fspath(PLUGIN_SOURCE_ROOT)!r})

from hcu_vllm_das.extension import extension_spec
assert extension_spec().api_version == 1
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_discovery_and_factory_import_no_runtime_frameworks() -> None:
    code = f"""
import sys
sys.path.insert(0, {os.fspath(PLUGIN_SOURCE_ROOT)!r})
blocked = {{"torch", "vllm", "lightop", "aiter", "vllm_hcu"}}
before = set(sys.modules)
from hcu_vllm_das.extension import extension_spec
spec = extension_spec()
assert spec.name == "das-hcu"
introduced = (set(sys.modules) - before).intersection(blocked)
assert not introduced, introduced
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=dict(os.environ),
    )

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "version",
    (
        "0.36.0",
        "0.36.0rc1",
        "0.36.0.dev7",
        "0.36.0.post1",
        "0.36.0+rocm723",
        "0.36.1",
        "0.36.7+das.1",
    ),
)
def test_activation_accepts_the_vllm_036_release_line(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(extension, "_import_module", successful_importer(calls))

    extension.activate_extension(context(version))

    assert calls == [
        "lightop.norm",
        "vllm.model_executor.layers.layernorm",
        "vllm.utils.torch_utils",
        "hcu_vllm_das.gdn_conv1d",
        "hcu_vllm_das.gdn_prefill",
        "hcu_vllm_das.gdn_decode",
        "vllm.envs",
        "hcu_vllm_das.rms_norm",
        "hcu_vllm_das.gemma_rms_norm",
        "hcu_vllm_das.rms_norm_gated",
        "hcu_vllm_das.qwen3_vl_tie_embeddings",
        *_MODEL_INSTALLERS,
    ]


@pytest.mark.parametrize(
    "version",
    (
        None,
        "not-a-version",
        "1!0.36.0",
        "0.31.0",
        "0.31.9",
        "0.32.0",
        "0.32.9+das.1",
        "0.34.0",
    ),
)
def test_activation_rejects_unsupported_metadata_before_importing_runtime(
    monkeypatch: pytest.MonkeyPatch, version: str | None
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(extension, "_import_module", successful_importer(calls))

    with pytest.raises(
        extension.DasExtensionError,
        match=r">=0\.36\.0,<0\.37\.0",
    ):
        extension.activate_extension(context(version))

    assert calls == []
    assert extension._activated is False


@pytest.mark.parametrize(
    ("replacement", "message"),
    (
        (
            SimpleNamespace(
                rms_norm=None,
                fused_add_rms_norm=lambda x, residual, weight, eps: (x, residual),
            ),
            "rms_norm",
        ),
        (
            SimpleNamespace(
                rms_norm=lambda x, weight, eps, out: out,
                fused_add_rms_norm=None,
            ),
            "fused_add_rms_norm",
        ),
    ),
)
def test_missing_lightop_rmsnorm_symbol_fails_before_product_imports(
    monkeypatch: pytest.MonkeyPatch,
    replacement: object,
    message: str,
) -> None:
    calls: list[str] = []
    base = successful_importer(calls)

    def changed_importer(name: str):
        if name == "lightop.norm":
            calls.append(name)
            return replacement
        return base(name)

    monkeypatch.setattr(extension, "_import_module", changed_importer)

    with pytest.raises(extension.DasExtensionError, match=message):
        extension.activate_extension(context())

    assert "hcu_vllm_das.rms_norm" not in calls
    assert extension._activated is False


@pytest.mark.parametrize(
    ("replacement", "message"),
    (
        (
            SimpleNamespace(
                MoeQuantType=SimpleNamespace(W8A8="int8_w8a8"),
                get_aiter_moe_config=None,
                aiter_moe=lambda *args, **kwargs: None,
            ),
            "get_aiter_moe_config",
        ),
        (
            SimpleNamespace(
                MoeQuantType=SimpleNamespace(W8A8="int8_w8a8"),
                get_aiter_moe_config=lambda *args, **kwargs: (False, None),
                aiter_moe=None,
            ),
            "aiter_moe",
        ),
        (
            SimpleNamespace(
                MoeQuantType=SimpleNamespace(W8A8="changed"),
                get_aiter_moe_config=lambda *args, **kwargs: (False, None),
                aiter_moe=lambda *args, **kwargs: None,
            ),
            "MoeQuantType.W8A8",
        ),
    ),
)
def test_missing_aiter_int8_symbols_do_not_affect_rms_activation(
    monkeypatch: pytest.MonkeyPatch,
    replacement: object,
    message: str,
) -> None:
    calls: list[str] = []
    base = successful_importer(calls)

    def changed_importer(name: str):
        if name == "aiter.moe":
            calls.append(name)
            return replacement
        return base(name)

    monkeypatch.setattr(extension, "_import_module", changed_importer)

    extension.activate_extension(context())
    assert "aiter.moe" not in calls
    assert "hcu_vllm_das.moe.int8_oracle" not in calls
    assert extension._activated is True


@pytest.mark.parametrize(
    ("module_name", "callable_name", "replacement"),
    (
        (
            "aiter.moe",
            "get_aiter_moe_config",
            lambda M, E: (False, None),
        ),
        (
            "aiter.moe",
            "aiter_moe",
            lambda hidden_states, w1: hidden_states,
        ),
    ),
)
def test_changed_aiter_abi_does_not_affect_rms_activation(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    callable_name: str,
    replacement: object,
) -> None:
    calls: list[str] = []
    base = successful_importer(calls)

    def changed_importer(name: str):
        module = base(name)
        if name == module_name:
            setattr(module, callable_name, replacement)
        return module

    monkeypatch.setattr(extension, "_import_module", changed_importer)

    extension.activate_extension(context())
    assert "aiter.moe" not in calls
    assert "hcu_vllm_das.moe.int8_oracle" not in calls
    assert extension._activated is True


@pytest.mark.parametrize(
    ("module_name", "replacement", "message"),
    (
        (
            "vllm.model_executor.layers.layernorm",
            SimpleNamespace(RMSNorm=SimpleNamespace()),
            "RMSNorm.register_oot",
        ),
        (
            "vllm.utils.torch_utils",
            SimpleNamespace(direct_register_custom_op=None),
            "direct_register_custom_op",
        ),
    ),
)
def test_changed_vllm_api_fails_before_capability_registration(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    replacement: object,
    message: str,
) -> None:
    calls: list[str] = []
    base = successful_importer(calls)

    def changed_importer(name: str):
        if name == module_name:
            calls.append(name)
            return replacement
        return base(name)

    monkeypatch.setattr(extension, "_import_module", changed_importer)

    with pytest.raises(extension.DasExtensionError, match=message):
        extension.activate_extension(context())

    assert "hcu_vllm_das.rms_norm" not in calls
    assert extension._activated is False


def test_repeated_and_concurrent_activation_registers_capability_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    importer = successful_importer(calls)
    monkeypatch.setattr(extension, "_import_module", importer)

    with ThreadPoolExecutor(max_workers=8) as pool:
        tuple(pool.map(extension.activate_extension, [context()] * 32))
    extension.activate_extension(context())

    assert calls.count("hcu_vllm_das.rms_norm") == 1
    assert importer.int8_oracle.installs == 0
    activation = [
        "lightop.norm",
        "vllm.model_executor.layers.layernorm",
        "vllm.utils.torch_utils",
        "hcu_vllm_das.gdn_conv1d",
        "hcu_vllm_das.gdn_prefill",
        "hcu_vllm_das.gdn_decode",
        "vllm.envs",
        "hcu_vllm_das.rms_norm",
        "hcu_vllm_das.gemma_rms_norm",
        "hcu_vllm_das.rms_norm_gated",
        "hcu_vllm_das.qwen3_vl_tie_embeddings",
        *_MODEL_INSTALLERS,
    ]
    assert calls[:len(activation)] == activation
    assert set(calls[len(activation):]) == {"hcu_vllm_das.qwen3_vl_tie_embeddings"}


@pytest.mark.parametrize("documentation", (
    "rms_norm(arg0: torch.Tensor, arg1: torch.Tensor, arg2: typing.SupportsFloat, arg3: torch.Tensor) -> torch.Tensor",
    ("rms_norm(*args, **kwargs)\nOverloaded function.\n\n"
    "1. rms_norm(a, b, epsilon, out, required_extra)\n"
    "2. rms_norm(a, b, epsilon, out, optional_extra=False)"),
))
def test_uninspectable_native_rms_uses_documented_call_abi_before_publication(
    monkeypatch: pytest.MonkeyPatch, documentation: str,
) -> None:
    # A real C builtin without inspect metadata stands in for the pybind export.
    # Only its documentation is doubled; it must never be invoked by preflight.
    with pytest.raises(ValueError):
        inspect.signature(math.log)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "1")
    calls = []
    base = successful_importer(calls)
    getdoc = inspect.getdoc
    monkeypatch.setattr(inspect, "getdoc", lambda value: documentation if value is math.log else getdoc(value))

    def changed_importer(name):
        module = base(name)
        if name == "lightop.norm":
            module.rms_norm = math.log
        return module

    monkeypatch.setattr(extension, "_import_module", changed_importer)
    extension.activate_extension(context())
    assert extension._activated is True
    assert calls.index("lightop.norm") < calls.index("hcu_vllm_das.rms_norm")


@pytest.mark.parametrize("documentation", (
    None,
    "rms_norm(*args, **kwargs)",
    "rms_norm(a, b, epsilon)",
    "rms_norm(a, b, epsilon, out, required_extra)",
    "rms_norm(a, b, epsilon, *, out)",
    "another_function(a, b, epsilon, out)",
))
def test_uninspectable_native_rms_rejects_unproven_or_incompatible_doc_abi(
    monkeypatch: pytest.MonkeyPatch, documentation: str | None,
) -> None:
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "1")
    calls = []
    base = successful_importer(calls)
    getdoc = inspect.getdoc
    monkeypatch.setattr(inspect, "getdoc", lambda value: documentation if value is math.log else getdoc(value))

    def changed_importer(name):
        module = base(name)
        if name == "lightop.norm":
            module.rms_norm = math.log
        return module

    monkeypatch.setattr(extension, "_import_module", changed_importer)
    with pytest.raises(extension.DasExtensionError, match="documented.*argument"):
        extension.activate_extension(context())
    assert calls == ["lightop.norm"]
    assert extension._activated is False
    assert "hcu_vllm_das.rms_norm" not in calls


def test_uninspectable_python_rms_is_not_treated_as_a_native_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OpaquePythonCallable:
        """rms_norm(x, weight, epsilon, out) -> Tensor"""

        __signature__ = 42

        def __call__(self, x, weight, epsilon, out):
            raise AssertionError("preflight must not call providers")

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "1")
    calls = []
    base = successful_importer(calls)

    def changed_importer(name):
        module = base(name)
        if name == "lightop.norm":
            module.rms_norm = OpaquePythonCallable()
        return module

    monkeypatch.setattr(extension, "_import_module", changed_importer)
    with pytest.raises(extension.DasExtensionError, match="four-positional-argument") as caught:
        extension.activate_extension(context())
    assert calls == ["lightop.norm"]
    assert extension._activated is False
    assert "hcu_vllm_das.rms_norm" not in calls

    # The common process lifecycle latches and wraps the original ABI error.
    admission_error = caught.value.__cause__
    assert isinstance(admission_error, extension.DasExtensionError)
    assert isinstance(admission_error.__cause__, TypeError)
    assert "__signature__" in str(admission_error.__cause__)


@pytest.mark.parametrize("name", ("rms_norm", "fused_add_rms_norm"))
@pytest.mark.parametrize("kind", (
    "required_fifth", "only_three", "keyword_only", "coroutine", "generator", "async_generator",
))
def test_rms_call_contract_rejects_before_factors_or_oot_publication(
    monkeypatch: pytest.MonkeyPatch, name: str, kind: str,
) -> None:
    def required_fifth(a, b, c, d, e):
        raise AssertionError("preflight must not call providers")

    def only_three(a, b, c):
        raise AssertionError("preflight must not call providers")

    def keyword_only(a, b, c, *, d):
        raise AssertionError("preflight must not call providers")

    async def coroutine(a, b, c, d):
        raise AssertionError("preflight must not call providers")

    def generator(a, b, c, d):
        raise AssertionError("preflight must not call providers")
        yield

    async def async_generator(a, b, c, d):
        raise AssertionError("preflight must not call providers")
        yield

    replacements = {
        "required_fifth": required_fifth, "only_three": only_three,
        "keyword_only": keyword_only, "coroutine": coroutine,
        "generator": generator, "async_generator": async_generator,
    }
    calls: list[str] = []
    base = successful_importer(calls)

    def changed_importer(module_name: str):
        module = base(module_name)
        if module_name == "lightop.norm":
            setattr(module, name, replacements[kind])
        return module

    monkeypatch.setattr(extension, "_import_module", changed_importer)
    with pytest.raises(extension.DasExtensionError, match="four-positional-argument|synchronous"):
        extension.activate_extension(context())

    assert extension._activated is False
    assert calls == ["lightop.norm"]


def test_inspectable_native_rms_cannot_use_documentation_to_hide_wrong_arity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inspect.signature(math.sin).bind(0)
    calls: list[str] = []
    base = successful_importer(calls)
    getdoc = inspect.getdoc
    documentation_reads = []

    def documentation(function):
        if function is math.sin:
            documentation_reads.append(function)
            return "rms_norm(x, weight, epsilon, out)"
        return getdoc(function)

    def changed_importer(name: str):
        module = base(name)
        if name == "lightop.norm":
            module.rms_norm = math.sin
        return module

    monkeypatch.setattr(inspect, "getdoc", documentation)
    monkeypatch.setattr(extension, "_import_module", changed_importer)
    with pytest.raises(extension.DasExtensionError, match="four-positional-argument"):
        extension.activate_extension(context())

    assert calls == ["lightop.norm"]
    assert documentation_reads == []
    assert extension._activated is False


def test_native_rms_documentation_defaults_and_annotations_are_not_evaluated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = "HCU_RMS_DOC_SHOULD_NOT_EXECUTE"
    monkeypatch.delenv(marker, raising=False)
    documentation = (
        "rms_norm(a, b, epsilon, out, "
        "optional_extra=__import__('os').environ.__setitem__('"
        + marker + "', '1')) -> __import__('os').environ.__setitem__('"
        + marker + "', '1')"
    )
    calls: list[str] = []
    base = successful_importer(calls)
    getdoc = inspect.getdoc
    monkeypatch.setattr(inspect, "getdoc", lambda function: documentation if function is math.log else getdoc(function))

    def changed_importer(name: str):
        module = base(name)
        if name == "lightop.norm":
            module.rms_norm = math.log
        return module

    monkeypatch.setattr(extension, "_import_module", changed_importer)
    extension.activate_extension(context())

    assert extension._activated is True
    assert marker not in os.environ


@pytest.mark.parametrize("master,child", (("0", "0"), ("0", "1"), ("1", "0"), (None, None)))
def test_disabled_rms_publishes_official_fallback_without_importing_vendor(
    monkeypatch, master, child,
):
    for key, value in (("VLLM_HCU_USE_CUSTOM_OPS", master),
                       ("VLLM_HCU_USE_CUSTOM_RMS_NORM", child)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    calls = []
    base = successful_importer(calls)

    def importer(name):
        assert not name.startswith("lightop"), "disabled RMS must not load native DSOs"
        return base(name)

    monkeypatch.setattr(extension, "_import_module", importer)
    extension.activate_extension(context())
    extension.extension_spec().check_health()
    assert calls == ["vllm.model_executor.layers.layernorm", "vllm.utils.torch_utils",
                     "hcu_vllm_das.gdn_conv1d",
                     "hcu_vllm_das.gdn_prefill",
                     "hcu_vllm_das.gdn_decode",
                     "vllm.envs", "hcu_vllm_das.rms_norm",
                     "hcu_vllm_das.gemma_rms_norm",
                     "hcu_vllm_das.rms_norm_gated",
                     "hcu_vllm_das.qwen3_vl_tie_embeddings",
                     *_MODEL_INSTALLERS,
                     "hcu_vllm_das.qwen3_vl_tie_embeddings"]
    assert extension._activated


@pytest.mark.parametrize("requirement", ("extension", "capability"))
@pytest.mark.parametrize("after_disabled_activation", (False, True))
def test_required_rms_is_preflighted_even_when_switches_are_off(
    monkeypatch, requirement, after_disabled_activation,
):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "0")
    calls = []
    base = successful_importer(calls)

    def importer(name):
        if name == "lightop.norm":
            calls.append(name)
            raise ImportError("native provider unavailable")
        return base(name)

    monkeypatch.setattr(extension, "_import_module", importer)
    if after_disabled_activation:
        extension.activate_extension(context())
        assert "lightop.norm" not in calls
    required = ExtensionContext(adapter_version="0.5.22", vllm_version="0.36.0",
        requested_extensions={"das_hcu"} if requirement == "extension" else (),
        requested_capabilities={"lightop-rms-norm"} if requirement == "capability" else ())
    with pytest.raises(extension.DasExtensionError, match="native provider unavailable"):
        extension.activate_extension(required)
    assert calls.count("lightop.norm") == 1
    assert extension._activated is after_disabled_activation


def test_health_does_not_load_vendor_after_policy_change(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    calls = []
    monkeypatch.setattr(extension, "_import_module", successful_importer(calls))
    extension.activate_extension(context())
    assert "lightop.norm" not in calls
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    extension.check_health()
    assert "lightop.norm" not in calls  # Health is read-only, never initializes a provider.
    extension.get_lightop_norm()
    extension.check_health()
    assert calls.count("lightop.norm") == 1


def test_concurrent_first_use_resolves_vendor_once(monkeypatch):
    calls = []
    monkeypatch.setattr(extension, "_import_module", successful_importer(calls))
    with ThreadPoolExecutor(max_workers=8) as pool:
        providers = tuple(pool.map(lambda _: extension.get_lightop_norm(), range(32)))
    assert all(provider is providers[0] for provider in providers)
    assert calls == ["lightop.norm"]


def test_late_invalid_provider_is_latched_without_fallback(monkeypatch):
    calls = []
    def invalid(name):
        calls.append(name)
        return SimpleNamespace(rms_norm=None)
    monkeypatch.setattr(extension, "_import_module", invalid)
    for _ in range(2):
        with pytest.raises(extension.DasExtensionError, match="rms_norm"):
            extension.get_lightop_norm()
    assert calls == ["lightop.norm"]


def test_fork_during_vendor_resolution_refuses_without_waiting_on_parent(monkeypatch):
    import os
    import select
    import threading
    started, release = threading.Event(), threading.Event()
    base = successful_importer([])
    def importer(name):
        started.set()
        assert release.wait(10)
        return base(name)
    monkeypatch.setattr(extension, "_import_module", importer)
    reader, writer = os.pipe()
    child = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(extension.get_lightop_norm)
        assert started.wait(10)
        try:
            child = os.fork()
            if child == 0:
                os.close(reader)
                try:
                    extension.get_lightop_norm()
                except extension.DasExtensionError as error:
                    os.write(writer, str(error).encode())
                    os._exit(0)
                os._exit(2)
            os.close(writer)
            assert select.select([reader], [], [], 5)[0], "inherited provider lock deadlocked"
            assert b"inherited incomplete" in os.read(reader, 4096)
            assert os.waitpid(child, 0)[1] == 0
            child = None
        finally:
            release.set()
            os.close(reader)
            if child:
                os.kill(child, 9)
                os.waitpid(child, 0)
        assert future.result(timeout=10) is not None


@pytest.mark.parametrize("requirement", ("extension", "capability"))
def test_required_disabled_rms_validates_before_oot_registration(monkeypatch, requirement):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "0")
    calls = []
    monkeypatch.setattr(extension, "_import_module", successful_importer(calls))
    required = ExtensionContext(adapter_version="0.5.22", vllm_version="0.36.0",
        requested_extensions={"das_hcu"} if requirement == "extension" else (),
        requested_capabilities={"lightop-rms-norm"} if requirement == "capability" else ())
    extension.activate_extension(required)
    assert calls[0] == "lightop.norm"
    assert calls.index("lightop.norm") < calls.index("hcu_vllm_das.rms_norm")
    extension.check_health()
    assert calls.count("lightop.norm") == 1


def test_read_only_health_preserves_late_failure_after_switches_are_disabled(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    calls = []
    base = successful_importer(calls)
    def invalid(name):
        if name == "lightop.norm":
            calls.append(name)
            return SimpleNamespace(rms_norm=None)
        return base(name)
    monkeypatch.setattr(extension, "_import_module", invalid)
    extension.activate_extension(context())
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    with pytest.raises(extension.DasExtensionError, match="rms_norm"):
        extension.get_lightop_norm()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    # Health must neither retry the provider nor mask its failure.
    for _ in range(2):
        with pytest.raises(extension.DasExtensionError, match="rms_norm"):
            extension.check_health()
    assert calls.count("lightop.norm") == 1


@pytest.mark.parametrize("after_disabled_activation", (False, True))
@pytest.mark.parametrize("unavailable", ("import", "abi"))
def test_published_required_entry_point_preflights_provider_when_switches_are_off(
    monkeypatch, after_disabled_activation, unavailable,
):
    from importlib.metadata import EntryPoint

    from hcu_adapter.extensions import RequiredExtensionError, activate_extensions

    project = PLUGIN_SOURCE_ROOT.parent / "pyproject.toml"
    metadata = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["entry-points"]
    group = "hcu_adapter.extensions"
    points = [EntryPoint(name=name, value=value, group=group)
              for name, value in metadata[group].items()
              if value == "hcu_vllm_das.extension:extension_spec"]
    assert len(points) == 1
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "0")
    calls = []
    base = successful_importer(calls)

    def importer(name):
        if name == "lightop.norm":
            calls.append(name)
            if unavailable == "import":
                raise ImportError("required RMS provider unavailable")
            return SimpleNamespace(rms_norm=None)
        return base(name)

    monkeypatch.setattr(extension, "_import_module", importer)
    if after_disabled_activation:
        extension.activate_extension(context())
        assert "lightop.norm" not in calls
    required = ExtensionContext(adapter_version="0.5.22", vllm_version="0.36.0",
        requested_extensions={points[0].name})
    with pytest.raises(RequiredExtensionError, match=points[0].name):
        activate_extensions(required, entry_points=points)
    assert calls.count("lightop.norm") == 1


def test_tie_guard_install_failure_does_not_publish_extension(monkeypatch):
    base = successful_importer([])

    def fail():
        raise RuntimeError("missing Qwen3-VL constructor")

    def importer(name):
        if name == "hcu_vllm_das.qwen3_vl_tie_embeddings":
            return SimpleNamespace(install=fail)
        return base(name)

    monkeypatch.setattr(extension, "_import_module", importer)
    with pytest.raises(ExtensionCommitError, match="missing Qwen3-VL"):
        extension.activate_extension(context())
    assert extension._activated is False


def test_extension_health_checks_tie_guard_after_activation(monkeypatch):
    base = successful_importer([])
    guard = SimpleNamespace(install=lambda: True, check_health=lambda: None)

    def importer(name):
        if name == "hcu_vllm_das.qwen3_vl_tie_embeddings":
            return guard
        return base(name)

    monkeypatch.setattr(extension, "_import_module", importer)
    extension.activate_extension(context())

    def fail():
        raise RuntimeError("Qwen3-VL constructor replaced")

    guard.check_health = fail
    with pytest.raises(RuntimeError, match="constructor replaced"):
        extension.check_health()


@pytest.mark.parametrize("symbol", ("gemma_rmsnorm", "gemma_fused_add_rmsnorm"))
@pytest.mark.parametrize("cached", (False, True))
def test_gemma_admission_preflights_its_own_apis_before_use(monkeypatch, symbol, cached):
    calls = []
    base = successful_importer(calls)
    vendor = base("lightop.norm")
    monkeypatch.setattr(extension, "_import_module", base)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "0")
    if cached:
        extension.get_lightop_norm()
    setattr(vendor, symbol, None)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "1")
    calls.clear()
    extension.activate_extension(context())
    assert extension._activated
    assert "lightop.norm" not in calls
    with pytest.raises(extension.DasExtensionError, match=symbol):
        extension.get_lightop_gemma_norm()


def test_gemma_only_accepts_valid_provider(monkeypatch):
    calls = []
    monkeypatch.setattr(extension, "_import_module", successful_importer(calls))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "0")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "1")
    extension.activate_extension(context())
    assert "lightop.norm" not in calls
    assert extension.get_lightop_gemma_norm() is not None
    assert extension._activated


@pytest.mark.parametrize("missing", (False, True))
def test_default_qwen35_policy_admits_optional_lightop_only_on_use(monkeypatch, missing):
    calls = []
    base = successful_importer(calls)
    vendor = base("lightop.norm")
    if missing:
        vendor.gemma_rmsnorm = None
    monkeypatch.setattr(extension, "_import_module", base)
    for name in ("VLLM_HCU_USE_CUSTOM_OPS", "VLLM_HCU_USE_CUSTOM_RMS_NORM",
                 "VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM",
                 "VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED",
                 "VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D"):
        monkeypatch.delenv(name, raising=False)
    calls.clear()
    extension.activate_extension(context())
    extension.check_health()
    assert extension._activated
    assert "lightop.norm" not in calls
    if missing:
        with pytest.raises(extension.DasExtensionError, match="gemma_rmsnorm"):
            extension.get_lightop_gemma_norm()
    else:
        assert extension.get_lightop_gemma_norm() is vendor


@pytest.mark.parametrize("missing", ("gemma_rmsnorm", "gemma_fused_add_rmsnorm"))
@pytest.mark.parametrize("disable_after_failure", (False, True))
def test_cached_gemma_failure_latches_direct_and_aggregate_health(
    monkeypatch, missing, disable_after_failure,
):
    from hcu_adapter.extensions import ExtensionReport, ExtensionStatus, ExtensionCommitError
    from hcu_vllm_das import rms_provider

    calls = []
    importer = successful_importer(calls)
    vendor = importer("lightop.norm")
    setattr(vendor, missing, None)
    monkeypatch.setattr(extension, "_import_module", importer)
    extension.activate_extension(context())
    host = rms_provider.ProcessLocalLifecycle(
        runtime_action="test-host", error_type=ExtensionCommitError)
    report = ExtensionReport("das_hcu", "das-hcu", ExtensionStatus.ACTIVE,
                             frozenset({"lightop-rms-norm"}), "")
    host.record_extension_reports((report,))
    host.record_extension_health(report, extension.check_health)
    host.require_extension_healthy("lightop-rms-norm")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "1")
    with pytest.raises(extension.DasExtensionError, match=missing):
        extension.get_lightop_gemma_norm()
    if disable_after_failure:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "0")
    snapshot = list(calls)
    for _ in range(2):
        with pytest.raises(extension.DasExtensionError, match=missing):
            extension.check_health()
        with pytest.raises(ExtensionCommitError, match=missing):
            host.require_extension_healthy("lightop-rms-norm")
        with pytest.raises(extension.DasExtensionError, match=missing):
            extension.get_lightop_norm()
    assert calls == snapshot  # Health never retries native admission.


def test_concurrent_cached_gemma_admission_runs_once(monkeypatch):
    calls = []
    importer = successful_importer(calls)
    monkeypatch.setattr(extension, "_import_module", importer)
    provider = extension.get_lightop_norm()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "1")
    original = extension._validate_lightop_gemma_norm
    validations = []
    def validate(value):
        validations.append(value)
        original(value)
    monkeypatch.setattr(extension, "_validate_lightop_gemma_norm", validate)
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(value is provider for value in pool.map(
            lambda _: extension.get_lightop_gemma_norm(), range(32)))
    assert validations == [provider]


def test_gemma_keyword_out_native_documentation_is_admitted(monkeypatch):
    base = successful_importer([])
    vendor = base("lightop.norm")
    vendor.gemma_rmsnorm = math.log
    getdoc = inspect.getdoc
    monkeypatch.setattr(inspect, "getdoc", lambda f:
        "gemma_rmsnorm(x: Tensor, weight: Tensor, epsilon: float, *, out: Tensor) -> None"
        if f is math.log else getdoc(f))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "1")
    extension._validate_lightop_gemma_norm(vendor)


@pytest.mark.parametrize("first,second", [
    (a, b) for a in ("rms", "gemma", "gated")
    for b in ("rms", "gemma", "gated") if a != b
])
def test_lightop_capability_order_cannot_skip_a_later_abi(monkeypatch, first, second):
    calls = []
    importer = successful_importer(calls)
    vendor = importer("lightop.norm")
    symbol = {
        "rms": "rms_norm", "gemma": "gemma_rmsnorm",
        "gated": "layer_norm_fwd_1pass_opt",
    }[second]
    setattr(vendor, symbol, lambda wrong: None)
    monkeypatch.setattr(extension, "_import_module", importer)
    getters = {
        "rms": extension.get_lightop_norm,
        "gemma": extension.get_lightop_gemma_norm,
        "gated": extension.get_lightop_gated_norm,
    }
    assert getters[first]() is vendor
    for _ in range(2):
        with pytest.raises(extension.DasExtensionError, match=symbol):
            getters[second]()
    from hcu_vllm_das import rms_provider
    with pytest.raises(extension.DasExtensionError, match=symbol):
        rms_provider.check_provider_health()
    # A failure in one capability must remain visible through cached getters.
    with pytest.raises(extension.DasExtensionError, match=symbol):
        getters[first]()


@pytest.mark.parametrize("capability", ["rms", "gemma", "gated"])
def test_each_lightop_api_is_independent_and_concurrently_admitted_once(monkeypatch, capability):
    calls = []
    vendor = successful_importer([])("lightop.norm")
    required = {
        "rms": {"rms_norm", "fused_add_rms_norm"},
        "gemma": {"gemma_rmsnorm", "gemma_fused_add_rmsnorm"},
        "gated": {"layer_norm_fwd_1pass_opt"},
    }[capability]
    vendor = SimpleNamespace(**{name: value for name, value in vars(vendor).items()
                               if name in required})
    def importer(name):
        calls.append(name)
        return vendor
    monkeypatch.setattr(extension, "_import_module", importer)
    getter = {
        "rms": extension.get_lightop_norm,
        "gemma": extension.get_lightop_gemma_norm,
        "gated": extension.get_lightop_gated_norm,
    }[capability]
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(value is vendor for value in pool.map(lambda _: getter(), range(32)))
    assert calls == ["lightop.norm"]


def test_default_policy_without_lightop_activates_without_loading_it(monkeypatch):
    for key in ("VLLM_HCU_USE_CUSTOM_OPS", "VLLM_HCU_USE_CUSTOM_RMS_NORM",
                "VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM",
                "VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED"):
        monkeypatch.delenv(key, raising=False)
    calls = []
    base = successful_importer(calls)
    def importer(name):
        if name == "lightop.norm":
            raise ModuleNotFoundError(name="lightop")
        return base(name)
    monkeypatch.setattr(extension, "_import_module", importer)
    extension.activate_extension(context())
    extension.check_health()
    assert "lightop.norm" not in calls


@pytest.mark.parametrize("vendor", [None, ModuleType("causal_conv1d")])
@pytest.mark.parametrize("explicit_rms", [False, True])
def test_activation_with_real_conv_wrapper_does_not_need_vendor(monkeypatch, vendor, explicit_rms):
    from hcu_vllm_das import gdn_conv1d as conv
    for key in ("VLLM_HCU_USE_CUSTOM_OPS", "VLLM_HCU_USE_CUSTOM_RMS_NORM",
                "VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D"):
        monkeypatch.delenv(key, raising=False)
    if explicit_rms:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "1")
    monkeypatch.setitem(sys.modules, "causal_conv1d", vendor)
    for name, value in (("_installed", None), ("_installing", False), ("_failure", None),
                        ("_kernel", None), ("_resolving", False)):
        monkeypatch.setattr(conv, name, value)

    def official(x, weight, bias, conv_states, query_start_loc, cache_indices=None,
                 has_initial_state=None, activation="silu", pad_slot_id=-1,
                 null_block_id=0, metadata=None, validate_data=False):
        raise AssertionError("activation must not execute a conv kernel")

    core = SimpleNamespace(causal_conv1d_fn=official)
    modules = {conv._OWNER: core, conv._CANONICAL: core,
               "vllm.v1.attention.backends.utils": SimpleNamespace(PAD_SLOT_ID=-1, NULL_BLOCK_ID=0)}
    install = conv.install
    monkeypatch.setattr(conv, "install", lambda transaction: install(
        importer=modules.__getitem__, transaction=transaction))
    base = successful_importer([])
    monkeypatch.setattr(extension, "_import_module",
                        lambda name: conv if name == "hcu_vllm_das.gdn_conv1d" else base(name))
    extension.activate_extension(context())
    extension.check_health()
    assert conv.check_owned()
    assert conv._kernel is None
    assert extension._activated
    with pytest.raises(RuntimeError, match="provider admission failed"):
        conv._get_kernel()
    with pytest.raises(RuntimeError, match="provider admission failed"):
        extension.check_health()


def test_gdn_conv1d_health_failure_propagates_through_check_health(monkeypatch):
    calls = []
    base = successful_importer(calls)
    gdn = SimpleNamespace(install=lambda transaction: True, check_health=lambda: None)

    def importer(name):
        if name == "hcu_vllm_das.gdn_conv1d":
            calls.append(name)
            return gdn
        return base(name)

    monkeypatch.setattr(extension, "_import_module", importer)
    extension.activate_extension(context())
    extension.check_health()

    def fail():
        raise RuntimeError("causal_conv1d_fn replaced")

    gdn.check_health = fail
    with pytest.raises(RuntimeError, match="causal_conv1d_fn replaced"):
        extension.check_health()


def test_gdn_prefill_health_failure_propagates_through_check_health(monkeypatch):
    base = successful_importer([])
    gdn_mod = SimpleNamespace(install=lambda transaction: True, check_health=lambda: None)

    def importer(name):
        if name == "hcu_vllm_das.gdn_prefill":
            return gdn_mod
        return base(name)

    monkeypatch.setattr(extension, "_import_module", importer)
    extension.activate_extension(context())

    def fail():
        raise RuntimeError("GDN prefill kernel replaced")

    gdn_mod.check_health = fail
    with pytest.raises(RuntimeError, match="GDN prefill kernel replaced"):
        extension.check_health()


def test_gdn_decode_health_failure_propagates_through_check_health(monkeypatch):
    base = successful_importer([])
    gdn_mod = SimpleNamespace(install=lambda transaction: True, check_health=lambda: None)

    def importer(name):
        if name == "hcu_vllm_das.gdn_decode":
            return gdn_mod
        return base(name)

    monkeypatch.setattr(extension, "_import_module", importer)
    extension.activate_extension(context())

    def fail():
        raise RuntimeError("GDN decode kernel replaced")

    gdn_mod.check_health = fail
    with pytest.raises(RuntimeError, match="GDN decode kernel replaced"):
        extension.check_health()
