# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Publication contracts with metadata doubles; device execution is separate."""

from concurrent.futures import ThreadPoolExecutor
import os
from threading import RLock
from types import ModuleType, SimpleNamespace

import pytest

from hcu_adapter.extensions import ExtensionCommitError, ExtensionContext
from hcu_vllm_das import qwen38_qsa_activation as activation


def context(required=True, version="0.33.0"):
    return ExtensionContext(
        "0.0.1",
        version,
        requested_capabilities={activation.CAPABILITY} if required else (),
    )


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    state = dict(calls=0, fail=False, source="provider-v1", valid=True)
    native = type("NativeAttention", (), {})
    impl = type(
        "ProviderImpl",
        (),
        {
            "forward_qsa": lambda self, *a, **k: None,
            "do_kv_cache_update": lambda self, *a, **k: None,
        },
    )
    backend = type("ProviderBackend", (), {"get_impl_cls": staticmethod(lambda: impl)})
    attention = type("ProviderAttention", (native,), {})

    def reader(*a, **k):
        return None

    def validate():
        if not state["valid"]:
            raise RuntimeError("constructor binding changed")

    provider = SimpleNamespace(
        Qwen38QSABackend=backend,
        Qwen38QSAImpl=impl,
        Qwen38QSAAttention=attention,
        _CORE_ATTENTION=native,
        load_fp8_reader=lambda: reader,
        validate_attention_binding=validate,
    )

    class Core(ModuleType):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "Qwen4ExpQSAAttention":
                state["owner"] = value
                if value is attention:
                    state["calls"] += 1
                    if state["fail"]:
                        raise RuntimeError("failed after construction binding write")

    core = Core(activation.CORE)
    core.Qwen4ExpQSAAttention = native
    exec(
        "class Qwen4ExpDecoderLayer:\n"
        "    def __init__(self):\n"
        "        self.attn = Qwen4ExpQSAAttention()\n",
        vars(core),
    )
    envs = SimpleNamespace(environment_variables={})
    modules = {
        activation.CORE: core,
        "hcu_vllm_das.qwen38_qsa": provider,
        "vllm.envs": envs,
    }
    monkeypatch.setattr(activation, "_publication", None)
    monkeypatch.setattr(activation, "_failure", None)
    monkeypatch.setattr(activation, "_publishing", False)
    monkeypatch.setattr(activation, "_lock", RLock())
    monkeypatch.setattr(activation, "import_module", modules.__getitem__)
    monkeypatch.setattr(activation.inspect, "getsource", lambda obj: state["source"])
    return state, core, provider, envs


def test_master_disabled_discovery_does_not_import_core(registry, monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setattr(activation, "import_module", lambda name: pytest.fail(name))
    with pytest.raises(RuntimeError, match="rollback"):
        activation.activate(context(False))
    assert activation.extension_spec().capabilities == {activation.CAPABILITY}


def test_public_dtype_provider_discovery_needs_no_private_requirement(registry):
    state, _, provider, _ = registry
    activation.activate(context(False))
    activation.activate(context(True))
    activation.activate(context(False))
    activation.check_health()
    assert state["calls"] == 1 and state["owner"] is provider.Qwen38QSAAttention


def test_concurrent_idempotent_publication(registry):
    state, _, provider, _ = registry
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(activation.activate, [context()] * 8))
    activation.check_health()
    assert state["calls"] == 1 and state["owner"] is provider.Qwen38QSAAttention
    assert activation.compile_factor().startswith("qwen38-qsa-e5m2-v1:")


def test_foreign_registry_is_preserved(registry):
    state, core, *_ = registry
    foreign = core.Qwen4ExpQSAAttention = object()
    with pytest.raises(RuntimeError, match="another provider"):
        activation.activate(context())
    assert state["owner"] is foreign and state["calls"] == 0


def test_missing_core_api_is_clean_preparation_failure(registry):
    state, core, *_ = registry
    core.Qwen4ExpDecoderLayer = None
    with pytest.raises(RuntimeError, match="construction call site"):
        activation.activate(context())
    assert state["calls"] == 0 and activation._failure is None


def test_commit_failure_stays_fatal(registry):
    state, *_ = registry
    state["fail"] = True
    with pytest.raises(ExtensionCommitError):
        activation.activate(context())
    state["fail"] = False
    with pytest.raises(ExtensionCommitError):
        activation.activate(context())
    assert state["calls"] == 1 and not activation._publishing


@pytest.mark.parametrize(
    "drift",
    [
        "owner",
        "caller",
        "constructor",
        "factor",
        "reader",
        "source",
        "impl",
        "coherent_impl",
    ],
)
def test_post_publication_drift_latches(registry, drift):
    state, core, provider, envs = registry
    activation.activate(context())
    if drift == "owner":
        core.Qwen4ExpQSAAttention = object()
    elif drift == "caller":
        core.Qwen4ExpDecoderLayer.__init__ = lambda self: None
    elif drift == "constructor":
        state["valid"] = False
    elif drift == "factor":
        envs.environment_variables[activation.FACTOR] = lambda: "foreign"
    elif drift == "reader":
        provider.load_fp8_reader = lambda: object()
    elif drift == "source":
        state["source"] = "provider-v2"
    elif drift == "impl":
        provider.Qwen38QSAImpl = object()
    elif drift == "coherent_impl":
        replacement = provider.Qwen38QSAImpl = object()
        provider.Qwen38QSABackend.get_impl_cls = staticmethod(lambda: replacement)
    with pytest.raises(ExtensionCommitError):
        activation.check_health()
    with pytest.raises(ExtensionCommitError):
        activation.activate(context())
    assert state["calls"] == 1


@pytest.mark.parametrize("change", ["policy", "version"])
def test_active_policy_or_version_drift_is_fatal(registry, monkeypatch, change):
    activation.activate(context())
    if change == "policy":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    with pytest.raises(ExtensionCommitError):
        activation.activate(
            context(
                required=change != "policy",
                version="0.34.0" if change == "version" else "0.33.0",
            )
        )
    with pytest.raises(ExtensionCommitError):
        activation.check_health()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires actual CPU fork")
@pytest.mark.parametrize("in_flight", [False, True])
def test_real_fork_requires_fresh_activation(registry, in_flight):
    import signal

    activation.activate(context())
    activation._publishing = in_flight
    pid = os.fork()
    if pid == 0:
        signal.alarm(5)
        try:
            activation.activate(context())
            activation.check_health()
        except ExtensionCommitError:
            os._exit(0 if in_flight else 2)
        except BaseException:
            os._exit(3)
        os._exit(4 if in_flight else 0)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
