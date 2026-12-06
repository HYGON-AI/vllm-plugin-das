# SPDX-License-Identifier: Apache-2.0
"""CPU publication protocol; external platform/native activation are doubled."""

import os
import signal
import sys
from threading import RLock
from types import ModuleType, SimpleNamespace

import pytest

from hcu_adapter.extensions import ExtensionCommitError, ExtensionContext
from hcu_vllm_das import qwen4_qsa_activation as activation
from hcu_vllm_das import environment


@pytest.fixture
def prepared(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_QSA_FUSED_SELECT", raising=False)
    monkeypatch.delenv("VLLM_HCU_QSA_BACKEND", raising=False)
    envs = SimpleNamespace(environment_variables={}, compile_factors=lambda: {},
                           _is_envs_cache_enabled=lambda: False)
    platform = ModuleType("vllm.platforms")
    platform.current_platform = SimpleNamespace(is_rocm=lambda: True, device_name="hcu")
    import vllm

    monkeypatch.setattr(vllm, "envs", envs)
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platform)
    state = dict(installs=0, bf16_installs=0, health_failure=False,
                 router_failure=False, reader_failure=False)

    def health():
        if state["health_failure"]:
            raise RuntimeError("external native owner failed")

    def install():
        state["installs"] += 1
        return health

    def router():
        if state["router_failure"]:
            raise RuntimeError("external router publication failed")

    def reader():
        state["bf16_installs"] += 1
        if state["reader_failure"]:
            raise RuntimeError("external BF16 reader publication failed")

    for name, callback in (
        ("hcu_vllm_das.attention.qwen4_qsa", {"install": install}),
        ("hcu_vllm_das.attention.qwen4_qsa_bf16", {"install": reader}),
        ("hcu_vllm_das.moe.qwen4_softmax", {"install_qwen4_packed_dp_router": router}),
    ):
        module = ModuleType(name)
        vars(module).update(callback)
        monkeypatch.setitem(sys.modules, name, module)
    for name, value in (("_lock", RLock()), ("_provider_health", None),
                        ("_active_pid", None), ("_failure", None), ("_publishing", False)):
        monkeypatch.setattr(activation, name, value)
    return state, envs


def context(version="0.33.0"):
    return ExtensionContext("0.0.1", version,
                            requested_capabilities={"qwen38-qsa-fp8"})


def test_successful_publication_has_a_host_health_checker(prepared):
    state, envs = prepared
    activation.activate(context())
    activation.activate(context())
    activation.extension_spec().check_health()
    assert state["installs"] == 1
    assert state["bf16_installs"] == 1
    assert environment.owns_qsa_compile_factor(envs)


@pytest.mark.parametrize("failure", ["factor", "health", "version"])
def test_post_publication_failure_remains_fatal_after_repair(prepared, failure):
    state, envs = prepared
    activation.activate(context())
    if failure == "factor":
        envs.environment_variables.clear()
    elif failure == "health":
        state["health_failure"] = True
    with pytest.raises(ExtensionCommitError):
        if failure == "version":
            activation.activate(context("0.34.0"))
        else:
            activation.check_health()
    state["health_failure"] = False
    environment.register_qsa_compile_factor(envs)
    with pytest.raises(ExtensionCommitError):
        activation.activate(context())


@pytest.mark.parametrize("failure", ["router_failure", "reader_failure"])
def test_failure_after_qsa_publication_is_not_optional(prepared, failure):
    state, _ = prepared
    state[failure] = True
    with pytest.raises(ExtensionCommitError):
        activation.activate(context())
    state[failure] = False
    with pytest.raises(ExtensionCommitError):
        activation.check_health()


def test_foreign_factor_fails_before_native_publication(prepared):
    state, envs = prepared
    def foreign():
        return "foreign"
    envs.environment_variables[environment.QSA_SELECTOR_COMPILE_FACTOR] = foreign
    with pytest.raises(RuntimeError, match="another owner"):
        activation.activate(context())
    assert state["installs"] == 0
    assert activation._failure is None
    assert envs.environment_variables[environment.QSA_SELECTOR_COMPILE_FACTOR] is foreign


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires actual CPU fork")
@pytest.mark.parametrize("in_flight", [False, True])
def test_fork_requires_fresh_activation_and_rejects_incomplete_publication(prepared, in_flight):
    activation.activate(context())
    activation._publishing = in_flight
    pid = os.fork()
    if pid == 0:
        signal.alarm(5)
        try:
            with pytest.raises((RuntimeError, ExtensionCommitError)):
                activation.check_health()
            if in_flight:
                with pytest.raises(ExtensionCommitError):
                    activation.activate(context())
            else:
                activation.activate(context())
                activation.check_health()
        except BaseException:
            os._exit(2)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    activation._publishing = False
    assert os.waitstatus_to_exitcode(status) == 0
