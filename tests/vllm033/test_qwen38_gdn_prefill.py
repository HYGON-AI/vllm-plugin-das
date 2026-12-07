# SPDX-License-Identifier: Apache-2.0
"""GDN publication/rollback contracts; external native preparation is doubled.

These CPU tests use the real Core consumer and Adapter runner registry. They
do not grant device, runner construction, Graph or model qualification.
"""

import os
import ctypes
import select
import signal
from threading import Event, RLock, Thread
from types import SimpleNamespace

import pytest

from hcu_adapter.extensions import ExtensionCommitError, ExtensionContext
from hcu_vllm_das import qwen38_gdn_prefill as provider


@pytest.fixture
def clean(monkeypatch):
    from vllm import envs

    monkeypatch.delenv(provider.SWITCH, raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    envs.environment_variables.pop(provider.FACTOR, None)
    for name, value in {
        "_lock": RLock(), "_pid": None, "_policy": None, "_failure": False,
        "_publishing": False, "_bindings": (), "_files": (), "_identity": None,
        "_registration": None, "_model_scope": False, "_native_calls": 0,
        "_tiling": None,
    }.items():
        monkeypatch.setattr(provider, name, value)
    return envs


@pytest.fixture
def prepared(clean, monkeypatch, tmp_path):
    from vllm import platforms
    from vllm.third_party.flash_linear_attention.ops import chunk, chunk_delta_h
    from hcu_adapter.bridges import vllm_model_runner as registry

    monkeypatch.setenv(provider.SWITCH, "1")
    # Only the external admission protocol is doubled: no device is queried,
    # no architecture is fabricated and no native math executes in this suite.
    monkeypatch.setattr(platforms, "current_platform", SimpleNamespace(
        is_rocm=lambda: True, device_name="hcu",
    ))
    monkeypatch.setattr(registry, "_factories", {})
    monkeypatch.setattr(registry, "_frozen", False)
    monkeypatch.setattr(registry, "_pid", os.getpid())
    monkeypatch.setattr(registry, "_lock", RLock())
    canonical = chunk_delta_h.chunk_gated_delta_rule_fwd_h
    monkeypatch.setattr(chunk, provider._H, canonical)
    asset = tmp_path / "external-provider-identity"
    asset.write_bytes(b"protocol fixture, not a native binary")

    def replacement(*args, **kwargs):
        raise AssertionError("CPU lifecycle test must not execute recurrence")

    monkeypatch.setattr(provider, "_prepare", lambda: (
        chunk, replacement,
        ((chunk, provider._H, replacement), (chunk_delta_h, provider._H, canonical)),
        {"external-protocol-identity": asset},
    ))
    return chunk, chunk_delta_h, canonical, replacement, registry, asset


def context():
    return ExtensionContext("0.0.1", "0.33.0")


@pytest.mark.parametrize("child,master,expected", [
    (None, None, False), ("1", None, True), ("true", "1", True),
    ("1", "0", False), ("off", "1", False),
])
def test_opt_in_and_master_rollback(clean, monkeypatch, child, master, expected):
    if child is not None:
        monkeypatch.setenv(provider.SWITCH, child)
    if master is not None:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    assert provider.enabled() is expected


def test_default_activation_does_not_prepare_a_native_provider(clean, monkeypatch):
    def forbidden():
        raise AssertionError("disabled discovery must not prepare native code")

    monkeypatch.setattr(provider, "_prepare", forbidden)
    provider.activate(context())
    provider.activate(context())
    provider.extension_spec().check_health()
    assert provider.provider_state()["enabled"] is False
    assert provider._registration is None


def test_default_identity_enters_real_normal_and_aot_compile_factors(clean):
    from vllm.compilation.caching import aot_compile_hash_factors
    from vllm.config import VllmConfig

    config = VllmConfig()
    before = aot_compile_hash_factors(config)
    provider.activate(context())
    assert clean.compile_factors()[provider.FACTOR] == provider.compile_factor()
    assert before != aot_compile_hash_factors(config)


def test_enabled_publication_keeps_the_canonical_leaf_and_has_a_runner_guard(prepared):
    chunk, leaf, canonical, replacement, registry, _ = prepared
    provider.activate(context())
    provider.activate(context())
    assert chunk.chunk_gated_delta_rule_fwd_h is replacement
    assert leaf.chunk_gated_delta_rule_fwd_h is canonical
    registry.require_model_runner_factory(provider._registration)
    assert provider.extension_spec().check_health is provider.check_health


def test_context_version_cannot_change_after_publication(prepared):
    provider.activate(context())
    with pytest.raises(ExtensionCommitError):
        provider.activate(ExtensionContext("0.0.1", "0.34.0"))
    with pytest.raises(ExtensionCommitError):
        provider.check_health()


def test_foreign_factor_refuses_before_publication(prepared, clean):
    chunk, _, canonical, _, _, _ = prepared
    foreign = lambda: "foreign"  # noqa: E731
    clean.environment_variables[provider.FACTOR] = foreign
    with pytest.raises(RuntimeError, match="before environment caching"):
        provider.activate(context())
    assert chunk.chunk_gated_delta_rule_fwd_h is canonical
    assert not provider._failure
    assert clean.environment_variables[provider.FACTOR] is foreign


def test_failed_runner_registration_after_alias_publication_is_fatal(prepared):
    chunk, leaf, canonical, replacement, registry, _ = prepared
    registry._frozen = True
    with pytest.raises(ExtensionCommitError):
        provider.activate(context())
    assert chunk.chunk_gated_delta_rule_fwd_h is replacement
    assert leaf.chunk_gated_delta_rule_fwd_h is canonical
    registry._frozen = False
    with pytest.raises(ExtensionCommitError):
        provider.activate(context())


@pytest.mark.parametrize("change", ["policy", "factor", "consumer", "file", "factory"])
def test_changed_owner_latches_failure_before_replay(prepared, clean, monkeypatch, change):
    chunk, _, _, _, registry, asset = prepared
    provider.activate(context())
    if change == "policy":
        monkeypatch.setenv(provider.SWITCH, "0")
    elif change == "factor":
        clean.environment_variables.pop(provider.FACTOR)
    elif change == "consumer":
        chunk.chunk_gated_delta_rule_fwd_h = lambda: None
    elif change == "file":
        asset.write_bytes(b"changed external identity")
    else:
        registry._factories.clear()
    calls = []

    class Parent:
        def execute_model(self, value):
            calls.append(value)

    class Guarded(provider._ReplayGuard, Parent):
        pass

    with pytest.raises(ExtensionCommitError):
        Guarded().execute_model("must not reach a captured execution")
    assert not calls
    monkeypatch.setenv(provider.SWITCH, "1")
    with pytest.raises(ExtensionCommitError):
        provider.check_health()


def test_replay_guard_preserves_parent_arguments_and_result(prepared):
    provider.activate(context())
    calls = []
    result = object()

    class Parent:
        def execute_model(self, *args, **kwargs):
            calls.append((args, kwargs))
            return result

    class Guarded(provider._ReplayGuard, Parent):
        pass

    assert Guarded().execute_model(1, selected="batch") is result
    assert calls == [((1,), {"selected": "batch"})]


def test_native_c_environment_change_is_rejected_before_replay(prepared):
    # C++ reads libc getenv, which can differ from Python's os.environ.
    libc = ctypes.PyDLL(None)
    libc.setenv.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    libc.unsetenv.argtypes = (ctypes.c_char_p,)
    name = b"AITER_FLA_FORCE_BV"
    previous = os.environ.get(name.decode())
    assert libc.unsetenv(name) == 0
    try:
        provider.activate(context())
        assert libc.setenv(name, b"16", 1) == 0
        with pytest.raises(ExtensionCommitError):
            provider.compile_factor()
        assert libc.unsetenv(name) == 0
        with pytest.raises(ExtensionCommitError):
            provider.check_health()
    finally:
        if previous is None:
            libc.unsetenv(name)
        else:
            libc.setenv(name, previous.encode(), 1)


@pytest.mark.parametrize("value", ["16", "32", "64", "128", "unknown"])
def test_nondefault_native_tiles_refuse_before_publication(prepared, monkeypatch, value):
    chunk, _, canonical, _, _, _ = prepared
    monkeypatch.setenv("AITER_FLA_FORCE_BV", value)
    with pytest.raises(RuntimeError, match="default AITER BV policy"):
        provider.activate(context())
    assert chunk.chunk_gated_delta_rule_fwd_h is canonical
    assert provider._registration is None
    assert not provider._failure


def test_fork_rejects_inherited_publication_without_parent_lock(prepared):
    provider.activate(context())
    read_fd, write_fd = os.pipe()
    held, release = Event(), Event()

    def hold():
        with provider._lock:
            held.set()
            release.wait(20)

    thread = Thread(target=hold)
    thread.start()
    assert held.wait(5)
    # The child's main thread cannot acquire this other thread's inherited
    # lock unless register_at_fork replaces it.
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        try:
            provider.check_health()
        except ExtensionCommitError:
            os.write(write_fd, b"refused")
        finally:
            os._exit(0)
    os.close(write_fd)
    ready = []
    try:
        ready, _, _ = select.select([read_fd], [], [], 10)
        assert ready, "inherited provider guard hung"
        assert os.read(read_fd, 64) == b"refused"
    finally:
        os.close(read_fd)
        if not ready:
            os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        release.set()
        thread.join(5)
