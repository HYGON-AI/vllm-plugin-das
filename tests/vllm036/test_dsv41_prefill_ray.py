# SPDX-License-Identifier: Apache-2.0
"""Ray DP must preserve driver overrides before applying the PCP8 preset."""
import os
from types import SimpleNamespace

import pytest
from vllm import envs
from vllm.ray import ray_env

from hcu_vllm_das import environment


_PRESET = "VLLM_HCU_DSV41_SLO_SCHEDULING"
_SCHEDULER = {
    "AX_TRA155_SPF": "0",
    "AX_PREFIX_MODE": "off",
    "AX_TRA158_WAIT_S": "12",
    "AX_SPF_MEDIUM_SLOT": "0",
    "AX_SPF_SLACK": "0",
    "AX_SPF_FAIR": "0",
    "AX_SPF_COHORT": "0",
    "AX_SPF_SLO": "0",
    "AX_SPF_BALANCE": "0",
    "AX_SPF_HEADROOM": "0",
    "AX_SPF_MEDIUM_DEADLINE": "1",
}
_KERNELS = {
    "AX_TRA160_EXACT_ROPE": "0",
    "HCU_DSV41_PREFILL_SLOTS": "0",
    "HCU_DSV41_PREFILL_ROPE": "0",
    "HCU_DSV41_PREFILL_TOP512": "0",
}
_OVERRIDES = {**_SCHEDULER, **_KERNELS}


@pytest.fixture
def actor_env(monkeypatch):
    registry = {k: v for k, v in envs.environment_variables.items()
                if k not in _OVERRIDES and k != _PRESET}
    monkeypatch.setattr(envs, "environment_variables", registry)
    monkeypatch.setattr(envs, "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", "")
    monkeypatch.setattr(envs, "VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY", "")
    monkeypatch.setattr(ray_env, "RAY_NON_CARRY_OVER_ENV_VARS", set())
    environment.register_compile_factors(envs)
    environment.register_compile_factors(envs)  # repeated plugin activation

    def copy(driver, **kwargs):
        with monkeypatch.context() as scoped:
            scoped.setattr(os, "environ", driver.copy())
            names = ray_env.get_env_vars_to_copy(destination="EngineCoreActor", **kwargs)
            return {k: os.environ[k] for k in names if k in os.environ}

    return copy


@pytest.mark.parametrize("value", ["0", "1"])
def test_strict_core_validation_accepts_only_registered_switches(actor_env, monkeypatch, value):
    from vllm.platforms.interface import Platform

    monkeypatch.setattr(os, "environ", {_PRESET: value})
    Platform.validate_environ(hard_fail=True)
    unknown = _PRESET + "_TYPO"
    os.environ[unknown] = "1"
    with pytest.raises(ValueError, match=unknown):
        Platform.validate_environ(hard_fail=True)


def test_only_explicit_overrides_are_forwarded(actor_env):
    preset = {_PRESET: "1"}
    assert actor_env(preset) == preset
    assert actor_env(_OVERRIDES) == _OVERRIDES
    driver = {**preset, **_OVERRIDES}
    assert actor_env({**driver, "AX_UNRELATED": "1", "HCU_UNRELATED": "1"}) == driver


def test_ray_exclusions_take_precedence(actor_env, monkeypatch):
    monkeypatch.setattr(ray_env, "RAY_NON_CARRY_OVER_ENV_VARS", {"AX_SPF_HEADROOM"})
    driver = {_PRESET: "1", "AX_SPF_HEADROOM": "0", "HCU_DSV41_PREFILL_ROPE": "0"}
    assert actor_env(driver, exclude_vars={"HCU_DSV41_PREFILL_ROPE"}) == {_PRESET: "1"}


@pytest.mark.parametrize("initial, override", [
    ({}, {_PRESET: "1"}),
    ({_PRESET: "1"}, {"AX_TRA158_WAIT_S": "90"}),
    ({"AX_TRA155_SPF": "0"}, {"AX_SPF_HEADROOM": "0"}),
    ({}, _SCHEDULER),
])
def test_scheduler_overrides_preserve_compile_keys(actor_env, monkeypatch, initial, override):
    from vllm.compilation.caching import aot_compile_hash_factors

    cfg = SimpleNamespace(compile_factors=lambda: {"model": "fixed-model"})
    for name in (*_OVERRIDES, _PRESET):
        monkeypatch.delenv(name, raising=False)
    for name, value in initial.items():
        monkeypatch.setenv(name, value)
    before = aot_compile_hash_factors(cfg)
    driver = {**initial, **override}
    assert actor_env(driver) == driver
    for name, value in override.items():
        monkeypatch.setenv(name, value)
    assert aot_compile_hash_factors(cfg) == before


@pytest.mark.parametrize("name", list(_KERNELS))
@pytest.mark.parametrize("master", ["0", "1"])
def test_kernel_overrides_still_affect_compile_keys(actor_env, monkeypatch, name, master):
    from vllm.compilation.caching import aot_compile_hash_factors

    cfg = SimpleNamespace(compile_factors=lambda: {"model": "fixed-model"})
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.delenv(name, raising=False)
    default = aot_compile_hash_factors(cfg)
    monkeypatch.setenv(name, "1")
    enabled = aot_compile_hash_factors(cfg)
    assert actor_env({name: "0"}) == {name: "0"}
    monkeypatch.setenv(name, "0")
    disabled = aot_compile_hash_factors(cfg)
    if master == "0":
        assert enabled == default == disabled
    elif name == "AX_TRA160_EXACT_ROPE":
        assert enabled == default != disabled
    else:
        # A forced opt-in outside PCP8 must not reuse an automatic fallback.
        assert enabled != default and default != disabled and enabled != disabled


def test_worker_top512_default_keeps_driver_cache_key(actor_env, monkeypatch):
    from vllm.compilation.caching import aot_compile_hash_factors

    key = "HCU_DSV41_PREFILL_TOP512"
    cfg = SimpleNamespace(compile_factors=lambda: {"model": "fixed-model"})
    device = SimpleNamespace(type="cuda")
    monkeypatch.setattr(environment, "_top512_auto", None)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(os, "environ", os.environ.copy())
    os.environ.pop(key, None)
    before = aot_compile_hash_factors(cfg)
    environment.configure_prefill_top512(device, True)
    assert os.environ[key] == "1"
    assert aot_compile_hash_factors(cfg) == before
    environment.configure_prefill_top512(device, False)
    assert key not in os.environ
    assert aot_compile_hash_factors(cfg) == before


def test_ray_actor_applies_legacy_overrides(actor_env, monkeypatch):
    from test_spf_port import big_scheduler, plugin

    monkeypatch.setattr(plugin, "is_layer_split_mooncake_producer", lambda cfg: True)
    for name in (*_OVERRIDES, _PRESET):
        monkeypatch.delenv(name, raising=False)

    def scheduler(**overrides):
        with monkeypatch.context() as scoped:
            for name, value in actor_env({_PRESET: "1", **overrides}).items():
                scoped.setenv(name, value)
            return big_scheduler(False, False)

    assert scheduler()._spf_slo.headroom
    assert not scheduler(AX_TRA155_SPF="0")._spf
    assert not scheduler(AX_SPF_HEADROOM="0")._spf_slo.headroom
    engine = scheduler(AX_SPF_SLO="0", AX_TRA158_WAIT_S="12")
    assert engine._spf_slo is None and engine._spf_max_wait == 12
    with pytest.raises(ValueError, match="prefix probing"):
        scheduler(AX_PREFIX_MODE="off")
