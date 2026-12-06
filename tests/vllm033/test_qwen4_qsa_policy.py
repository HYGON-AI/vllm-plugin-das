# SPDX-License-Identifier: Apache-2.0
"""Selector policy and cache-registration contracts; no device qualification."""

from types import SimpleNamespace

import pytest

from hcu_vllm_das import environment


@pytest.fixture(autouse=True)
def clean_policy(monkeypatch):
    for name in ("VLLM_HCU_QSA_FUSED_SELECT", "VLLM_HCU_QSA_BACKEND",
                 "VLLM_HCU_USE_CUSTOM_OPS"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("raw,expected", [(None, "auto"), ("0", "core"),
                                        ("1", "fused"), ("off", "core"),
                                        ("TRUE", "fused")])
def test_explicit_policy_preserves_the_merged_default(monkeypatch, raw, expected):
    if raw is not None:
        monkeypatch.setenv("VLLM_HCU_QSA_FUSED_SELECT", raw)
    assert environment.qsa_selector_policy() == expected


@pytest.mark.parametrize("raw", [None, "0"])
def test_master_rollback_uses_core_selection(monkeypatch, raw):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    if raw is not None:
        monkeypatch.setenv("VLLM_HCU_QSA_FUSED_SELECT", raw)
    assert environment.qsa_selector_policy() == "core"


@pytest.mark.parametrize("setting,value", [("VLLM_HCU_USE_CUSTOM_OPS", "0"),
                                          ("VLLM_HCU_QSA_BACKEND", "triton"),
                                          ("VLLM_HCU_QSA_BACKEND", "boltops")])
def test_incompatible_explicit_fusion_is_not_silently_downgraded(monkeypatch, setting, value):
    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_SELECT", "1")
    monkeypatch.setenv(setting, value)
    with pytest.raises(ValueError, match="VLLM_HCU_QSA_FUSED_SELECT"):
        environment.qsa_selector_policy()


def test_invalid_boolean_is_rejected(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_SELECT", "invalid")
    with pytest.raises(ValueError, match="boolean"):
        environment.qsa_selector_policy()


def test_policy_participates_in_the_official_compile_factor_registry(monkeypatch):
    # This double models only the external registry protocol, not a Core config.
    registry = SimpleNamespace(environment_variables={}, compile_factors=lambda: {},
                               _is_envs_cache_enabled=lambda: False)
    environment.register_qsa_compile_factor(registry)
    assert environment.owns_qsa_compile_factor(registry)
    getter = registry.environment_variables[environment.QSA_SELECTOR_COMPILE_FACTOR]
    initial = getter()
    assert initial.endswith(":auto") and len(initial.split(":")[0]) == 64
    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_SELECT", "0")
    assert getter().endswith(":core")
    assert getter().split(":")[0] == initial.split(":")[0]
    environment.register_qsa_compile_factor(registry)
    assert len(registry.environment_variables) == 1


def test_foreign_compile_factor_is_preserved():
    def foreign():
        return "foreign"
    registry = SimpleNamespace(
        environment_variables={environment.QSA_SELECTOR_COMPILE_FACTOR: foreign},
        compile_factors=lambda: {}, _is_envs_cache_enabled=lambda: False,
    )
    with pytest.raises(RuntimeError, match="another owner"):
        environment.register_qsa_compile_factor(registry)
    assert registry.environment_variables[environment.QSA_SELECTOR_COMPILE_FACTOR] is foreign


def test_registration_cannot_start_after_environment_caching():
    registry = SimpleNamespace(environment_variables={}, compile_factors=lambda: {},
                               _is_envs_cache_enabled=lambda: True)
    with pytest.raises(RuntimeError, match="before.*cach"):
        environment.register_qsa_compile_factor(registry)
    assert registry.environment_variables == {}


def test_official_normal_and_aot_hashes_include_selector_policy(monkeypatch):
    from vllm import envs
    from vllm.compilation.caching import aot_compile_hash_factors
    from vllm.config import VllmConfig

    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    environment.register_qsa_compile_factor(envs)
    config = VllmConfig()
    hashes = {}
    for value in ("0", "off", "1", "true"):
        monkeypatch.setenv("VLLM_HCU_QSA_FUSED_SELECT", value)
        hashes[value] = aot_compile_hash_factors(config)
        assert envs.compile_factors()[environment.QSA_SELECTOR_COMPILE_FACTOR].endswith(
            ":core" if value in ("0", "off") else ":fused"
        )
    assert hashes["0"] == hashes["off"]
    assert hashes["1"] == hashes["true"]
    assert hashes["0"] != hashes["1"]
