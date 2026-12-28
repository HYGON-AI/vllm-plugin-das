from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


PLUGIN_SOURCE_ROOT = Path(__file__).resolve().parents[2] / "adapter_extension" / "src"
sys.path.insert(0, os.fspath(PLUGIN_SOURCE_ROOT))

from hcu_vllm_das.environment import register_compile_factors, rms_norm_enabled


@pytest.mark.parametrize("master,setting,expected", [
    ("1", "0", False), ("1", "1", True), ("0", "1", False), ("0", "0", False),
])
def test_mhc_tilelang_switch_is_registered_and_master_gated(monkeypatch, master, setting, expected):
    name = "VLLM_HCU_USE_AITER_TILELANG_MHC"
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setenv(name, setting)
    envs = SimpleNamespace(environment_variables={}, compile_factors=lambda: {})
    register_compile_factors(envs)
    register_compile_factors(envs)
    assert envs.environment_variables[name]() is expected


@pytest.mark.parametrize('raw,expected', [(None, True), ('1', True), ('yes', True),
                                         ('0', False), (' OFF ', False), ('false', False)])
def test_master_worker_and_prefill_policy(monkeypatch, raw, expected):
    from hcu_vllm_das import environment

    name = 'VLLM_HCU_USE_CUSTOM_OPS'
    if raw is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, raw)
    monkeypatch.setenv('VLLM_HCU_FLASH_PREFILL_GATHER', '1')
    envs = SimpleNamespace(environment_variables={}, compile_factors=lambda: {})
    register_compile_factors(envs)
    assert envs.environment_variables[name]() is expected
    assert environment.prefill_gather_enabled() is expected
    assert environment.custom_ops_enabled() is (expected and raw is not None)


def test_compile_factor_registration_preserves_other_owners():
    other = lambda: "untouched"
    envs = SimpleNamespace(
        environment_variables={"OTHER": other}, compile_factors=lambda: {}
    )
    register_compile_factors(envs)
    register_compile_factors(envs)
    assert envs.environment_variables["OTHER"] is other
    assert (
        envs.environment_variables["VLLM_HCU_DAS_RMS_NORM_ENABLED"]
        is rms_norm_enabled
    )
    envs.environment_variables["VLLM_HCU_DAS_RMS_NORM_ENABLED"] = other
    with pytest.raises(RuntimeError, match="another owner"):
        register_compile_factors(envs)


@pytest.mark.parametrize(
    "envs", [SimpleNamespace(), SimpleNamespace(environment_variables={})]
)
def test_missing_compile_registry_fails_explicitly(envs):
    with pytest.raises(RuntimeError, match="compile-factor registry"):
        register_compile_factors(envs)


@pytest.mark.parametrize(
    "switch,factor",
    [
        ("VLLM_HCU_USE_CUSTOM_RMS_NORM", "VLLM_HCU_DAS_RMS_NORM_ENABLED"),
        ("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "VLLM_HCU_DAS_GEMMA_RMS_NORM_ENABLED"),
        ("VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED", "VLLM_HCU_DAS_RMS_NORM_GATED_ENABLED"),
        ("VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D", "VLLM_HCU_DAS_CAUSAL_CONV1D_ENABLED"),
    ],
)
def test_child_switch_passes_strict_validation_and_tracks_master(
    monkeypatch, switch, factor,
):
    from vllm import envs
    from vllm.platforms.interface import Platform

    registry = envs.environment_variables.copy()
    monkeypatch.setattr(envs, "environment_variables", registry)
    register_compile_factors(envs)
    # Isolate validation from test-runner variables such as VLLM_TARGET_ROOT.
    settings = {switch: "yes", "VLLM_HCU_USE_CUSTOM_OPS": "0"}
    monkeypatch.setattr(os, "environ", settings)
    Platform.validate_environ(hard_fail=True)
    assert registry[switch] is registry[factor]
    assert registry[switch]() is False
    settings["VLLM_HCU_USE_CUSTOM_OPS"] = "1"
    assert registry[switch]() is True
    settings[switch] = "off"
    assert registry[switch]() is False
    settings["VLLM_HCU_UNKNOWN_TEST_SWITCH"] = "1"
    with pytest.raises(ValueError, match="VLLM_HCU_UNKNOWN_TEST_SWITCH"):
        Platform.validate_environ(hard_fail=True)


@pytest.mark.parametrize("stage", ["PREFILL", "DECODE"])
def test_gdn_backend_passes_strict_validation_and_tracks_master(monkeypatch, stage):
    from vllm import envs
    from vllm.platforms.interface import Platform

    switch = f"VLLM_HCU_GDN_{stage}_BACKEND"
    registry = envs.environment_variables.copy()
    monkeypatch.setattr(envs, "environment_variables", registry)
    register_compile_factors(envs)
    settings = {switch: " HCU-AITER ", "VLLM_HCU_USE_CUSTOM_OPS": "0"}
    monkeypatch.setattr(os, "environ", settings)
    Platform.validate_environ(hard_fail=True)
    assert registry[switch]() == "triton"
    settings["VLLM_HCU_USE_CUSTOM_OPS"] = "1"
    assert registry[switch]() == "hcu-aiter"
    settings[switch] = " TRITON "
    assert registry[switch]() == "triton"
    settings[switch] = "unknown"
    with pytest.raises(ValueError, match=switch):
        registry[switch]()


def test_actual_vllm_aot_hash_tracks_effective_policy():
    # Exercise the target's actual AOT cache-key function, not a copy of it.
    target = Path(os.environ["VLLM_TARGET_ROOT"]).resolve()
    code = f"""
import os, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, {os.fspath(target)!r})
sys.path.insert(0, {os.fspath(PLUGIN_SOURCE_ROOT)!r})
from hcu_vllm_das.environment import register_compile_factors
import vllm
assert Path(vllm.__file__).resolve().is_relative_to({os.fspath(target)!r}), vllm.__file__
import vllm.envs as envs
from vllm.compilation.caching import aot_compile_hash_factors
register_compile_factors(envs)
config = SimpleNamespace(compile_factors=lambda: dict(model="unchanged-model-config"))
hashes = {{}}
for master, child in [('0','0'), ('0','1'), ('1','0'), ('1','1'), ('true','yes'), ('no','off'), (' 0 ','0'), (' yes ','off')]:
    os.environ['VLLM_HCU_USE_CUSTOM_OPS'] = master
    os.environ['VLLM_HCU_USE_CUSTOM_RMS_NORM'] = child
    hashes[(master, child)] = aot_compile_hash_factors(config)
assert hashes[('0','0')] == hashes[('0','1')]
assert hashes[('0','0')] != hashes[('1','0')]
assert hashes[('1','0')] != hashes[('1','1')]
assert hashes[('1','1')] == hashes[('true','yes')]
assert hashes[('0','0')] != hashes[('1','1')]
assert hashes[('no','off')] == hashes[(' 0 ','0')] == hashes[('0','0')]
assert hashes[(' yes ','off')] == hashes[('1','0')]
assert hashes[('0','0')][1] == hashes[('1','1')][1]
assert envs.compile_factors()['VLLM_HCU_DAS_RMS_NORM_ENABLED'] is False
assert envs.compile_factors()['VLLM_HCU_DAS_FP8_FUSIONS_ENABLED'] is True
route_factor = 'VLLM_HCU_DAS_GDN_MODEL_ROUTING'
assert envs.compile_factors()[route_factor] == 'qwen-gdn-model-v5|core-fused-mtp=0'
current_route_hash = aot_compile_hash_factors(config)
getter = envs.environment_variables.pop(route_factor)
assert aot_compile_hash_factors(config) != current_route_hash
envs.environment_variables[route_factor] = getter

for name in ['VLLM_HCU_USE_CUSTOM_OPS', 'VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM',
             'VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D']:
    os.environ.pop(name, None)
default_hash = aot_compile_hash_factors(config)
for name in ['VLLM_HCU_USE_CUSTOM_OPS', 'VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM',
             'VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D']:
    os.environ[name] = '1'
assert aot_compile_hash_factors(config) == default_hash
for name in ['VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM', 'VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D']:
    os.environ[name] = '0'
    assert aot_compile_hash_factors(config) != default_hash
    os.environ[name] = '1'
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("value,expected", [(None, True), ("1", True), (" YES ", True),
    ("true", True), ("on", True), ("0", False), ("NO", False), (" off ", False)])
def test_normal_compile_factor_tracks_fusion_policy(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    else:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", value)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "0")
    envs = SimpleNamespace(environment_variables={}, compile_factors=lambda: {})
    register_compile_factors(envs)
    assert envs.environment_variables["VLLM_HCU_DAS_FP8_FUSIONS_ENABLED"]() is expected
    assert envs.environment_variables["VLLM_HCU_DAS_RMS_NORM_ENABLED"]() is False


@pytest.mark.parametrize("factor", ["VLLM_HCU_DAS_RMS_NORM_ENABLED",
                                  "VLLM_HCU_DAS_GDN_MODEL_ROUTING",
                                  "VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED",
                                  "VLLM_HCU_DAS_FP8_FUSIONS_ENABLED"])
def test_compile_factor_conflict_does_not_publish_partial_state(factor):
    other = lambda: False
    registry = {factor: other}
    envs = SimpleNamespace(environment_variables=registry, compile_factors=lambda: {})
    with pytest.raises(RuntimeError, match="another owner"):
        register_compile_factors(envs)
    assert registry == {factor: other}


@pytest.mark.parametrize("child,getter_name,factor", (
    ("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "gemma_rms_norm_enabled",
     "VLLM_HCU_DAS_GEMMA_RMS_NORM_ENABLED"),
    ("VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D", "causal_conv1d_enabled",
     "VLLM_HCU_DAS_CAUSAL_CONV1D_ENABLED"),
))
@pytest.mark.parametrize("master,value,expected", (
    (None, None, True), ("1", None, True), (None, "1", True),
    ("0", None, False), ("0", "1", False), (None, "0", False),
    ("1", "0", False), (" off ", "yes", False), (None, " NO ", False),
))
def test_qwen35_defaults_and_explicit_rollback_match_compile_policy(
    monkeypatch, child, getter_name, factor, master, value, expected,
):
    from hcu_vllm_das import environment

    for name, setting in (("VLLM_HCU_USE_CUSTOM_OPS", master), (child, value)):
        if setting is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, setting)
    registry = SimpleNamespace(environment_variables={}, compile_factors=lambda: {})
    register_compile_factors(registry)
    assert getattr(environment, getter_name)() is expected
    assert registry.environment_variables[factor]() is expected


def test_qwen35_defaults_leave_legacy_opt_in_policy_unchanged(monkeypatch):
    from hcu_vllm_das import environment

    for name in ("VLLM_HCU_USE_CUSTOM_OPS", "VLLM_HCU_USE_CUSTOM_RMS_NORM",
                 "VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM",
                 "VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D"):
        monkeypatch.delenv(name, raising=False)
    assert environment.gemma_rms_norm_enabled()
    assert environment.causal_conv1d_enabled()
    assert environment.fp8_fusions_enabled()
    assert not environment.custom_ops_enabled()
    assert not environment.rms_norm_enabled()


@pytest.mark.parametrize("master,backend,allowed", [
    (None, None, False), ("1", "hcu-aiter", False),
    (" true ", " HCU-AITER ", False), ("yes", "hcu-boltops", False),
    (None, "triton", True), ("on", " TRITON ", True),
    ("0", "hcu-aiter", True), (" off ", "hcu-boltops", True),
    ("no", None, True), ("false", "ignored-under-master-off", True),
])
def test_model_compile_identity_uses_effective_fusion_policy(monkeypatch, master, backend, allowed):
    from hcu_vllm_das.environment import (
        gdn_core_fused_mtp_allowed, gdn_model_routing_compile_identity,
    )
    for key, value in (("VLLM_HCU_USE_CUSTOM_OPS", master),
                       ("VLLM_HCU_GDN_DECODE_BACKEND", backend)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    assert gdn_core_fused_mtp_allowed() is allowed
    assert gdn_model_routing_compile_identity() == (
        f"qwen-gdn-model-v5|core-fused-mtp={int(allowed)}"
    )
