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
config = SimpleNamespace(compute_hash=lambda: 'unchanged-model-config')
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
assert envs.compile_factors()[route_factor] == 'qwen-gdn-model-v3|core-fused-mtp=0'
current_route_hash = aot_compile_hash_factors(config)
getter = envs.environment_variables.pop(route_factor)
assert aot_compile_hash_factors(config) != current_route_hash
envs.environment_variables[route_factor] = getter

# Both vendor entries missing: leaves are equal, but model graphs are not.
sys.path.insert(0, {os.fspath(PLUGIN_SOURCE_ROOT.parents[1])!r})
from tests.vllm033 import test_gdn_decode as contracts
from hcu_vllm_das import gdn_decode
def missing(name):
    raise ModuleNotFoundError(name=name)
os.environ['VLLM_HCU_USE_CUSTOM_OPS'] = '1'
os.environ['VLLM_HCU_GDN_DECODE_BACKEND'] = 'hcu-aiter'
_, modules = contracts._make_fake_core([])
assert gdn_decode.install(importer=modules.__getitem__,
                          aiter_importer=missing, boltops_importer=missing)
fallback_factors = envs.compile_factors()
fallback_hash = aot_compile_hash_factors(config)
os.environ['VLLM_HCU_GDN_DECODE_BACKEND'] = 'hcu-boltops'
assert envs.compile_factors() == fallback_factors
assert aot_compile_hash_factors(config) == fallback_hash
os.environ['VLLM_HCU_GDN_DECODE_BACKEND'] = 'triton'
core_factors = envs.compile_factors()
assert {{k for k in core_factors if core_factors[k] != fallback_factors[k]}} == {{route_factor}}
assert aot_compile_hash_factors(config) != fallback_hash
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


def test_actual_vllm_aot_policy_cache_roundtrip(tmp_path):
    import json
    target = Path(os.environ["VLLM_TARGET_ROOT"]).resolve()
    root = PLUGIN_SOURCE_ROOT.parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (root, PLUGIN_SOURCE_ROOT, target))),
               HCU_ADAPTER_HOST="none", VLLM_PLUGINS="__disabled__", VLLM_TARGET_DEVICE="cpu",
               HIP_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1")

    def run(backend, legacy):
        result = subprocess.run([sys.executable, "-m", "tests.vllm033.gdn_aot_policy_probe",
                                 str(tmp_path / legacy), backend, legacy],
                                env=env, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        records = [line.split("=", 1)[1] for line in result.stdout.splitlines()
                   if line.startswith("GDN_AOT_RESULT=")]
        assert len(records) == 1, result.stdout
        record = json.loads(records[0])
        assert not record["cuda_initialized"]
        return record

    # Negative witness: old identity loads the wrong branch with guards disabled.
    old_hcu, old_core = run("hcu-aiter", "legacy"), run("triton", "legacy")
    assert not old_hcu["hit"] and old_hcu["correct"]
    assert old_core["hit"] and not old_core["correct"]
    assert old_hcu["key"] == old_core["key"]
    # Fixed identity separates policies while equivalent provider fallbacks reuse.
    hcu, core = run("hcu-aiter", "fixed"), run("triton", "fixed")
    bolt, core_reload = run("hcu-boltops", "fixed"), run("triton", "fixed")
    assert not hcu["hit"] and not core["hit"] and hcu["key"] != core["key"]
    assert bolt["hit"] and bolt["key"] == hcu["key"]
    assert core_reload["hit"] and core_reload["key"] == core["key"]
    assert all(r["correct"] for r in (hcu, core, bolt, core_reload))


@pytest.mark.parametrize("factor", ["VLLM_HCU_DAS_RMS_NORM_ENABLED",
                                  "VLLM_HCU_DAS_GDN_MODEL_ROUTING",
                                  "VLLM_HCU_DAS_FP8_FUSIONS_ENABLED"])
def test_compile_factor_conflict_does_not_publish_partial_state(factor):
    other = lambda: False
    registry = {factor: other}
    envs = SimpleNamespace(environment_variables=registry, compile_factors=lambda: {})
    with pytest.raises(RuntimeError, match="another owner"):
        register_compile_factors(envs)
    assert registry == {factor: other}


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
        f"qwen-gdn-model-v3|core-fused-mtp={int(allowed)}"
    )
