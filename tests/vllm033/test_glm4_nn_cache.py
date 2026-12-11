"""Bind GLM4 layout policy to the real Core AOT cache factors."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hcu_adapter import model_load
from hcu_adapter.extensions import ExtensionContext
from hcu_vllm_das import glm4_nn
from vllm import envs
from vllm.compilation.caching import aot_compile_hash_factors


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.setattr(model_load, "_callbacks", model_load._Callbacks())
    monkeypatch.setattr(glm4_nn, "_active", False)
    monkeypatch.setattr(glm4_nn, "_compile_publication", None, raising=False)
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    envs.environment_variables.pop("VLLM_HCU_GLM4_NN_POLICY", None)
    monkeypatch.setenv("HCU_DISABLE_OPS", "")
    return ExtensionContext("0.0.1", "0.33.0")


@pytest.mark.parametrize("disabled", [False, True])
def test_activation_publishes_effective_policy_even_when_disabled(policy, monkeypatch, disabled):
    monkeypatch.setenv("HCU_DISABLE_OPS", "glm4_linear_nn" if disabled else "unrelated")
    glm4_nn.activate(policy)
    factors = envs.compile_factors()
    assert "VLLM_HCU_GLM4_NN_POLICY" in factors
    assert factors["VLLM_HCU_GLM4_NN_POLICY"] == glm4_nn.identity()
    assert len(model_load._callbacks.callbacks) == (0 if disabled else 1)
    glm4_nn.activate(policy)
    glm4_nn.check_health()


def test_source_identity_changes_official_aot_key(policy, monkeypatch):
    glm4_nn.activate(policy)
    config = SimpleNamespace(compute_hash=lambda: "fixed-model-config")
    before = aot_compile_hash_factors(config)
    source = Path(glm4_nn.__file__)
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: original(path) + (
        b"\nsource-identity-probe" if path == source else b""
    ))
    assert aot_compile_hash_factors(config) != before
    with pytest.raises(RuntimeError, match="policy|owner"):
        glm4_nn.check_health()


def test_compile_factor_ownership_and_live_switch_drift_are_rejected(policy, monkeypatch):
    glm4_nn.activate(policy)
    getter = envs.environment_variables[glm4_nn.FACTOR]
    envs.environment_variables[glm4_nn.FACTOR] = lambda: getter()
    with pytest.raises(RuntimeError, match="owner"):
        glm4_nn.check_health()
    envs.environment_variables[glm4_nn.FACTOR] = getter
    monkeypatch.setenv("HCU_DISABLE_OPS", "glm4_linear_nn")
    with pytest.raises(RuntimeError, match="policy|owner"):
        glm4_nn.check_health()


def test_foreign_compile_factor_is_not_overwritten(policy):
    getter = lambda: "foreign"
    envs.environment_variables["VLLM_HCU_GLM4_NN_POLICY"] = getter
    with pytest.raises(RuntimeError, match="foreign"):
        glm4_nn.activate(policy)
    assert envs.environment_variables["VLLM_HCU_GLM4_NN_POLICY"] is getter
    assert not model_load._callbacks.callbacks


@pytest.mark.parametrize("states", [(False, True, False), (True, False, True)])
def test_fresh_process_switches_isolate_shared_aot_cache(tmp_path, states):
    repository = Path(__file__).resolve().parents[2]
    script = '''
import json
from types import SimpleNamespace
import vllm.platforms
from vllm.platforms.interface import UnspecifiedPlatform
vllm.platforms.current_platform = UnspecifiedPlatform()
from hcu_adapter.extensions import ExtensionContext
from hcu_adapter import model_load
from hcu_vllm_das import glm4_nn
from vllm.compilation.caching import aot_compile_hash_factors
glm4_nn.activate(ExtensionContext("0.0.1", "0.33.0"))
key = aot_compile_hash_factors(SimpleNamespace(compute_hash=lambda: "fixed-model"))
print("GLM4_AOT=" + json.dumps([key, len(model_load._callbacks.callbacks)]))
'''
    records = []
    for disabled in states:
        environment = dict(os.environ, HCU_DISABLE_OPS="glm4_linear_nn" if disabled else "",
                           VLLM_CACHE_ROOT=str(tmp_path), VLLM_USE_MEGA_AOT_ARTIFACT="0",
                           HCU_ADAPTER_HOST="none", VLLM_PLUGINS="__disabled__",
                           HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
        environment["PYTHONPATH"] = os.pathsep.join((
            str(repository / "adapter_extension/src"), str(repository),
            environment.get("PYTHONPATH", ""),
        ))
        result = subprocess.run([sys.executable, "-c", script], env=environment,
                                capture_output=True, text=True, timeout=120, check=True)
        record = json.loads(next(line.removeprefix("GLM4_AOT=")
                                 for line in result.stdout.splitlines() if line.startswith("GLM4_AOT=")))
        records.append(record)
        assert record[1] == (0 if disabled else 1)
    assert records[0][0] != records[1][0]
    assert records[0][0] == records[2][0]
