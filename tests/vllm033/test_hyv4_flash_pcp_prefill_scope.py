# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch contracts; sparse attention numerics need separate GPU proof."""

import ast
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest


SOURCE = (Path(__file__).resolve().parents[2]
          / "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash")
SPEC = importlib.util.spec_from_file_location("pcp_prefill_scope_policy", SOURCE / "pcp_runtime.py")
policy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(policy)
FLAG = "HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_PREFILL"
SCOPE = "HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_SCOPE"


@pytest.fixture
def builders(monkeypatch):
    """Execute actual builder constructors without loading Torch or an HCU."""
    package = "_pcp_prefill_scope_test"
    parent = ModuleType(package)
    parent.__path__ = []
    monkeypatch.setitem(sys.modules, package, parent)
    monkeypatch.setitem(sys.modules, package + ".pcp_runtime", policy)
    monkeypatch.setenv("HCU_HY4_FLASH_EXPERIMENTAL_PCP", "1")
    monkeypatch.delenv("VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP", raising=False)
    worker_checks = []
    monkeypatch.setattr(policy, "require_worker", lambda device: worker_checks.append(device))

    class CoreBuilder:
        def __init__(self, _spec, _layers, config, _device):
            self.fp8_use_mixed_batch = True
            self.use_hisparse = False

    namespace = {
        "__package__": package, "os": os,
        "FlashMLASparseMetadataBuilder": CoreBuilder, "_SparseMetadata": object,
        "is_hcu_platform": lambda: True, "fp8_fusions_enabled": lambda: False,
        "logger": NS(info_once=lambda *args: None),
        "AttentionCGSupport": NS(UNIFORM_BATCH=object()),
        "get_flashmla_ops": lambda: None,
    }
    selected = {
        "sparse_backend.py": {"CompactPrefillMetadataBuilder"},
        "swa.py": {"FlashSparseMetadataBuilder", "FlashSWAMetadataBuilder"},
    }
    for filename, names in selected.items():
        nodes = [node for node in ast.parse((SOURCE / filename).read_text()).body
                 if isinstance(node, ast.ClassDef) and node.name in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE / filename), "exec"),
             namespace)
    config = NS(additional_config={"hy4_flash_pcp": True}, speculative_config=None,
                scheduler_config=NS(max_num_seqs=64),
                cache_config=NS(cache_dtype="fp8_ds_mla"),
                parallel_config=NS(decode_context_parallel_size=1))
    return namespace, config, worker_checks


@pytest.mark.parametrize("scope,expected", [
    ("all", (True, True)), ("swa", (False, True)), ("dsa", (True, False)),
])
def test_scope_selects_actual_dsa_and_window_metadata(builders, monkeypatch, scope, expected):
    namespace, config, checks = builders
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(SCOPE, scope)
    for name, selected in zip(("FlashSparseMetadataBuilder", "FlashSWAMetadataBuilder"), expected):
        builder = namespace[name](None, [], config, "cpu-test")
        assert builder._hcu_pcp_bf16_prefill is selected
        assert builder.fp8_use_mixed_batch is not selected
    assert len(checks) == sum(expected)
    # Graph memory profiling may temporarily raise max_num_seqs above live 16.
    assert config.scheduler_config.max_num_seqs == 64


def test_default_keeps_original_all_layer_experiment(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.delenv(SCOPE, raising=False)
    assert policy.bf16_prefill_requested(window_owned=False)
    assert policy.bf16_prefill_requested(window_owned=True)


@pytest.mark.parametrize("flag", [None, "0"])
def test_scope_alone_cannot_enable_experiment(builders, monkeypatch, flag):
    namespace, config, checks = builders
    monkeypatch.delenv(FLAG, raising=False)
    if flag is not None:
        monkeypatch.setenv(FLAG, flag)
    monkeypatch.setenv(SCOPE, "swa")
    for name in ("FlashSparseMetadataBuilder", "FlashSWAMetadataBuilder"):
        builder = namespace[name](None, [], config, "cpu-test")
        assert not builder._hcu_pcp_bf16_prefill
        assert builder.fp8_use_mixed_batch
    assert not checks


def test_unknown_scope_fails_instead_of_enabling_both(builders, monkeypatch):
    namespace, config, _checks = builders
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(SCOPE, "saw")
    with pytest.raises(ValueError, match="scope"):
        namespace["FlashSWAMetadataBuilder"](None, [], config, "cpu-test")


@pytest.mark.parametrize("invalid", ["pcp_opt_in", "cache_dtype", "dcp"])
def test_window_scope_retains_device_and_cache_admission(builders, monkeypatch, invalid):
    namespace, config, _checks = builders
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(SCOPE, "swa")
    if invalid == "pcp_opt_in":
        config.additional_config.clear()
    elif invalid == "cache_dtype":
        config.cache_config.cache_dtype = "auto"
    else:
        config.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="requires the admitted"):
        namespace["FlashSWAMetadataBuilder"](None, [], config, "cpu-test")
