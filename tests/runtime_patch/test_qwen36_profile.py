# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Portable tests for the opt-in Qwen3.6 profile and serving entry point."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "qwen36_profile", ROOT / "vllm_hcu" / "qwen36_profile.py"
)
profile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # Restore even keys that the entry point adds directly to os.environ.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for key in (*profile._DEFAULTS, profile.PROFILE, "HIP_VISIBLE_DEVICES",
                "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "OMP_NUM_THREADS"):
        os.environ.pop(key, None)


@pytest.mark.parametrize("switch", [None, "0", "false", "invalid"])
def test_disabled(monkeypatch, switch):
    if switch is not None:
        monkeypatch.setenv(profile.PROFILE, switch)
    monkeypatch.setenv("VLLM_HCU_VISION_FLAT_PROJ", "1")
    before = dict(os.environ)
    profile.apply_qwen36_profile()
    assert dict(os.environ) == before


def test_import_enables_profile_in_clean_process():
    env = dict(os.environ, VLLM_HCU_QWEN36_PERF_OPT="True")
    subprocess.run(
        [sys.executable, "-c", """
import os
import vllm_hcu
from vllm_hcu.qwen36_profile import _DEFAULTS
assert len(_DEFAULTS) == 30
assert all(os.environ[k] == v for k, v in _DEFAULTS.items())
assert os.environ['VLLM_HCU_QWEN_PREFIX_PAGE'] == '1216'
assert os.environ['VLLM_HCU_GDN_PREFILL_CONV'] == '0'
assert 'HIP_VISIBLE_DEVICES' not in os.environ
assert 'OMP_NUM_THREADS' not in os.environ
"""],
        cwd=ROOT,
        env=env,
        check=True,
    )


def test_explicit_overrides(monkeypatch):
    monkeypatch.setenv(profile.PROFILE, "1")
    monkeypatch.setenv("VLLM_HCU_FLASH_ATTN_D256_NATIVE_PA", "0")
    monkeypatch.setenv("VLLM_HCU_MIXED_PACK_BUDGET", "8192")
    profile.apply_qwen36_profile()
    before = dict(os.environ)
    profile.apply_qwen36_profile()
    assert dict(os.environ) == before
    assert os.environ["VLLM_HCU_FLASH_ATTN_D256_NATIVE_PA"] == "0"
    assert os.environ["VLLM_HCU_MIXED_PACK_BUDGET"] == "8192"
    assert os.environ["VLLM_HCU_MIXED_LIMIT_BLOCKS"] == "18"


def launch(monkeypatch, *args):
    argv = []
    monkeypatch.setattr(sys, "argv", ["vllm-hcu-qwen36", "/a model", *args])
    monkeypatch.setattr(os, "execv", lambda _, cmd: argv.extend(cmd))
    profile.main()
    return argv


def test_shortcut(monkeypatch):
    cmd = launch(monkeypatch)
    assert cmd[:5] == [sys.executable, "-m", "vllm.entrypoints.cli.main",
                       "serve", "/a model"]
    assert cmd[cmd.index("--port") + 1] == "17110"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--num-gpu-blocks-override") + 1] == "1052"
    assert "--trust-remote-code" not in cmd
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert os.environ["HIP_VISIBLE_DEVICES"] == "0"
    assert os.environ[profile.PROFILE] == "1"
    assert all(os.environ[k] == v for k, v in profile._DEFAULTS.items())


def test_shortcut_overrides(monkeypatch):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    cmd = launch(monkeypatch, "--port", "17111", "--trust-remote-code")
    assert cmd[cmd.index("--port") + 1] == "17111"
    assert "--trust-remote-code" in cmd
    assert "HIP_VISIBLE_DEVICES" not in os.environ
    assert os.environ["OMP_NUM_THREADS"] == "8"
    assert os.environ["VLLM_HCU_QWEN_PREFIX_PAGE"] == "1216"


@pytest.mark.parametrize("key,value", [(profile.PROFILE, "0"),
                                       ("VLLM_HCU_QWEN_PREFIX_PAGE", "1088")])
def test_incompatible_recipe(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(SystemExit) as exc:
        launch(monkeypatch)
    assert exc.value.code == 2


def test_invalid_port(monkeypatch):
    with pytest.raises(SystemExit) as exc:
        launch(monkeypatch, "--port", "65536")
    assert exc.value.code == 2
