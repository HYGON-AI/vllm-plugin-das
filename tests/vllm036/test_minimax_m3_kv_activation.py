# SPDX-License-Identifier: Apache-2.0
"""The optional MiniMax hooks must leave Core untouched during rollback."""
from types import SimpleNamespace
from unittest.mock import Mock
import sys

from hcu_vllm_das.models import minimax_m3_kv


def test_switch_checked_at_registration_and_delayed_import(monkeypatch):
    register = Mock()
    infra = SimpleNamespace(post_import=SimpleNamespace(on_module_loaded=register))
    monkeypatch.setitem(sys.modules, "hcu_adapter.infra", infra)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    minimax_m3_kv.install()
    register.assert_not_called()

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    minimax_m3_kv.install()
    register.assert_called_once_with("vllm.models.minimax_m3.amd.model", minimax_m3_kv._bind)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    # No module resolution or class replacement on the delayed callback.
    register.call_args.args[1](None)
