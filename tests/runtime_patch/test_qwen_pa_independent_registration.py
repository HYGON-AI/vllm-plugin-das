from types import ModuleType

import pytest

from vllm_hcu.patch.worker.op_opt import patch_qwen_pa_decode_backend as backend
from vllm_hcu.patch.worker.op_opt import patch_qwen_pa_decode_interface as interface
from vllm_hcu.patch.worker.op_opt import patch_qwen_pa_decode_route as route


@pytest.mark.parametrize('patch,installer', [(backend, 'install_backend'), (interface, 'install_interface'), (route, 'install_standalone_route')])
def test_independent_pa_registration_is_idempotent(monkeypatch, patch, installer):
    from vllm_hcu.ops import qwen_pa_decode
    monkeypatch.setenv('VLLM_HCU_QWEN_PA_DECODE', '1')
    calls = []
    monkeypatch.setattr(qwen_pa_decode, installer, lambda *args: calls.append(args))
    module = ModuleType(patch.TARGET_MODULE)
    assert patch.apply_to_module(module)
    assert not patch.apply_to_module(module)
    assert calls == ([(module,)] if patch in (backend, route) else [()])


@pytest.mark.parametrize('patch', [backend, interface, route])
def test_disabled_pa_registration_keeps_original_module(monkeypatch, patch):
    monkeypatch.setenv('VLLM_HCU_QWEN_PA_DECODE', '0')
    module = ModuleType(patch.TARGET_MODULE)
    before = dict(vars(module))
    assert not patch.apply_to_module(module)
    assert vars(module) == before
