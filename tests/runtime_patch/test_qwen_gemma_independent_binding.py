from types import ModuleType

import pytest

from vllm_hcu.patch.worker.op_opt import patch_qwen_gemma_binding as patch


def enable(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.setenv('VLLM_HCU_GEMMA_NORM_QUANT', '1')
    monkeypatch.setenv('VLLM_HCU_GEMMA_NORM_QUANT_COMPILE', '1')
    monkeypatch.setenv('VLLM_HCU_USE_FUSED_RMS_QUANT', '1')


def test_binding_runs_after_construction_once_and_preserves_arguments(monkeypatch):
    from vllm_hcu.ops import gemma_norm_quant
    enable(monkeypatch)
    monkeypatch.setattr(gemma_norm_quant, 'ENABLED', True)
    monkeypatch.setattr(gemma_norm_quant, 'COMPILED_ENABLED', True)
    events = []
    class Model:
        def __init__(self, value, *, prefix):
            self.value, self.prefix = value, prefix
            events.append('constructed')
    def bind(model):
        assert events[-1] == 'constructed'
        assert (model.value, model.prefix) == (123, 'test')
        events.append('bound')
    monkeypatch.setattr(gemma_norm_quant, 'bind_model', bind)
    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen3_5MoeForConditionalGeneration = Model
    assert patch.apply_to_module(module)
    assert not patch.apply_to_module(module)
    Model(123, prefix='test')
    assert events == ['constructed', 'bound']


@pytest.mark.parametrize('disabled', ['VLLM_HCU_GEMMA_NORM_QUANT', 'VLLM_HCU_GEMMA_NORM_QUANT_COMPILE', 'VLLM_HCU_USE_CUSTOM_OPS'])
def test_disabled_binding_does_not_change_model(monkeypatch, disabled):
    enable(monkeypatch)
    monkeypatch.setenv(disabled, '0')
    assert not patch.apply_to_module(ModuleType(patch.TARGET_MODULE))


def test_wrong_module_fails_before_binding(monkeypatch):
    enable(monkeypatch)
    with pytest.raises(RuntimeError):
        patch.apply_to_module(ModuleType('different.model'))
