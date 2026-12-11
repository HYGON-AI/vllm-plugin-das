"""Real Core selector/storage checks with the GPU provider excluded."""

from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash import megamoe_w4a8 as flash
from hcu_vllm_das.models.hy_v4_flash import megamoe_runtime as runtime
from test_hyv4_flash_aiter_w4a8_selector import source


def test_flash_ct_selector_preserves_dense_and_selects_only_routed_experts(monkeypatch):
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    original = source()
    selected = flash.FlashMegaMoEConfig.for_moe(original)
    config = object()
    selected._runtime_config = config
    layer = object.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = NS(num_logical_experts=512)
    layer.ckpt_gate_proj_name = 'gate_proj'
    layer.ckpt_up_proj_name = 'up_proj'
    layer.ckpt_down_proj_name = 'down_proj'
    calls = []
    result = object()

    def construct(*args):
        calls.append(args)
        return result

    monkeypatch.setattr(flash, 'FlashMegaMoEMethod', construct)
    assert selected.get_quant_method(layer, 'model.layers.2.mlp.experts') is result
    assert calls[0][2:] == (layer.moe_config, 'model.layers.2.mlp.experts', config)
    assert selected.config == original.config
    assert selected.target_scheme_map == original.target_scheme_map
    assert selected is not original


def test_piecewise_consumer_gets_stable_storage_with_fresh_values(monkeypatch):
    method = object.__new__(flash.FlashMegaMoEMethod)
    method._graph_output_capacity = 4
    method._graph_output = torch.empty((4, 8), dtype=torch.bfloat16)
    calls = []

    def apply(self, layer, x, weights, ids, shared, shared_input):
        calls.append(x.shape[0])
        return torch.full_like(x, len(calls))

    monkeypatch.setattr(flash.HcuDSV41W4A8MegaMoEMethod, 'apply', apply)
    pointer = method._graph_output.data_ptr()
    for rows in (4, 1, 0, 4):
        x = torch.zeros((rows, 8), dtype=torch.bfloat16)
        result = method.apply(None, x, None, None, None, None)
        assert result.shape == x.shape
        assert result.untyped_storage().data_ptr() == method._graph_output.untyped_storage().data_ptr()
        assert torch.all(result == len(calls))
        assert method._graph_output.data_ptr() == pointer
    result = method.apply(None, torch.zeros((5, 8)), None, None, None, None)
    assert result.shape == (5, 8) and result.data_ptr() != pointer
    before = list(calls)
    with pytest.raises(ValueError, match='shared experts'):
        method.apply(None, torch.zeros((1, 8)), None, None, object(), None)
    assert calls == before


def test_missing_graph_storage_cannot_return_dynamic_address(monkeypatch):
    method = object.__new__(flash.FlashMegaMoEMethod)
    method._graph_output_capacity = 4
    method._graph_output = None
    monkeypatch.setattr(flash.HcuDSV41W4A8MegaMoEMethod, 'apply', lambda *args: torch.zeros((1, 8)))
    with pytest.raises(RuntimeError, match='storage is not ready'):
        method.apply(None, torch.zeros((1, 8)), None, None, None, None)


def test_old_shape_specialized_provider_is_rejected_before_import(monkeypatch):
    from importlib import metadata

    monkeypatch.setattr(metadata, 'version', lambda name: '2.1.0+dtk2610.torch2130.2612041616.g6640a7')
    with pytest.raises(RuntimeError, match='generic W4A8'):
        runtime.validate_provider()


@pytest.mark.parametrize('name,value', [
    ('W4A8_BM', '16'), ('W4A8_L1_LAYOUT', 'plain'),
    ('W4A8_L1_NGROUP', '4'), ('W4A8_HANG_FIX', '1'),
    ('DG_MEGA_PEER_MEMORY', 'fabric'), ('DG_SF_DIV16_OFF', '1'),
])
def test_incompatible_native_layout_overrides_are_rejected(monkeypatch, name, value):
    from importlib import metadata
    from hcu_vllm_das.moe import dsv41_w4a8_megamoe as common

    monkeypatch.setattr(metadata, 'version', lambda package: runtime.VERSION)
    calls = []
    monkeypatch.setattr(common, 'native_w4a8_provider', lambda: calls.append(True))
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        runtime.validate_provider()
    assert not calls
