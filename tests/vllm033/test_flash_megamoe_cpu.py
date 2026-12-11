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
    ('W4A8_L1_NGROUP', '4'), ('W4A8_HANG_FIX', '2'),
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


def test_retirement_provider_requires_every_native_entry(monkeypatch):
    from importlib import metadata
    from hcu_vllm_das.moe import dsv41_w4a8_megamoe as common

    monkeypatch.setattr(metadata, 'version', lambda package: runtime.VERSION)
    monkeypatch.setenv('W4A8_HANG_FIX', '1')
    native = NS(**{name: lambda: None for name in runtime.RETIREMENT_SYMBOLS})
    provider = NS(_C=native)
    monkeypatch.setattr(common, 'native_w4a8_provider', lambda: provider)
    assert runtime.validate_provider() is provider
    for name in runtime.RETIREMENT_SYMBOLS:
        with monkeypatch.context() as patch:
            patch.delattr(native, name)
            with pytest.raises(RuntimeError, match=name):
                runtime.validate_provider()


@pytest.mark.parametrize('rows', [8192, 1, 0])
def test_retirement_pairs_each_tile_and_stages_selected_slot(monkeypatch, rows):
    from hcu_vllm_das.moe import dsv41_w4a8_megamoe as common

    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setattr(common, 'is_forward_context_available', lambda: True)
    monkeypatch.setattr(common, 'get_forward_context',
                        lambda: NS(batch_descriptor=NS(num_tokens=8192)))
    events = []
    slots = [NS(rows=None), NS(rows=None)]

    class Retirement:
        epoch = 0
        pending = None

        def begin(self):
            assert self.pending is None, 'A previous launch was not consumed'
            self.pending = self.epoch % 2
            self.epoch += 1
            events.append(('begin', self.pending))
            slots[self.pending].rows = None
            return slots[self.pending]

    retirement = Retirement()

    def stage(target, x, ids, weights):
        assert target is slots[retirement.pending]
        assert torch.equal(ids[:, 0], x[:, 0].long())
        assert torch.equal(weights[:, 0], x[:, 0].float())
        target.rows = x.clone()
        events.append(('stage', retirement.pending, x.shape[0]))

    def launch(output, l1, l2, buffer, **options):
        assert retirement.pending is not None
        slot = retirement.pending
        staged = slots[slot].rows
        assert (staged is None) == (output.shape[0] == 0)
        if staged is not None:
            output.copy_(staged)
        events.append(('launch', slot, output.shape[0]))
        retirement.pending = None

    monkeypatch.setattr(flash, 'stage_ct_w4a8', stage)
    experts = object.__new__(flash.FlashW4A8MegaExperts)
    experts.moe_config = NS(hidden_dim=8, experts_per_token=2)
    experts.quant_config = NS(gemm1_clamp_limit=10.)
    experts.buffer = NS(num_max_tokens_per_rank=1056, _w4a8_hang_fix=retirement)
    experts.l1 = experts.l2 = None
    experts.mega = NS(fp8_mega_moe=launch)
    x = torch.arange(rows, dtype=torch.bfloat16).reshape(rows, 1).expand(rows, 8)
    ids = x[:, :1].long().expand(rows, 2)
    weights = x[:, :1].float().expand(rows, 2)
    output = torch.empty_like(x)
    experts.run(output, x, ids, weights)
    torch.testing.assert_close(output, x)
    assert retirement.epoch == 8 and retirement.pending is None
    assert [(event[1], event[2]) for event in events if event[0] == 'launch'] == [
        (index % 2, max(0, min(1056, rows - index * 1056))) for index in range(8)]


def test_retirement_short_tile_warmup_and_empty_rank_are_paired(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    calls = []
    pending = []

    def begin():
        assert not pending
        pending.append(True)
        calls.append('begin')

    def launch(*args, **kwargs):
        assert pending.pop()
        calls.append('launch')

    tile = object.__new__(flash.FlashW4A8MegaExperts.short_tile_cls)
    tile.buffer = NS(num_max_tokens_per_rank=256, _w4a8_hang_fix=NS(begin=begin))
    tile.moe_config = NS(hidden_dim=8, experts_per_token=2)
    tile.quant_config = NS(gemm1_clamp_limit=10.)
    tile.l1 = tile.l2 = None
    tile.mega = NS(fp8_mega_moe=launch)
    empty = torch.empty((0, 8), dtype=torch.bfloat16)
    tile.launch(empty)
    tile.run(empty, empty, torch.empty((0, 2), dtype=torch.long), torch.empty((0, 2)))
    assert calls == ['begin', 'launch', 'begin', 'launch'] and not pending


def test_unmodified_provider_mode_stages_owner_buffer(monkeypatch):
    calls = []
    tile = object.__new__(flash.FlashW4A8MegaExperts.short_tile_cls)
    tile.buffer = NS(_w4a8_hang_fix=None)
    x, ids, weights = object(), object(), object()
    monkeypatch.setattr(flash, 'stage_ct_w4a8', lambda *args: calls.append(args))
    tile.stage(x, ids, weights)
    assert calls == [(tile.buffer, x, ids, weights)]
