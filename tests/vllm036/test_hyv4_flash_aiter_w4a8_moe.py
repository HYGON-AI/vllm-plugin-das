# SPDX-License-Identifier: Apache-2.0
"""CPU contracts; vendor GPU leaves are doubled, no native accuracy claim."""
from types import SimpleNamespace
import importlib

import pytest
import torch


def provider():
    return importlib.import_module('hcu_vllm_das.models.hy_v4_flash.aiter_w4a8_moe')


def test_all_byte_patterns_preserve_both_signed_nibbles():
    module = provider()
    source = torch.arange(256, dtype=torch.uint8).reshape(1, 1, 256)
    result = module.ct_to_aiter_packed(source)
    decoded_ct = torch.stack([(source & 15).short() - 8, (source >> 4).short() - 8], -1)
    high, low = (result >> 4).short(), (result & 15).short()
    decoded_native = torch.stack([torch.where(high >= 8, high - 16, high), torch.where(low >= 8, low - 16, low)], -1)
    assert torch.equal(decoded_ct, decoded_native)
    assert result.data_ptr() != source.data_ptr()
    assert source.flatten().tolist() == list(range(256))


@pytest.mark.parametrize('value', [torch.zeros(2, dtype=torch.uint8), torch.zeros(1, 2, 8, dtype=torch.int32), torch.zeros(1, 8, 8, dtype=torch.uint8)[:, :, ::2]])
def test_invalid_packed_contract_refused(value):
    with pytest.raises(ValueError):
        provider().ct_to_aiter_packed(value)


def fixture(monkeypatch, *, layout='raw'):
    module = provider()
    calls = []
    method = module.HYV4FlashAiterW4A8Method.__new__(module.HYV4FlashAiterW4A8Method)
    method.moe = SimpleNamespace(tp_size=4, moe_backend='aiter', max_num_tokens=64,
                                 experts_per_token=2, moe_parallel_config=SimpleNamespace(use_ep=False))
    method.hidden = method.intermediate = 8
    method._weights_processed = False
    method._graph_admitted = True
    layer = torch.nn.Module()
    fields = {'w13_weight_packed': torch.zeros(2, 16, 1, dtype=torch.int32),
              'w2_weight_packed': torch.zeros(2, 8, 1, dtype=torch.int32),
              'w13_weight_scale': torch.ones(2, 16, 1, dtype=torch.bfloat16),
              'w2_weight_scale': torch.ones(2, 8, 1, dtype=torch.bfloat16),
              'w13_weight_shape': torch.tensor([[32, 8], [32, 8]]),
              'w2_weight_shape': torch.tensor([[8, 32], [8, 32]])}
    for name, value in fields.items():
        setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
    layer.swiglu_limit = 10.
    layer.apply_router_weight_on_input = False
    qt = SimpleNamespace(per_Token='token')
    def config(*args, **kwargs):
        calls.append(('config', args, kwargs))
        return True, SimpleNamespace(solution_type='moe_c', quant_type='w4a8', config={},
                                     dtype=torch.bfloat16, need_shuffle=True,
                                     need_shuffle_scale=False)
    def prepare(w1, w2, moe_config=None, **kwargs):
        calls.append(('prepare', (w1, w2), kwargs))
        if moe_config is not None:
            assert w1.dtype == w2.dtype == torch.int8
            return w1, w2
        return w1, w2, SimpleNamespace(layout=layout, w1_scale=kwargs['w1_scale'], w2_scale=kwargs['w2_scale'])
    def execute(*args, **kwargs):
        # The native sorter stores one slot per (expert, token). This leaf
        # checks its real contract independently of the caller's algorithm.
        ordered = args[4].sort(1).values
        assert bool((ordered[:, 1:] != ordered[:, :-1]).all()), 'native sorter requires unique expert IDs in each row'
        calls.append(('execute', args, kwargs))
        return torch.zeros_like(args[0])
    vendor = SimpleNamespace(config=config, prepare=prepare, execute=execute,
                             quant_type=qt.per_Token, w4a8='w4a8', moe_c='moe_c')
    monkeypatch.setattr(module, '_vendor_api', lambda: vendor)
    monkeypatch.setattr(module, '_raw_offload_vendor_api', lambda: vendor)
    monkeypatch.setattr(module, '_device_supported', lambda value: True)
    # The CPU fixture models a qualified TP4 worker. Keep the actual paired
    # admission function active; only its external device-properties query
    # is doubled, just like the native numerical leaf in this fixture.
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda device:
                        SimpleNamespace(gcnArchName='gfx938', multi_processor_count=64))
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    return module, method, layer, calls, vendor


def test_native_decision_and_storage_ownership_are_frozen(monkeypatch):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    owners = (layer.w13_weight_packed, layer.w2_weight_packed)
    method.process_weights_after_loading(layer)
    assert [c[0] for c in calls] == ['config', 'config', 'prepare']
    assert calls[0][1][:6] == (1, 2, 16, 8, 8, 2)
    assert 'spec_sol_type' not in calls[0][2]
    assert calls[1][1][0] == 64
    assert 'spec_sol_type' not in calls[1][2]
    assert layer.w13_weight_scale.dtype == layer.w2_weight_scale.dtype == torch.float32
    assert torch.equal(layer.w13_weight_scale, torch.full((2, 16, 1), 1 / 16))
    assert torch.equal(layer.w2_weight_scale, torch.full((2, 8, 1), 1 / 16))
    assert layer.w13_weight_packed is owners[0] and layer.w2_weight_packed is owners[1]
    assert layer.w13_weight_packed.dtype == layer.w2_weight_packed.dtype == torch.int32
    assert layer.w13_weight_packed.shape == (2, 16, 1)
    assert layer.w2_weight_packed.shape == (2, 8, 1)
    assert method._native_weights[0].data_ptr() == layer.w13_weight_packed.data_ptr()
    assert method._native_weights[1].data_ptr() == layer.w2_weight_packed.data_ptr()
    assert method._prepared.layout == 'moe_c_w4a8'
    with pytest.raises(RuntimeError, match='repack|processed'):
        method.process_weights_after_loading(layer)


@pytest.mark.parametrize("limit", [None, 6.5, 10.0])
def test_apply_maps_integer_activation_clipping_and_propagates_vendor_error(monkeypatch, limit):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    method.moe.swiglu_limit = layer.swiglu_limit = limit
    method.process_weights_after_loading(layer)
    x = torch.zeros(1, 8, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1]], dtype=torch.int32)
    weights = torch.ones(1, 2, dtype=torch.float32) / 2
    result = method.apply(layer, x, weights, ids, None, None)
    assert result.shape == x.shape
    assert calls[-1][2]['gemm1_limit'] == limit
    assert calls[-1][2]['moe_config'] is method._config_for_tokens(1)
    assert calls[-1][2]['use_weight_shuffle'] is True
    assert calls[-1][2]['w1_scale'] is layer.w13_weight_scale
    assert calls[-1][2]['output_dtype'] is torch.bfloat16
    assert 'prepared' not in calls[-1][2]
    assert 'swiglu_limit' not in calls[-1][2]
    def fail(*args, **kwargs):
        raise RuntimeError('native launch failed')
    vendor.execute = fail
    with pytest.raises(RuntimeError, match='native launch failed'):
        method.apply(layer, x, weights, ids, None, None)


def test_changed_parameter_storage_cannot_reuse_prepared_graph(monkeypatch):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    method.process_weights_after_loading(layer)
    layer.w13_weight_packed.data = layer.w13_weight_packed.clone()
    with pytest.raises(RuntimeError, match='storage|lifecycle'):
        method.apply(layer, torch.zeros(1, 8, dtype=torch.bfloat16), torch.ones(1, 2), torch.zeros(1, 2, dtype=torch.int32), None, None)


def test_explicit_backend_required_before_postload(monkeypatch):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    method.moe.moe_backend = 'auto'
    with pytest.raises(ValueError, match='aiter'):
        method.process_weights_after_loading(layer)
    assert not calls


def test_vendor_prepare_failure_leaves_method_unusable(monkeypatch):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    def fail(*args, **kwargs):
        raise RuntimeError('layout unavailable')
    vendor.prepare = fail
    with pytest.raises(RuntimeError, match='layout unavailable'):
        method.process_weights_after_loading(layer)
    assert not method._weights_processed


def test_padded_nan_rows_and_minus_one_routes_are_sanitized_on_device(monkeypatch):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    method.process_weights_after_loading(layer)
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    x[0].fill_(float('nan'))
    ids = torch.tensor([[-1, -1], [0, -1]], dtype=torch.int32)
    weights = torch.tensor([[float('nan'), float('nan')], [1., float('nan')]])
    result = method.apply(layer, x, weights, ids, None, None)
    native_args = calls[-1][1]
    assert torch.equal(native_args[0][0], torch.zeros(8, dtype=torch.bfloat16))
    assert torch.equal(native_args[0][1], x[1])
    assert torch.equal(native_args[3], torch.tensor([[0., 0.], [1., 0.]]))
    assert torch.equal(native_args[4].sort(1).values, torch.tensor([[0, 1], [0, 1]], dtype=torch.int32))
    assert torch.isfinite(result).all()


def test_out_of_range_route_refused_before_vendor_call(monkeypatch):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    method.process_weights_after_loading(layer)
    with pytest.raises(RuntimeError, match='expert ID'):
        method.apply(layer, torch.zeros(1, 8, dtype=torch.bfloat16), torch.ones(1, 2), torch.tensor([[0, 2]], dtype=torch.int32), None, None)
    assert not any(c[0] == 'execute' for c in calls)


def test_missing_vendor_fails_closed(monkeypatch):
    module = provider()
    import sys
    monkeypatch.setitem(sys.modules, 'aiter.moe', None)
    with pytest.raises(ModuleNotFoundError):
        module._vendor_api()


def test_callable_adapter_missing_sentinel_is_not_a_vendor_api(monkeypatch):
    module = provider()
    from types import ModuleType
    from hcu_adapter._base import Missing
    import sys
    root = ModuleType('aiter')
    root.__path__ = []
    configs = ModuleType('aiter.moe')
    configs.MoeQuantType = SimpleNamespace(W4A8='w4a8')
    configs.MoeSolutionType = SimpleNamespace(MOE_C='moe_c')
    configs.aiter_moe = Missing('aiter.moe', 'aiter')
    configs.aiter_moe_shfl_weight = lambda *a, **kw: None
    configs.get_aiter_moe_config = lambda *a, **kw: None
    for name, value in [('aiter', root), ('aiter.moe', configs)]:
        monkeypatch.setitem(sys.modules, name, value)
    assert callable(configs.aiter_moe)
    with pytest.raises(RuntimeError, match='unavailable'):
        module._vendor_api()


@pytest.mark.parametrize("missing_at", [1, 64])
def test_missing_aiter_plan_retains_ct_for_triton(monkeypatch, missing_at):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    original = vendor.config
    before = module._identity(layer)
    vendor.config = lambda *a, **kw: ((False, None) if a[0] == missing_at else original(*a, **kw))
    method.process_weights_after_loading(layer)
    assert method._triton_fallback and module._identity(layer) == before
    assert not any(c[0] == 'prepare' for c in calls)
    seen = []
    def triton(self, owner, x, weights, ids, *args):
        seen.append((owner, ids))
        return x
    monkeypatch.setattr(module.HYV4FlashChannelW4A8Method, 'apply', triton)
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    ids = torch.tensor([[1, 0], [-1, -1]], dtype=torch.int32)
    assert method.apply(layer, x, torch.ones(2, 2), ids, None, None) is x
    assert seen == [(layer, ids)]
    assert not any(c[0] == 'execute' for c in calls)


@pytest.mark.parametrize('change', ['triton', 'dtype', 'no_shuffle'])
def test_native_config_cannot_silently_fall_back(monkeypatch, change):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    original = vendor.config
    def config(*args, **kwargs):
        ok, result = original(*args, **kwargs)
        if change == 'triton':
            result.solution_type = 'triton'
        if change == 'dtype':
            result.dtype = torch.float16
        if change == 'no_shuffle':
            result.need_shuffle = False
        return ok, result
    vendor.config = config
    with pytest.raises(RuntimeError, match='MOE_C.*unavailable/incompatible'):
        method.process_weights_after_loading(layer)
    assert not method._weights_processed
    assert not any(c[0] == 'prepare' for c in calls)


def test_native_runtime_selects_and_caches_actual_token_count(monkeypatch):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    method.process_weights_after_loading(layer)
    for _ in range(2):
        method.apply(layer, torch.ones(7, 8, dtype=torch.bfloat16),
                     torch.ones(7, 2) / 2,
                     torch.tensor([[0, 1]] * 7, dtype=torch.int32), None, None)
    assert [c[1][0] for c in calls if c[0] == 'config'] == [1, 64, 7]
    assert calls[-1][2]['moe_config'] is method._config_for_tokens(7)


def test_partial_padding_does_not_collide_with_valid_expert_zero(monkeypatch):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    method.process_weights_after_loading(layer)
    result = method.apply(layer, torch.ones(1, 8, dtype=torch.bfloat16),
                          torch.tensor([[1., float('nan')]]),
                          torch.tensor([[0, -1]], dtype=torch.int32), None, None)
    assert torch.equal(calls[-1][1][4], torch.tensor([[0, 1]], dtype=torch.int32))
    assert torch.equal(calls[-1][1][3], torch.tensor([[1., 0.]]))
    assert torch.isfinite(result).all()


def test_valid_ids_zero_weights_and_nan_activations_return_zero(monkeypatch):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    method.process_weights_after_loading(layer)
    original = vendor.execute
    def execute(*args, **kwargs):
        original(*args, **kwargs)
        assert torch.equal(args[0], torch.zeros(1, 8, dtype=torch.bfloat16))
        # Native output for a completely zero contribution may be undefined;
        # the caller must mask it before it can enter the model.
        return torch.full_like(args[0], float('nan'))
    vendor.execute = execute
    result = method.apply(layer, torch.full((1, 8), float('nan'), dtype=torch.bfloat16),
                          torch.zeros(1, 2), torch.tensor([[0, 1]], dtype=torch.int32), None, None)
    assert torch.equal(result, torch.zeros_like(result))


def test_nonzero_contribution_predicate_does_not_hide_valid_nan_weights(monkeypatch):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    method.process_weights_after_loading(layer)
    original = vendor.execute
    def execute(*args, **kwargs):
        original(*args, **kwargs)
        assert torch.equal(args[0], torch.ones(1, 8, dtype=torch.bfloat16))
        assert torch.isnan(args[3][0, 0])
        return torch.full_like(args[0], float('nan'))
    vendor.execute = execute
    result = method.apply(layer, torch.ones(1, 8, dtype=torch.bfloat16),
                          torch.tensor([[float('nan'), 0.]]),
                          torch.tensor([[0, 1]], dtype=torch.int32), None, None)
    assert torch.isnan(result).all()


@pytest.mark.parametrize('experts,topk', [(2, 2), (4, 4), (512, 16)])
def test_dummy_ids_preserve_valid_routes_and_fill_distinct_free_ids(experts, topk):
    module = provider()
    torch.manual_seed(177 + experts)
    source = torch.rand(37, experts).argsort(1)[:, :topk].int()
    source[torch.rand_like(source.float()) < .5] = -1
    source[-1] = -1
    result = module._unique_padded_route_ids(source)
    assert torch.equal(source[source >= 0], result[source >= 0])
    assert bool(((result >= 0) & (result < experts)).all())
    ordered = result.sort(1).values
    assert bool((ordered[:, 1:] != ordered[:, :-1]).all())


@pytest.mark.parametrize("rank", range(4))
def test_ep_global_routes_and_local_config(monkeypatch, rank):
    _, method, layer, calls, vendor = fixture(monkeypatch)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device:
                        SimpleNamespace(gcnArchName="gfx936", multi_processor_count=80))
    method._expert_parallel = True
    method.moe.moe_parallel_config.use_ep = True
    method.moe.tp_size = 1
    method.moe.ep_rank = rank
    method.moe.ep_size = 4
    method.moe.num_logical_experts = 512
    layer.expert_map = torch.full((512,), -1, dtype=torch.int32)
    layer.expert_map[rank * 128:(rank + 1) * 128] = torch.arange(128)
    # An EP rank owns the full intermediate dimension of each local expert.
    method.intermediate = 32
    for field in (layer.w13_weight_packed, layer.w13_weight_scale):
        field.data = field.data.repeat(1, 4, 1)
    layer.w2_weight_packed.data = layer.w2_weight_packed.data.repeat(1, 1, 4)
    for name, value in layer.named_parameters():
        value.data = value.data.repeat(64, *([1] * (value.ndim - 1)))
    method.process_weights_after_loading(layer)
    ids = torch.tensor([[511, 0], [128, 255], [-1, -1]], dtype=torch.int32)
    x = torch.ones(3, 8, dtype=torch.bfloat16)
    x[-1].fill_(float("nan"))
    method.apply(layer, x, torch.ones(3, 2), ids, None, None)
    plans = [c[1][1:3] for c in calls if c[0] == "config"]
    assert plans and all(plan == (128, 16) for plan in plans)
    assert len([c for c in calls if c[0] == "execute"]) == 4
    _, args, kwargs = calls[-1]
    assert kwargs["global_num_experts"] == 512
    assert kwargs["expert_map"] is layer.expert_map
    assert torch.equal(args[4][:2], ids[:2])
    assert not args[0][-1].any() and not args[3][-1].any()

    # The optional batched plan can be absent after the E=128 layout was
    # prepared. Never send these shuffled weights to the CT reader.
    original = vendor.config
    attempts = []

    def missing_batch(*args, **kwargs):
        if args[1] == 512:
            attempts.append(args[0])
            return False, None
        return original(*args, **kwargs)

    method._batched_tiles = object()
    vendor.config = missing_batch
    calls.clear()
    method.apply(layer, x.repeat(2, 1), torch.ones(6, 2), ids.repeat(2, 1), None, None)
    assert attempts == [24]
    assert len([c for c in calls if c[0] == "execute"]) == 4
    assert not method._triton_fallback

    def broken_batch(*args, **kwargs):
        raise RuntimeError("invalid vendor plan")

    vendor.config = broken_batch
    with pytest.raises(RuntimeError, match="invalid vendor plan"):
        method.apply(layer, x.repeat(2, 1), torch.ones(6, 2), ids.repeat(2, 1), None, None)


def test_ep_missing_plan_preserves_quant_groups(monkeypatch):
    module, method, layer, calls, vendor = fixture(monkeypatch)
    rank = 2
    method._expert_parallel = True
    method.moe.moe_parallel_config.use_ep = True
    method.moe.tp_size = 1
    method.moe.ep_rank = rank
    method.moe.ep_size = 4
    method.moe.num_logical_experts = 512
    method.intermediate = 1536
    layer.expert_map = torch.full((512,), -1, dtype=torch.int32)
    layer.expert_map[256:384] = torch.arange(128)
    layer.w13_weight_shape.data[:, 0] = 1536
    layer.w2_weight_shape.data[:, 1] = 1536
    for name, field in layer.named_parameters():
        field.data = field.data.repeat(64, 1, 1) if field.ndim == 3 else field.data.repeat(64, 1)
    for field in (layer.w13_weight_packed, layer.w13_weight_scale):
        field.data = field.data.repeat(1, 192, 1)
        for i, tile in enumerate(field.chunk(8, dim=1)):
            tile.data.fill_(i + 1)
    layer.w2_weight_packed.data = layer.w2_weight_packed.data.repeat(1, 1, 192)
    for i, tile in enumerate(layer.w2_weight_packed.chunk(4, dim=2)):
        tile.data.fill_(10 + i)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev:
                        SimpleNamespace(gcnArchName="gfx936", multi_processor_count=80))
    plans, logs, seen = [], [], []

    def missing(*args, **kwargs):
        plans.append(args[2] // 2)
        return False, None

    vendor.config = missing
    monkeypatch.setattr(module.logger, "info_once", lambda fmt, *args: logs.append(fmt % args))
    method.process_weights_after_loading(layer)
    assert plans == [384]
    assert any("E=128 N=384 K=8" in line for line in logs), logs
    assert method._triton_fallback and not any(c[0] == "prepare" for c in calls)

    from hcu_adapter.kernels import w4a8_int8_native_triton as kernels
    from unittest.mock import Mock

    def reference(x, w13, w2, s13, s2, counts, *, swiglu_limit):
        i = len(seen) % 4
        assert counts[0] == counts[127] == 1 and counts.sum() == 2
        assert w13.is_contiguous() and w2.is_contiguous() and s13.is_contiguous()
        assert w13.shape == (128, 768, 4) and w2.shape == (128, 8, 192)
        for tensor in (w13.view(torch.int32), s13):
            assert (tensor[:, :384] == i + 1).all() and (tensor[:, 384:] == i + 5).all()
        assert (w2.view(torch.int32) == i + 10).all()
        assert s2 is layer.w2_weight_scale and swiglu_limit == layer.swiglu_limit
        seen.append((w13.data_ptr(), w2.data_ptr(), s13.data_ptr()))
        partial = torch.zeros_like(x)
        partial[:, 0] = (256., 1., -256., 1.)[i]
        return partial

    monkeypatch.setattr(kernels, "w4a8_int8_native_masked_experts", reference)
    sort = Mock(wraps=torch.argsort)
    monkeypatch.setattr(torch, "argsort", sort)
    ids = torch.tensor([[256, 383], [0, 511], [-1, -1]], dtype=torch.int32)
    x = torch.ones(3, 8, dtype=torch.bfloat16)
    weights = torch.full((3, 2), 0.5)
    weights[-1] = float('nan')
    for _ in range(2):
        out = method.apply(layer, x, weights, ids, None, None)
        assert out.dtype == x.dtype and (out[0] == 2).all() and not out[1:].any()
    assert sort.call_count == 4  # One order/inverse pair per forward.
    assert len(seen) == 8 and seen[:4] == seen[4:]


def test_ep_refuses_mask_in_place_of_map(monkeypatch):
    _, method, layer, _, _ = fixture(monkeypatch)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device:
                        SimpleNamespace(gcnArchName="gfx936", multi_processor_count=80))
    method._expert_parallel = True
    method.moe.ep_size = 4
    method.moe.ep_rank = 0
    method.moe.moe_parallel_config.use_ep = True
    method.moe.tp_size = 1
    method.moe.num_logical_experts = method.moe.ep_size * layer.w13_weight_packed.shape[0]
    layer.expert_map = torch.zeros(method.moe.num_logical_experts, dtype=torch.int32)
    layer.expert_map[:layer.w13_weight_packed.shape[0]] = 1
    with pytest.raises(ValueError, match="canonical linear"):
        method.process_weights_after_loading(layer)


def test_ep_gate_and_up_tiles_keep_corresponding_scale_rows():
    x = torch.arange(3 * 2 * 16 * 2).view(3, 32, 2)
    y = provider()._split_gate_up(x, 4)
    assert y.shape == (4, 3, 8, 2) and y.is_contiguous()
    for i in range(4):
        assert torch.equal(y[i, :, :4], x[:, 4*i:4*i+4])
        assert torch.equal(y[i, :, 4:], x[:, 16+4*i:20+4*i])


@pytest.mark.parametrize("rank", range(4))
def test_ep_batched_routes(rank):
    ids = torch.arange(512, dtype=torch.int32).view(32, 16).T.contiguous().view(32, 16)
    offsets = (torch.arange(4, dtype=torch.int32) * 128).view(4, 1, 1)
    padding = torch.arange(512, 528, dtype=torch.int32)
    got = provider()._tile_routes(ids, rank, offsets, padding)
    assert got.dtype == torch.int32 and got.shape == (128, 16)
    assert all(row.unique().numel() == 16 for row in got)
    for tile, group in enumerate(got.chunk(4, dim=0)):
        local = ids // 128 == rank
        assert torch.equal(group[local], (ids % 128 + tile * 128)[local])
        assert torch.equal(group[~local], padding.expand_as(ids)[~local])


@pytest.mark.parametrize("rows, qualified", [
    (95, False), (96, False), (768, False), (4069, False), (4070, False),
    (4095, False), (4096, True), (4097, True),
    (8192, True), (8193, False),
])
def test_prefill_quantizer_boundary(monkeypatch, rows, qualified):
    for key in ("AITER_PTQ_I8_BACKEND", "AITER_PTQ_I8_HIP_MAX_ELEMS", "WHICH_TO_TEST"):
        monkeypatch.delenv(key, raising=False)
    x = torch.empty(rows, 1536, dtype=torch.bfloat16, device="meta")
    weights = torch.empty(rows, 16, device="meta")
    ids = torch.empty(rows, 16, dtype=torch.int32, device="meta")
    check = provider()._prefill_supported
    assert check(x, weights, ids, expert_parallel=True) is qualified
    assert check(x, weights, ids, expert_parallel=False) is (96 <= rows <= 8192)
    for key, value in (("AITER_PTQ_I8_BACKEND", "hip"), ("AITER_PTQ_I8_BACKEND", "triton"),
                       ("AITER_PTQ_I8_HIP_MAX_ELEMS", "70000000"), ("WHICH_TO_TEST", "1")):
        monkeypatch.setenv(key, value)
        assert not check(x, weights, ids)
        assert not check(x, weights, ids, expert_parallel=False)
        monkeypatch.delenv(key)


def test_prefill_requires_contiguous_inputs(monkeypatch):
    for key in ("AITER_PTQ_I8_BACKEND", "AITER_PTQ_I8_HIP_MAX_ELEMS", "WHICH_TO_TEST"):
        monkeypatch.delenv(key, raising=False)
    rows = 4096
    x = torch.empty(rows, 1536, dtype=torch.bfloat16, device="meta")
    weights = torch.empty(rows, 16, device="meta")
    ids = torch.empty((16, rows), dtype=torch.int32).t()
    assert not ids.is_contiguous()
    check = provider()._prefill_supported
    assert not check(x, weights, ids)
    ids = ids.contiguous()
    assert check(x, weights, ids)
    assert not check(x.t().contiguous().t(), weights, ids)
    assert not check(x, weights.t().contiguous().t(), ids)
    assert not check(x, weights, ids.long())


@pytest.mark.parametrize("ep, tp_size, experts, width, passes", [
    (False, 4, 512, 384, True), (False, 8, 512, 192, False),
    (False, 4, 128, 384, False), (False, 4, 512, 768, False),
    (True, 1, 128, 1536, True), (True, 1, 512, 384, False),
])
def test_prefill_geometry(ep, tp_size, experts, width, passes):
    moe = SimpleNamespace(tp_size=tp_size, experts_per_token=16)
    method = SimpleNamespace(moe=moe, hidden=1536, intermediate=width,
                             _expert_parallel=ep, _partitions=4 if ep else 1)
    assert provider()._prefill_geometry(method, experts) is passes
    moe.experts_per_token = 8
    assert not provider()._prefill_geometry(method, experts)
