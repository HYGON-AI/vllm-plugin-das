# SPDX-License-Identifier: Apache-2.0
"""Static permutation is a target-only transformation on the native LL path."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from hcu_vllm_das import dspark_graph
from hcu_vllm_das import static_eplb_runtime as runtime
from hcu_vllm_das.static_eplb_decode import DecodeRecorder, decode_rows
from hcu_vllm_das.static_eplb_record import write_offline_map
from replay_v41_static_eplb import cfg
from tests.fixtures.v41_router_fusion import routing


def decode_config(**kwargs):
    config = cfg(width=1, num_redundant_experts=0, **kwargs)
    config.parallel_config.data_parallel_size = 8
    config.parallel_config.all2all_backend = 'deepep_low_latency'
    config.model_config.quantization = 'hcu_dsv41_ct_w4a8'
    hf = config.model_config.hf_config
    hf.n_routed_experts, hf.num_hidden_layers, hf.num_experts_per_tok = 384, 40, 6
    return config


@pytest.mark.parametrize('field,value', [
    ('data_parallel_size', 4), ('tensor_parallel_size', 2),
    ('prefill_context_parallel_size', 8), ('pipeline_parallel_size', 2),
    ('enable_dbo', True), ('enable_ep_weight_filter', True), ('enable_eplb', True)])
def test_scope(field, value):
    config = decode_config()
    assert runtime.validate_config(config)
    setattr(config.parallel_config, field, value)
    with pytest.raises(runtime.StaticEplbError):
        runtime.validate_config(config)


def test_no_native_sizing_override():
    config = decode_config()
    assert runtime.moe_eplb_kwargs(config, 'model.layers.2.mlp') == {}
    config.model_config.hf_config.num_experts_per_tok = 3
    with pytest.raises(runtime.StaticEplbError, match='V41 Flash'):
        runtime.validate_config(config)
    config.model_config.hf_config.num_experts_per_tok = 6
    del config.model_config.hf_config.n_routed_experts
    with pytest.raises(runtime.StaticEplbError, match='V41 Flash'):
        runtime.validate_config(config)


def test_zero_redundancy_only():
    config = decode_config()
    config.additional_config['hcu_static_eplb']['num_redundant_experts'] = 8
    with pytest.raises(runtime.StaticEplbError, match='num_redundant_experts=0'):
        runtime.validate_config(config)


def test_copy_for_draft(monkeypatch):
    config = decode_config()
    config.speculative_config = NS(method='dspark')
    config.additional_config['keep'] = 42
    monkeypatch.setattr('hcu_vllm_das.dspark_agrs._owned_quant_kind', lambda _: None)
    draft = dspark_graph._load_with_scope(lambda _, cfg: cfg, None, config)
    assert draft.additional_config == {'keep': 42}
    assert runtime.enabled(config)
    assert draft.parallel_config is config.parallel_config


def test_only_real_decode():
    batch = NS(req_ids=['r0', 'r1'], num_reqs=2, num_tokens=12, num_tokens_after_padding=18,
               prefill_len_np=np.array([16, 22]), has_prefill=False)
    assert decode_rows(batch) == 12
    batch.has_prefill = True
    assert decode_rows(batch) == 0
    batch.has_prefill = False
    batch.req_ids[1] = '_warmup_1_'
    assert decode_rows(batch) == 0
    batch.req_ids[1] = 'r1'
    batch.prefill_len_np[:] = 0
    assert decode_rows(batch) == 0


class Layer:
    def __init__(self):
        self.router = NS(eplb_state=None)
        self.routed_experts = NS(
            local_num_experts=48, get_expert_weights=lambda: [torch.zeros(1)],
            moe_config=NS(num_experts=384, moe_parallel_config=NS(ep_size=8)))

    @property
    def eplb_state(self):
        return self.router.eplb_state


@pytest.mark.parametrize('verify', [False, True])
def test_inverse_installed_once(tmp_path, monkeypatch, verify):
    config = decode_config(expert_map_path=str(tmp_path / 'placement.json'))
    if verify:
        config.additional_config['hcu_static_eplb']['expert_map_record_path'] = str(tmp_path / 'trace')
        monkeypatch.setattr('vllm.distributed.get_ep_group', lambda: NS(rank_in_group=0))
    opts = runtime.read_options(config)
    rows = tuple(tuple((i + 57 + j) % 384 for i in range(384)) for j in range(40))
    write_offline_map(opts.expert_map_path, rows, model_key='Target',
                      model_name=config.model_config.model, num_logical=384, num_redundant=0)
    plan = runtime.load_static_eplb_plan(
        opts.expert_map_path, model_key='Target', expected_model_name=config.model_config.model,
        expected_shape=(40, 384), num_logical_experts=384, num_redundant_experts=0)
    layers = [Layer() for _ in rows]
    model = NS(moe_layers=layers, moe_mlp_layers=[NS(experts=l) for l in layers])
    model.num_physical_experts = model.num_logical_experts = 384
    model.num_moe_layers = len(rows)
    setattr(model, runtime._PLAN_ATTR, plan)
    for layer, row in zip(layers, rows):
        setattr(layer.routed_experts, runtime._ROW_ATTR, row)
    def publish(*args):
        for i, layer in enumerate(layers):
            layer.eplb_state.set_layer_state(i, *args)
    model.set_eplb_state = publish
    monkeypatch.setattr('vllm.model_executor.models.interfaces.get_mixture_of_experts_model',
                        lambda m: m)
    runtime.install_routing(model, config)
    ptr = layers[0].eplb_state.logical_to_physical_map.data_ptr()
    runtime.install_routing(model, config)
    assert ptr == layers[0].eplb_state.logical_to_physical_map.data_ptr()
    for layer, row in zip(layers, rows):
        state = layer.eplb_state
        inverse = state.logical_to_physical_map[:, 0]
        assert torch.equal(torch.tensor(row)[inverse], torch.arange(384))
        assert torch.all(state.logical_replica_count == 1)
        assert state.should_record_tensor.item() is verify
    if verify:
        session = runtime.record_session(model)
        assert isinstance(session, DecodeRecorder)
        dest = tmp_path / 'step.npz'
        host = session.block[:2].fill_(1)
        session._save(dest, NS(synchronize=lambda: None), host, [0, 64])
        with np.load(dest, allow_pickle=False) as raw:
            assert raw['counts'].shape == (2, 40, 384)
            assert not raw['counts'][0].any()
            assert raw['counts'][1].sum() == 40 * 384
            np.testing.assert_array_equal(raw['decode_rows'], [0, 64])
            np.testing.assert_array_equal(raw['physical_to_logical'], rows)


def test_verify_physical_guards(tmp_path):
    target = str(tmp_path / 'input')
    config = decode_config(expert_map_path=target, expert_map_record_path=target)
    with pytest.raises(runtime.StaticEplbError, match='distinct'):
        runtime.read_options(config)
    config.additional_config['hcu_static_eplb']['expert_map_record_path'] += '.counts'
    config.parallel_config.enable_ep_weight_filter = True
    with pytest.raises(runtime.StaticEplbError, match='weight-filter'):
        runtime.validate_config(config)
    config.parallel_config.all2all_backend = 'deepep_high_throughput'
    with pytest.raises(runtime.StaticEplbError, match='exactly one'):
        runtime.read_options(config)


def _run_decode_start(rank, directory):
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    dist.init_process_group('gloo', init_method=(directory / 'store').as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=45))
    try:
        group = NS(rank_in_group=rank, ranks=[0, 1], cpu_group=dist.group.WORLD)
        # The idle leader alone can see the marker. Only its peer has work.
        start = directory / f'start-{rank}'
        opts = NS(expert_map_record_path=directory / 'trace', record_start_file=start,
                  record_step_interval=4)
        state = NS(num_unpadded_tokens_tensors=[torch.zeros((), dtype=torch.int32)])
        with patch('vllm.distributed.get_ep_group', return_value=group):
            rec = DecodeRecorder(opts, torch.zeros(2, 384, dtype=torch.int32), state)
            rows = 6 if rank else 0
            rec.begin_step(rows)
            assert rec.rows.item() == 0
            if rank == 0:
                start.touch()
            rec.begin_step(rows)
            assert rec.start is None and rec.rows.item() == rows
            with patch.object(dist, 'broadcast', side_effect=AssertionError('already armed')):
                rec.begin_step(3)
            assert rec.real_rows == [0, rows, 3]
    finally:
        dist.destroy_process_group()


def test_decode_start_shared_with_active_peer(tmp_path):
    torch.multiprocessing.spawn(_run_decode_start, args=(tmp_path,), nprocs=2)


def test_step_before_replay(tmp_path):
    rec = DecodeRecorder.__new__(DecodeRecorder)
    rec.block = torch.empty((4, 2, 384), dtype=torch.int32)
    rec.load = torch.ones((2, 384), dtype=torch.int32)
    rec.rows = torch.zeros((), dtype=torch.int32)
    rec.step = -1
    rec.real_rows = []
    rec.start = tmp_path / 'start'
    rec.begin_step(6)
    assert rec.rows.item() == 0
    rec.start.touch()
    rec.begin_step(6)
    assert rec.rows.item() == 6 and not rec.load.any()
    rec.load[:, 5] = 3
    rec.begin_step(0)
    assert rec.rows.item() == 0 and not rec.load.any()
    assert torch.all(rec.block[1, :, 5] == 3)
    assert rec.real_rows == [0, 6, 0]
    rec.begin_step(12)
    history = []

    def flush():
        history.append(rec.real_rows)
        rec.real_rows = []

    rec._flush = flush
    rec.begin_step(18)
    assert history == [[0, 6, 0, 12]]
    assert rec.real_rows == [18]


@pytest.mark.parametrize('rank', range(8))
def test_decode_ct_one_slot_per_logical_expert(rank):
    from test_ct_w4a8_static_eplb import make_experts
    from hcu_vllm_das.quantization.ct_w4a8_weights import PackedCTWeights
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    stub, _ = make_experts(0)
    experts = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(experts)
    experts.quant_config = stub.quant_config
    experts.quant_method = stub.quant_method
    experts.local_num_experts = 48
    experts.moe_config = stub.moe_config
    experts.moe_config.num_logical_experts = experts.moe_config.num_experts = 384
    experts.moe_config.num_local_experts = 48
    experts.expert_map_manager = NS(
        num_fused_shared_experts=0,
        map_global_to_local=lambda e: e % 48 if e // 48 == rank else -1)
    experts._fused_shared_expert_quantizer = None
    experts.quant_method._packed = PackedCTWeights(experts, 48, 512, 256, experts.weight_loader)
    row = tuple((i + 57) % 384 for i in range(384))
    setattr(experts, runtime._ROW_ATTR, row)
    for shard, rows, cols in [('w1', 256, 512), ('w3', 256, 512), ('w2', 512, 256)]:
        for suffix, shape, dtype in [('weight_packed', (rows, cols // 8), torch.int32),
                                      ('weight_scale', (rows, 1), torch.float32)]:
            name = ('w2_' if shard == 'w2' else 'w13_') + suffix
            param = getattr(experts, name)
            loader = runtime._static_loader(runtime._loader_function(param.weight_loader, experts, name))
            for logical in range(384):
                value = torch.full(shape, logical + 1, dtype=dtype)
                loaded = loader(experts, param, value, name, shard, logical, True)
                assert bool(loaded) == ((logical - 57) % 384 // 48 == rank)
    for i, logical in enumerate(row[rank*48:(rank+1)*48]):
        for name in ('w13_weight_packed', 'w13_weight_scale', 'w2_weight_packed', 'w2_weight_scale'):
            assert torch.all(getattr(experts, name)[i] == logical + 1)


@torch.inference_mode()
def test_fused_lookup_or_core_once(routing, monkeypatch):
    binding, router = routing.binding, routing.router
    assert binding.bind_topk_router(routing.moe)
    provider = router._hcu_topk_384_k6_binding[1]
    inverse = (torch.arange(384) + 73) % 384
    router.eplb_state = NS(logical_to_physical_map=inverse[:, None])
    monkeypatch.setattr(router, '_validate_eplb_state', lambda: None)
    calls = []

    def remap(ids):
        calls.append('core')
        return inverse[ids].int()

    def fused(logits, bias, logical_to_physical=None, **kwargs):
        ids = torch.arange(6).expand(len(logits), 6)
        if logical_to_physical is not None:
            calls.append('fused')
            ids = logical_to_physical[ids]
        return torch.ones_like(ids).float(), ids.int()

    monkeypatch.setattr(router, '_apply_eplb_mapping', remap)
    monkeypatch.setattr(provider, 'fused_topk_bias_384_k6', fused)
    args = (torch.zeros(2, 4), torch.zeros(2, 384), torch.int32)
    binding.bind_static_topk(router)
    assert router.select_experts(*args)[1][0, 0] == 73
    assert calls == ['core']  # legacy provider
    provider.TOPK_384_K6_STATIC_MAP = True
    binding.bind_static_topk(router)
    assert router.select_experts(*args)[1][0, 0] == 73
    assert calls == ['core', 'fused']
    logical = []
    router.set_capture_fn(logical.append)
    assert router.select_experts(*args)[1][0, 0] == 73
    assert logical[0][0, 0] == 0
    router.set_capture_fn(None)
    monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '0')
    assert router.select_experts(*args)[1][0, 0] == 73
    assert calls == ['core', 'fused', 'core', 'core']
