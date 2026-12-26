# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for HY4 EP16 launch participation and static routing."""
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.moe import hy4_megamoe as owned


def test_forward_consensus_is_shared_by_layers_and_reset(monkeypatch):
    calls = []

    def reduce(value, **kwargs):
        calls.append(value.item())
        value.fill_(3)  # A remote rank has a larger shard.

    monkeypatch.setattr(owned.dist, 'all_reduce', reduce)
    ep = NS(cpu_group=object())
    with owned.mega_forward_batch(5):
        assert owned._chunk_rounds(ep, 4, 5) == 3
        assert owned._chunk_rounds(ep, 4, 0) == 3
        with pytest.raises(ValueError, match='exceeds'):
            owned._chunk_rounds(ep, 4, 6)
    with pytest.raises(RuntimeError):
        with owned.mega_forward_batch(0):
            assert owned._chunk_rounds(ep, 4, 0) == 3
            raise RuntimeError
    assert calls == [2, 1]
    assert owned._forward_rounds.get() is None


@pytest.mark.parametrize('rows', [0, 2])
def test_hangfix_begins_before_staging_and_launches_empty_rank(monkeypatch, rows):
    calls = []
    slot = object()
    fix = NS(begin=lambda: (calls.append('begin') or slot),
             launch=lambda *args: calls.append(('launch', args)))
    buf = NS(mode='w4a8', _w4a8_hang_fix=fix, num_max_tokens_per_rank=4,
             _hy4_w4a8_launched=True)
    monkeypatch.setattr(owned, '_stage_w4a8',
                        lambda x, ids, weights, staging: calls.append(('stage', staging)))
    x = torch.zeros(rows, 6144, dtype=torch.bfloat16)
    ids = torch.zeros(rows, 8, dtype=torch.int64)
    scales = (object(), object())
    packed = ((object(), scales[0]), (object(), scales[1]))
    output = owned.run_hy4_mega_experts(NS(), x, ids, ids.float(), packed, buf, 10)
    assert output.shape == x.shape
    assert calls[0] == 'begin'
    assert calls[-1][0] == 'launch'
    assert calls[-1][1][3:5] == scales
    assert calls[1:-1] == ([('stage', slot)] if rows else [])


def test_chunked_prefill_keeps_empty_calls_and_global_offsets(monkeypatch):
    calls = []

    def run(provider, x, ids, weights, packed, buf, clamp, **kwargs):
        calls.append((len(x), kwargs['offset']))
        return x.clone()

    monkeypatch.setattr(owned, 'run_hy4_mega_experts', run)
    monkeypatch.setattr(owned, '_chunk_rounds', lambda *args: 3)
    kernel = owned.Hy4MegaKernel(None, None, NS(num_max_tokens_per_rank=4), None, 10)
    x = torch.zeros(5, 6144, dtype=torch.bfloat16)
    ids = torch.zeros(5, 8, dtype=torch.int64)
    assert kernel._prefill(x, ids, ids.float(), eplb=object()).shape == x.shape
    assert calls == [(4, 0), (1, 4), (0, 8)]


def test_fp8_decode_issues_one_empty_launch_without_cpu_collective(monkeypatch):
    calls = []
    monkeypatch.setattr(owned, '_chunk_rounds', lambda *args: pytest.fail('decode consensus'))
    monkeypatch.setattr(owned, 'run_hy4_mega_experts', lambda p, x, *args, **kw: (calls.append(len(x)) or x))
    kernel = owned.Hy4MegaKernel(None, None, None, None, 10, decode=True)
    x = torch.empty(0, 6144, dtype=torch.bfloat16)
    ids = torch.empty(0, 8, dtype=torch.int64)
    assert kernel.apply(x, None, None, ids.float(), ids, None, 256, None, False) is x
    assert calls == [0]


def test_core_033_expert_map_access_uses_the_canonical_map():
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    kernel = owned.Hy4MegaKernel(None, None, None, None, 10)
    canonical = torch.tensor([-1, 0, 1], dtype=torch.int32)
    layer = NS(quant_method=NS(moe_kernel=kernel), _expert_map=canonical,
               expert_mask=torch.tensor([0, 1, 1], dtype=torch.int32))
    assert RoutedExperts.expert_map.fget(layer) is canonical


@pytest.mark.parametrize('w4', [False, True])
def test_real_core_modular_forward_reaches_hy4_kernel(monkeypatch, w4):
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from hcu_vllm_das.moe.hy4_megamoe_method import HcuHY4FP8MegaMoEMethod, HcuHY4W4A8MegaMoEMethod
    cls = HcuHY4W4A8MegaMoEMethod if w4 else HcuHY4FP8MegaMoEMethod
    method = cls.__new__(cls)
    FusedMoEMethodBase.__init__(method, NS())
    method._failure = None
    method.moe_kernel = owned.Hy4MegaKernel(None, None, None, None, 10, decode=True)
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.quant_method = method
    layer._expert_map, layer.expert_mask = torch.tensor([-1, 0]), torch.tensor([0, 1])
    layer.global_num_experts, layer.apply_router_weight_on_input, layer.activation = 256, False, 'silu'
    suffix = '_packed' if w4 else ''
    setattr(layer, 'w13_weight' + suffix, torch.empty(0))
    setattr(layer, 'w2_weight' + suffix, torch.empty(0))
    calls = []
    monkeypatch.setattr(owned, 'run_hy4_mega_experts', lambda p, x, *a, **kw: (calls.append(len(x)) or x))
    x = torch.empty(0, 6144, dtype=torch.bfloat16)
    ids = torch.empty(0, 8, dtype=torch.int64)
    assert layer.forward_modular(x, ids.float(), ids, None, None) is x
    assert calls == [0]
    assert method.supports_internal_mk and not method.mk_can_overlap_shared_experts
    assert not method.is_monolithic and method.topk_indices_dtype == torch.int64


def config(*, w4=False, decode=False, r16=True):
    p = NS(tensor_parallel_size=1, pipeline_parallel_size=1, decode_context_parallel_size=1,
           prefill_context_parallel_size=1 if decode else 16,
           data_parallel_size=16 if decode else 1, enable_expert_parallel=True,
           expert_placement_strategy='linear', all2all_backend='deepep_low_latency' if decode else 'deepep_high_throughput',
           enable_dbo=False, enable_eplb=False, enable_elastic_ep=False, use_ubatching=False)
    cfg = NS(parallel_config=p, model_config=NS(dtype=torch.bfloat16,
             hf_config=NS(model_type='hy_v4'), enforce_eager=not decode), lora_config=None)
    actual = NS(use_ep=True, ep_size=16, tp_size=1, dp_size=p.data_parallel_size, pcp_size=p.prefill_context_parallel_size)
    count = 272 if r16 else 256
    moe = NS(moe_parallel_config=actual, hidden_dim=6144, intermediate_size_per_partition=2048,
             experts_per_token=8, num_local_experts=count // 16, num_experts=count,
             in_dtype=torch.bfloat16, has_bias=False, is_lora_enabled=False,
             is_sequence_parallel=False, is_act_and_mul=True, activation=NS(value='silu'),
             swiglu_alpha=None, swiglu_beta=None, num_logical_experts=256)
    return cfg, moe


@pytest.mark.parametrize('w4,decode,r16', [(True, False, True), (False, False, True), (False, True, False)])
def test_admission_uses_033_static_ownership(monkeypatch, w4, decode, r16):
    from hcu_vllm_das import static_eplb_runtime as static
    from hcu_vllm_das.moe.hy4_megamoe_method import validate_config
    monkeypatch.setattr(static, 'enabled', lambda cfg: r16)
    monkeypatch.setattr(static, 'read_options', lambda cfg: NS(recording=False, num_redundant_experts=16))
    monkeypatch.setattr(static, 'validate_config', lambda cfg: True)
    cfg, moe = config(w4=w4, decode=decode, r16=r16)
    assert validate_config(cfg, moe, w4a8=w4) == decode
    cfg.parallel_config.enable_dbo = True
    with pytest.raises(ValueError, match='EP16'):
        validate_config(cfg, moe, w4a8=w4)


@pytest.mark.parametrize('w4,decode,r16', [(True, False, True), (False, False, True), (False, True, False)])
@pytest.mark.parametrize('mode', ['sleep', 'cpu_offload', 'prefetch_offload'])
def test_megamoe_rejects_sleep_and_weight_offload(monkeypatch, w4, decode, r16, mode):
    from hcu_vllm_das import static_eplb_runtime as static
    from hcu_vllm_das.moe.hy4_megamoe_method import validate_config
    monkeypatch.setattr(static, 'enabled', lambda cfg: r16)
    monkeypatch.setattr(static, 'read_options', lambda cfg: NS(recording=False, num_redundant_experts=16))
    monkeypatch.setattr(static, 'validate_config', lambda cfg: True)
    cfg, moe = config(w4=w4, decode=decode, r16=r16)
    cfg.model_config.enable_sleep_mode = False
    cfg.offload_config = NS(uva=NS(cpu_offload_gb=0), prefetch=NS(offload_group_size=0))
    assert validate_config(cfg, moe, w4a8=w4) == decode
    if mode == 'sleep':
        cfg.model_config.enable_sleep_mode = True
    elif mode == 'cpu_offload':
        cfg.offload_config.uva.cpu_offload_gb = 1
    else:
        cfg.offload_config.prefetch.offload_group_size = 1
    with pytest.raises(ValueError, match='sleep mode' if mode == 'sleep' else 'offloading'):
        validate_config(cfg, moe, w4a8=w4)


def test_w4_without_r16_requires_hangfix(monkeypatch):
    from hcu_vllm_das import static_eplb_runtime as static
    from hcu_vllm_das.moe.hy4_megamoe_method import validate_config
    monkeypatch.setattr(static, 'enabled', lambda cfg: False)
    cfg, moe = config(w4=True, r16=False)
    monkeypatch.delenv('W4A8_HANG_FIX', raising=False)
    with pytest.raises(ValueError):
        validate_config(cfg, moe, w4a8=True)
    monkeypatch.setenv('W4A8_HANG_FIX', '1')
    assert validate_config(cfg, moe, w4a8=True) is False


@pytest.mark.parametrize('hangfix,budget,additional,expected', [
    ('1', 65536, {}, 2560), ('1', 40960, {}, 2560),
    ('1', 4096, {}, 256), ('0', 65536, {}, 4096),
    ('1', 49152, object(), 2560),
    ('1', 49152, {'hy4_megamoe_prefill_max_rows': 3072}, 3072),
    ('1', 40960, {'hy4_megamoe_prefill_max_rows': 3072}, 2560),
    ('1', 49152, {'hy4_megamoe_prefill_max_rows': 4097}, None),
    ('1', 49152, {'hy4_megamoe_prefill_max_rows': 3073}, None),
])
def test_hangfix_workspace_preserves_kv_headroom_without_reducing_budget(
        monkeypatch, hangfix, budget, additional, expected):
    from hcu_vllm_das.moe import hy4_megamoe_method as methods
    cfg = NS(scheduler_config=NS(max_num_batched_tokens=budget),
             additional_config=additional)
    monkeypatch.setattr(methods, 'get_current_vllm_config', lambda: cfg)
    monkeypatch.setattr(methods, 'validate_config', lambda *a, **kw: False)
    monkeypatch.setattr(methods, 'provider', lambda **kw: NS())
    monkeypatch.setenv('W4A8_HANG_FIX', hangfix)
    if expected is None:
        with pytest.raises(ValueError, match='hy4_megamoe_prefill_max_rows'):
            methods.HcuHY4W4A8MegaMoEMethod(None, None, NS(), 'model.layers.3')
        return
    method = methods.HcuHY4W4A8MegaMoEMethod(None, None, NS(), 'model.layers.3')
    assert method.buffer_capacity == expected
    assert cfg.scheduler_config.max_num_batched_tokens == budget


def test_instance_forward_keeps_core_class_and_unwinds_context():
    from hcu_vllm_das.moe.hy4_megamoe import attach_forward

    class Model:
        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
            assert owned._forward_rounds.get()[0] == 5
            raise RuntimeError('forward failed')

    original = Model.forward
    model = Model()
    cfg = NS(kernel_config=NS(moe_backend='deep_gemm_mega_moe'))
    attach_forward(model, cfg)
    with pytest.raises(RuntimeError, match='forward failed'):
        model.forward(torch.zeros(5), None)
    assert Model.forward is original
    assert owned._forward_rounds.get() is None


def test_hy4_w4_config_does_not_select_dsv41_geometry(monkeypatch):
    from hcu_vllm_das.quantization.hy4_ct_w4a8 import HcuHY4CTW4A8Config
    from hcu_vllm_das.moe import hy4_megamoe_method as methods
    calls = []
    monkeypatch.setattr(methods, 'HcuHY4W4A8MegaMoEMethod', lambda *a: calls.append(a) or 'hy4')
    cfg = HcuHY4CTW4A8Config.__new__(HcuHY4CTW4A8Config)
    scheme = {'weights': object(), 'input_activations': object()}
    layer = NS(moe_config=object())
    assert cfg._make_megamoe_method(scheme, layer, 'model.layers.3') == 'hy4'
    assert calls == [(scheme['weights'], scheme['input_activations'], layer.moe_config, 'model.layers.3')]


def test_fp8_checkpoint_selector_is_model_and_schema_scoped(monkeypatch):
    from hcu_vllm_das.quantization import hy4_channel_fp8 as quant
    monkeypatch.setattr(quant, '_is_hcu', lambda: True)
    group = {'weights': {'num_bits': 8, 'type': 'float', 'strategy': 'channel', 'dynamic': False, 'symmetric': True},
             'input_activations': {'num_bits': 8, 'type': 'float', 'strategy': 'token', 'dynamic': True, 'symmetric': True}}
    checkpoint = {'quant_method': 'compressed-tensors', 'format': 'float-quantized', 'config_groups': {'g': group}}
    selector = quant.HcuHY4ChannelFP8Config.override_quantization_method
    assert selector(checkpoint, None, NS(model_type='hy_v4')) == quant.NAME
    assert selector(checkpoint, None, NS(model_type='deepseek_v41')) is None
    assert selector(checkpoint, 'fp8', NS(model_type='hy_v4')) is None
    group['weights']['num_bits'] = 4
    assert selector(checkpoint, None, NS(model_type='hy_v4')) is None


def test_fp8_buffer_precedes_packing_and_postload_is_one_time(monkeypatch):
    from hcu_vllm_das.moe import hy4_megamoe_method as methods
    method = methods.HcuHY4FP8MegaMoEMethod.__new__(methods.HcuHY4FP8MegaMoEMethod)
    method._processed, method._failure = False, None
    method.decode, method.mega = False, NS()
    calls = []
    buffer = object()
    method._buffer = lambda layer: (calls.append('buffer') or buffer)
    method.get_fused_moe_quant_config = lambda layer: object()
    ep = NS(world_size=16)
    monkeypatch.setattr(methods, 'get_ep_group', lambda: ep)

    def pack(provider, w1, w2, s1, s2):
        assert calls == ['buffer']
        calls.append('pack')
        return ((w1, s1), (w2, s2))

    monkeypatch.setattr(methods, 'pack_hy4_mega_weights', pack)
    layer = NS(w13_weight=torch.nn.Parameter(torch.empty(1, 2, 2, dtype=torch.float8_e4m3fn), requires_grad=False),
               w2_weight=torch.nn.Parameter(torch.empty(1, 2, 2, dtype=torch.float8_e4m3fn), requires_grad=False),
               w13_weight_scale=torch.nn.Parameter(torch.ones(1, 2)),
               w2_weight_scale=torch.nn.Parameter(torch.ones(1, 2)), swiglu_limit=10)
    method.process_weights_after_loading(layer)
    assert calls == ['buffer', 'pack']
    assert method.moe_kernel.buffer is buffer and method.moe_kernel.ep is ep
    with pytest.raises(RuntimeError, match='reloading'):
        method.process_weights_after_loading(layer)
    assert method._failure is not None


@pytest.mark.parametrize('missing', [
    None,
    ('w1', 'weight_packed'), ('w1', 'weight_scale'),
    ('w3', 'weight_packed'), ('w3', 'weight_scale'),
    ('w2', 'weight_packed'), ('w2', 'weight_scale'),
])
def test_w4_native_ct_storage_is_repacked_once_with_persistent_scales(missing):
    from hcu_vllm_das.moe.dsv41_w4a8_megamoe import _MegaMoEPackedParameters
    from hcu_vllm_das.moe.hy4_megamoe_method import HcuHY4W4A8MegaMoEMethod
    method = HcuHY4W4A8MegaMoEMethod.__new__(HcuHY4W4A8MegaMoEMethod)
    method._processed, method._failure = False, None
    method._prefix = 'model.layers.3.mlp.experts'
    method._packed = _MegaMoEPackedParameters.__new__(_MegaMoEPackedParameters)
    method._packed.state = 'loaded'
    method._packed._missing = {(0, *missing)} if missing else set()
    method.moe = NS(hidden_dim=8, intermediate_size_per_partition=8)

    def buffer(layer):
        if missing:
            pytest.fail('Incomplete checkpoint must fail before buffer allocation')
        return object()

    method._buffer = buffer
    calls = []

    def transform(l1, l2, *, mode):
        assert mode == 'w4a8'
        pairs = []
        for quant, scale in (l1, l2):
            assert quant[0, 0].tolist() == [15, 14, 13, 12, 11, 10, 9, 8]
            packed = (quant[..., ::2] | (quant[..., 1::2] << 4)).view(torch.int8)
            pairs.append((packed, scale.clone()))
        return pairs

    method.mega = NS(transform_weights_for_mega_moe=transform)

    def install(layer, packed, buffer):
        calls.append(packed)
        method._processed = True

    method._install = install
    layer = NS(w13_weight_packed=torch.nn.Parameter(torch.full((1, 16, 1), 0x01234567, dtype=torch.int32), requires_grad=False),
               w2_weight_packed=torch.nn.Parameter(torch.full((1, 8, 1), 0x01234567, dtype=torch.int32), requires_grad=False),
               w13_weight_scale=torch.nn.Parameter(torch.full((1, 16, 1), 16.)),
               w2_weight_scale=torch.nn.Parameter(torch.full((1, 8, 1), 16.)),
               w13_weight_shape=torch.tensor([[8, 8]]), w2_weight_shape=torch.tensor([[8, 8]]))
    original = layer.w13_weight_packed
    if missing:
        before = {name: value.clone() for name, value in vars(layer).items()}
        shard, field = missing
        projection = method._packed._projections[shard]
        with pytest.raises(RuntimeError, match=rf'model.layers.3.mlp.experts.*local expert 0, projection {projection}, missing {field}'):
            method.process_weights_after_loading(layer)
        assert method._packed.state == 'loaded' and not method._processed
        assert method._failure is not None and not calls
        for name, value in before.items():
            assert torch.equal(getattr(layer, name), value)
        return
    method.process_weights_after_loading(layer)
    assert method._packed.state == 'ready' and layer.w13_weight_packed is original
    assert original.dtype == torch.int8 and original.shape == (1, 16, 4)
    assert original[0, 0].tolist() == [-17, -51, -85, -119]
    assert torch.equal(calls[0][0][1], torch.ones(1, 16))
    assert torch.equal(calls[0][1][1], torch.ones(1, 8))
    with pytest.raises(RuntimeError, match='reloading'):
        method.process_weights_after_loading(layer)


def test_fused_r16_defers_mapping_to_staging_and_captures_logical_ids(monkeypatch):
    from hcu_vllm_das.moe.hy4_megamoe_method import HcuHY4W4A8MegaMoEMethod, install_fused_routing
    method = HcuHY4W4A8MegaMoEMethod.__new__(HcuHY4W4A8MegaMoEMethod)
    method.moe_kernel = NS(eplb=None)
    ids = torch.arange(8, dtype=torch.int64).view(1, 8)
    captured = []
    router = NS(eplb_state=object(), _validate_eplb_state=lambda: None,
                _compute_routing=lambda *a, **kw: (torch.ones(1, 8), ids), capture_fn=captured.append,
                _routing_replay_out=None, _select_experts=lambda *a, **kw: (torch.ones(1, 8), ids + 100))
    runner = NS(routed_experts=NS(quant_method=method), router=router)
    monkeypatch.setenv('HY4_MEGA_FUSE_EPLB', '1')
    install_fused_routing(NS(moe_layers=[runner]))
    weights, result = router._select_experts(None, None, torch.int64)
    assert result is ids and captured == [ids]
    assert method.moe_kernel.eplb is router.eplb_state
    router._routing_replay_out = object()
    weights, result = router._select_experts(None, None, torch.int64)
    assert torch.equal(result, ids + 100) and method.moe_kernel.eplb is None
    router._routing_replay_out = None
    weights, result = router._select_experts(None, None, torch.int64)
    assert result is ids and method.moe_kernel.eplb is router.eplb_state


@pytest.mark.parametrize('master', ['0', '1', None])
@pytest.mark.parametrize('rows', [3071, 3072, 3073])
def test_fused_r16_split_routes_respects_master_switch(monkeypatch, master, rows):
    from unittest.mock import Mock

    from hcu_vllm_das.moe import hy4_megamoe_eplb as eplb
    from hcu_vllm_das.moe.hy4_megamoe_method import HcuHY4W4A8MegaMoEMethod, install_fused_routing

    monkeypatch.setenv('HY4_MEGA_FUSE_EPLB', '1')
    if master is None:
        monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)
    else:
        monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', master)
    original, split = Mock(), Mock()
    monkeypatch.setattr(eplb, '_stage_logical', {(rows,): original})
    monkeypatch.setattr(eplb, '_split_routes', {(3072 + 3072 // 64,): split})
    with torch.device('meta'):
        hidden = torch.empty(rows, 6144, dtype=torch.bfloat16)
        ids = torch.empty(rows, 8, dtype=torch.int64)
        weights = torch.empty(rows, 8)
        buffer = NS(x=torch.empty_like(hidden, dtype=torch.int8), x_sf=torch.empty(rows),
                    topk_idx=ids, topk_weights=weights)
        state = NS(logical_to_physical_map=torch.empty(256, 2),
                   logical_replica_count=torch.empty(256), expert_load_view=torch.empty(272),
                   should_record_tensor=torch.empty(()), num_unpadded_tokens_tensors=[None])

    method = HcuHY4W4A8MegaMoEMethod.__new__(HcuHY4W4A8MegaMoEMethod)
    method.moe_kernel = NS(eplb=None)
    router = NS(eplb_state=state, _validate_eplb_state=lambda: None, _select_experts=None)
    runner = NS(routed_experts=NS(quant_method=method), router=router)
    install_fused_routing(NS(moe_layers=[runner]))
    assert method.moe_kernel.eplb is state
    eplb.stage_logical(hidden, ids, weights, buffer, method.moe_kernel.eplb, offset=0)

    use_split = rows == 3072 and master != '0'
    launch, unused = (split, original) if use_split else (original, split)
    unused.assert_not_called()
    launch.assert_called_once()
    assert launch.call_args.kwargs['num_warps'] == (4 if use_split else 8)
