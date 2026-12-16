"""CPU admission and runner ownership; native model execution is separate."""

from copy import deepcopy
from types import SimpleNamespace as NS
import sys

import pytest

from hcu_vllm_das.models.hy_v4_flash import deepep1536_phase as phase
from hcu_vllm_das.models.hy_v4_flash import deepep1536_runtime as runtime


def configuration(ranks=8):
    return NS(model_config=NS(enforce_eager=True, quantization='compressed-tensors',
            hf_text_config=NS(model_type='hy_v4_flash', flash_deepep_native1536=True),
            multimodal_config=NS(language_model_only=True)),
        parallel_config=NS(data_parallel_size=ranks, tensor_parallel_size=1,
            data_parallel_rank=ranks - 1, enable_expert_parallel=True,
            all2all_backend='deepep_low_latency', pipeline_parallel_size=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            enable_dbo=False, enable_eplb=False, enable_elastic_ep=False,
            use_sequence_parallel_moe=False, enable_fault_tolerance=False,
            eplb_config=NS(num_redundant_experts=0)),
        kernel_config=NS(moe_backend='deep_gemm'), use_v2_model_runner=True,
        speculative_config=None, kv_transfer_config=None, lora_config=None,
        attention_config=NS(hisparse_config=None),
        scheduler_config=NS(max_num_batched_tokens=384, max_num_scheduled_tokens=384),
        offload_config=None)


@pytest.mark.parametrize('tp,dp', [(1, 4), (1, 8), (2, 2), (2, 4), (4, 2)])
def test_eager_admission_preserves_owners(tp, dp):
    cfg = configuration(dp)
    cfg.parallel_config.tensor_parallel_size = tp
    before = deepcopy(cfg)
    runtime.validate_config(cfg)
    assert cfg == before


@pytest.mark.parametrize('tp,dp', [(1, 4), (1, 8), (2, 2), (2, 4), (4, 2)])
@pytest.mark.parametrize('capacity', [None, 64, 128, 384])
def test_transport_uses_ep_world_and_keeps_dp_ownership(monkeypatch, tp, dp, capacity):
    from vllm.model_executor.layers.fused_moe import all2all_utils

    cfg = configuration(dp)
    cfg.parallel_config.tensor_parallel_size = tp
    expected_capacity = 384 if capacity is None else capacity
    if capacity is not None:
        cfg.additional_config = {'hy4_flash_ll_capacity': capacity}
        cfg.scheduler_config.max_num_batched_tokens = capacity
        cfg.scheduler_config.max_num_scheduled_tokens = capacity
    if capacity == 128 and tp * dp != 8:
        with pytest.raises(ValueError, match='qualified only for EP8'):
            runtime.validate_config(cfg)
        return
    calls = []
    buffer = object()

    class Buffer:
        @staticmethod
        def get_low_latency_rdma_size_hint(*args, **kwargs):
            calls.append(('hint', args, kwargs))
            return 4096

    def make_kwargs(*args):
        calls.append(('kwargs', args))
        return {'num_rdma_bytes': 1024}

    def create(kwargs, cls):
        assert cls is Buffer and kwargs == {'num_rdma_bytes': 4096}
        return buffer

    manager = NS(world_size=tp * dp, dp_world_size=dp, internode=False,
        _make_all2all_kwargs=make_kwargs, handle_cache=NS(get_or_create=create))
    monkeypatch.setattr(all2all_utils, 'get_ep_all2all_manager', lambda: manager)
    monkeypatch.setitem(sys.modules, 'deep_ep', NS(Buffer=Buffer))

    def with_transport(source, actual_buffer, *, capacity):
        assert source == 'source' and actual_buffer is buffer and capacity == expected_capacity
        return NS()

    name = 'hcu_vllm_das.models.hy_v4_flash.deepep1536_w4a8_moe'
    monkeypatch.setitem(sys.modules, name, NS(FlashDeepEP1536Config=NS(with_transport=with_transport)))
    result = runtime.make_quant_config('source', cfg)
    assert result._runner_owned
    assert calls[0] == ('kwargs', (expected_capacity, 1536, tp * dp, 512, 512 // (tp * dp)))
    assert calls[1][1] == (expected_capacity, 1536, tp * dp, 512)
    manager.dp_world_size = tp * dp + 1
    with pytest.raises(ValueError, match='manager'):
        runtime.make_quant_config('source', cfg)


@pytest.mark.parametrize('value', [True, False, '64', None, 0, 8, 96, 512])
def test_invalid_transport_capacity_rejected(value):
    cfg = configuration()
    cfg.additional_config = {'hy4_flash_ll_capacity': value}
    with pytest.raises(ValueError, match='transport capacity'):
        runtime.validate_config(cfg)


@pytest.mark.parametrize('field', ['max_num_batched_tokens', 'max_num_scheduled_tokens'])
@pytest.mark.parametrize('value', [0, 65, 384, True, None])
def test_small_transport_cannot_admit_larger_or_invalid_budget(field, value):
    cfg = configuration()
    cfg.additional_config = {'hy4_flash_ll_capacity': 64}
    cfg.scheduler_config.max_num_batched_tokens = 64
    cfg.scheduler_config.max_num_scheduled_tokens = 64
    setattr(cfg.scheduler_config, field, value)
    with pytest.raises(ValueError, match='transport capacity 64'):
        runtime.validate_config(cfg)


@pytest.mark.parametrize('tp,dp', [(1, 4), (1, 8), (2, 2), (2, 4), (4, 2)])
@pytest.mark.parametrize('budget,capacity', [(64, 64), (72, 128), (128, 128), (129, 128), (72, 384), (384, 384), (385, 384)])
def test_core_expert_partition_preserves_dense_tp_and_dp(monkeypatch, tp, dp, budget, capacity):
    import torch
    from vllm.model_executor.layers.fused_moe import config as core
    from hcu_vllm_das.models.hy_v4_flash.deepep1536_w4a8_moe import FlashDeepEP1536Method

    cfg = configuration(dp)
    cfg.parallel_config.tensor_parallel_size = tp
    for rank in range(tp * dp):
        monkeypatch.setattr(core, 'get_dp_group', lambda: NS(rank_in_group=rank // tp))
        monkeypatch.setattr(core, 'get_tensor_model_parallel_rank', lambda: rank % tp)
        parallel = core.FusedMoEParallelConfig.make(tp, 1, dp, 1, cfg.parallel_config)
        assert (parallel.tp_size, parallel.dp_size, parallel.ep_size, parallel.ep_rank) == (1, dp, tp * dp, rank)
        moe = NS(moe_parallel_config=parallel, moe_backend='deep_gemm', num_experts=512,
            num_logical_experts=512, num_local_experts=512 // (tp * dp), hidden_dim=1536,
            intermediate_size=1536, experts_per_token=16, in_dtype=torch.bfloat16,
            activation=NS(value='silu'), has_bias=False, is_lora_enabled=False,
            swiglu_limit=10, swiglu_alpha=None, swiglu_beta=None,
            apply_router_weight_on_input=False, max_num_tokens=budget)
        buffer = NS(group=NS(size=lambda: tp * dp, rank=lambda: rank),
            runtime=NS(get_num_rdma_ranks=lambda: 1), low_latency_mode=True, num_rdma_bytes=4096)
        if budget > capacity or (capacity == 128 and tp * dp != 8):
            with pytest.raises(ValueError, match='native1536 LL'):
                FlashDeepEP1536Method(moe, buffer, capacity)
            continue
        method = FlashDeepEP1536Method(moe, buffer, capacity)
        assert method._ranks == tp * dp and method._local == 512 // (tp * dp)
        assert (cfg.parallel_config.tensor_parallel_size, cfg.parallel_config.data_parallel_size) == (tp, dp)


@pytest.mark.parametrize('section,field,value', [
    ('parallel_config', 'data_parallel_size', 2),
    ('parallel_config', 'tensor_parallel_size', 2),
    ('parallel_config', 'all2all_backend', 'deepep_high_throughput'),
    ('parallel_config', 'enable_expert_parallel', False),
    ('parallel_config', 'data_parallel_rank', 8),
    ('parallel_config', 'pipeline_parallel_size', 2),
    ('parallel_config', 'prefill_context_parallel_size', 2),
    ('parallel_config', 'decode_context_parallel_size', 2),
    ('parallel_config', 'enable_dbo', True),
    ('model_config', 'enforce_eager', False),
    ('kernel_config', 'moe_backend', 'aiter'),
    ('scheduler_config', 'max_num_batched_tokens', 8192),
    ('scheduler_config', 'max_num_scheduled_tokens', 8192),
    ('scheduler_config', 'max_num_scheduled_tokens', None),
    ('attention_config', 'hisparse_config', object()),
])
def test_unowned_runtime_rejected(section, field, value):
    cfg = configuration()
    setattr(getattr(cfg, section), field, value)
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)


@pytest.mark.parametrize('tp,dp', [(2, 2), (2, 4), (4, 2)])
def test_real_parallel_hint_does_not_select_expert_sp(monkeypatch, tp, dp):
    from vllm.config.parallel import ParallelConfig
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory, config as core

    cfg = configuration(dp)
    cfg.parallel_config = ParallelConfig(tensor_parallel_size=tp, data_parallel_size=dp,
        data_parallel_size_local=dp, enable_expert_parallel=True,
        all2all_backend='deepep_low_latency')
    assert cfg.parallel_config.use_sequence_parallel_moe
    runtime.validate_config(cfg)
    factory = FusedMoEFactory.__globals__['make_parallel_config']
    monkeypatch.setattr(core, 'get_dp_group', lambda: NS(rank_in_group=0))
    monkeypatch.setattr(core, 'get_tensor_model_parallel_rank', lambda: 0)
    actual = factory(tp_size=tp, dp_size=dp, pcp_size=1,
                     is_sequence_parallel=False, parallel_config=cfg.parallel_config)
    assert (actual.sp_size, actual.tp_size, actual.dp_size, actual.ep_size) == (1, 1, dp, tp * dp)
    assert not actual.is_sequence_parallel


@pytest.mark.parametrize('field', ['speculative_config', 'kv_transfer_config', 'lora_config'])
def test_unqualified_model_compositions_rejected(field):
    cfg = configuration()
    setattr(cfg, field, object())
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)


def test_opt_in_is_boolean_and_explicit():
    cfg = configuration()
    cfg.model_config.hf_text_config.flash_deepep_native1536 = 'true'
    with pytest.raises(ValueError, match='boolean'):
        runtime.requested(cfg.model_config)
    cfg.model_config.hf_text_config.flash_deepep_native1536 = False
    assert not runtime.requested(cfg.model_config)
    with pytest.raises(ValueError, match='explicit'):
        runtime.validate_config(cfg)


def test_active_and_empty_rank_scopes_do_not_leak():
    with pytest.raises(RuntimeError):
        phase.is_active()
    with phase.request_scope():
        with pytest.raises(RuntimeError):
            phase.is_active()
        phase.set_active(2)
        assert phase.is_active()
        with phase.request_scope(dummy_run=True):
            assert not phase.is_active()
        assert phase.is_active()
        phase.set_active(0)
        assert not phase.is_active()
    with phase.request_scope(dummy_run=True, is_profile=True):
        assert phase.is_active()
    with pytest.raises(RuntimeError):
        phase.is_active()


class NativeRunner:
    def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False,
                      skip_attn_for_dummy_run=False, is_profile=False, context_len=None,
                      valid_dummy_state_slots=None, randomize_inputs=False):
        if not dummy_run:
            self.prepare_inputs(scheduler_output, None, None, 0)
        return phase.is_active()

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
        return NS(num_reqs=scheduler_output)


def test_binding_is_instance_owned_and_idempotent():
    first, second = NativeRunner(), NativeRunner()
    phase.bind_runner(first, NativeRunner)
    first_execute = first.execute_model.__func__
    phase.bind_runner(first, NativeRunner)
    assert first.execute_model.__func__ is first_execute
    assert first.execute_model(2)
    assert not first.execute_model(0)
    assert not first.execute_model(None, dummy_run=True)
    assert first.execute_model(None, dummy_run=True, is_profile=True)
    with pytest.raises(RuntimeError):
        second.execute_model(1)
    first.execute_model = second.execute_model
    with pytest.raises(RuntimeError, match='ownership changed'):
        phase.bind_runner(first, NativeRunner)
