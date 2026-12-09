"""CPU policy, independent draft ownership and replay-varying EP inputs.

These checks do not qualify HIP graph capture or whole-model generation.
"""

from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash import ep_dfly_graph as graph
from hcu_vllm_das.models.hy_v4_flash import deepep1536_phase as phase
from hcu_vllm_das.models.hy_v4_flash import deepep1536_runtime as runtime
from hcu_vllm_das.models.hy_v4_flash.dfly_topology import make_rank_local_draft_parallel


def configuration(monkeypatch):
    from vllm.config.parallel import ParallelConfig
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY', '1')
    model = NS(enforce_eager=False, dtype=torch.bfloat16, quantization='compressed-tensors',
               hf_text_config=NS(model_type='hy_v4_flash', flash_deepep_native1536=True),
               multimodal_config=NS(language_model_only=True))
    parallel = ParallelConfig(tensor_parallel_size=1, data_parallel_size=8,
                              data_parallel_size_local=8, enable_expert_parallel=True,
                              all2all_backend='deepep_low_latency')
    return NS(model_config=model, parallel_config=parallel,
              use_v2_model_runner=True, offload_config=None,
              additional_config={'hy4_flash_ll_capacity': 64},
              kernel_config=NS(moe_backend='deep_gemm',
                               ir_op_priority=NS(rms_norm=['native'], fused_add_rms_norm=['native'])),
              cache_config=NS(cache_dtype='fp8_ds_mla', enable_prefix_caching=True),
              compilation_config=NS(mode=CompilationMode.VLLM_COMPILE,
                                    cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
                                    cudagraph_mm_encoder=False),
              speculative_config=NS(method='dfly', num_speculative_tokens=5, enforce_eager=False,
                                    draft_model_config=NS(enforce_eager=False),
                                    target_model_config=model, target_parallel_config=parallel,
                                    kv_cache_dtype='fp8_ds_mla', rejection_sample_method='standard'),
              scheduler_config=NS(max_num_seqs=8, max_num_batched_tokens=64,
                                  max_num_scheduled_tokens=64),
              attention_config=NS(hisparse_config=None), lora_config=None, kv_transfer_config=None)


def test_graph_and_native_ll_keep_target_parallel_owner(monkeypatch):
    from vllm.compilation import breakable_cudagraph
    from hcu_vllm_das.models.hy_v4_flash.quantization import validate_w4a8_execution

    monkeypatch.setattr(breakable_cudagraph, 'is_breakable_cudagraph_enabled', lambda: False)
    cfg = configuration(monkeypatch)
    model, parallel = cfg.model_config, cfg.parallel_config
    assert graph.enabled(cfg)
    runtime.validate_config(cfg)
    assert validate_w4a8_execution(cfg)
    assert cfg.model_config is model and cfg.parallel_config is parallel
    draft = make_rank_local_draft_parallel(parallel)
    assert draft is not parallel and not draft.enable_expert_parallel and not draft.is_moe_model
    assert parallel.enable_expert_parallel
    graph.validate_runtime_parallel(draft, model, parallel)
    draft.data_parallel_rank = 1
    with pytest.raises(ValueError, match='parallel owner'):
        graph.validate_runtime_parallel(draft, model, parallel)


@pytest.mark.parametrize('section,field,value', [
    ('parallel_config', 'tensor_parallel_size', 2),
    ('parallel_config', 'data_parallel_size_local', 4),
    ('parallel_config', 'enable_expert_parallel', False),
    ('parallel_config', 'enable_dbo', True),
    ('model_config', 'enforce_eager', True),
    ('model_config', 'multimodal_config', NS(language_model_only=False)),
    ('cache_config', 'enable_prefix_caching', False),
    ('cache_config', 'cache_dtype', 'bfloat16'),
    ('compilation_config', 'cudagraph_mode', NS(name='NONE')),
    ('compilation_config', 'mode', NS(name='NONE')),
    ('speculative_config', 'enforce_eager', True),
    ('speculative_config', 'num_speculative_tokens', 1),
    ('speculative_config', 'rejection_sample_method', 'synthetic'),
    ('scheduler_config', 'max_num_seqs', 16),
    ('attention_config', 'hisparse_config', NS()),
])
def test_incompatible_composition_rejected(monkeypatch, section, field, value):
    cfg = configuration(monkeypatch)
    setattr(getattr(cfg, section), field, value)
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)


def test_opt_in_and_draft_ep_exclusion(monkeypatch):
    cfg = configuration(monkeypatch)
    monkeypatch.delenv('HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY')
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY', '1')
    draft = make_rank_local_draft_parallel(cfg.parallel_config)
    draft.enable_expert_parallel = True
    with pytest.raises(ValueError, match='dense DFly'):
        graph.validate_runtime_parallel(draft, cfg.model_config, cfg.parallel_config)


def test_pd_connector_is_target_consumer_only(monkeypatch):
    from hcu_vllm_das.models.hy_v4_flash.pd_runtime import parallel_pd_enabled

    cfg = configuration(monkeypatch)
    cfg.kv_transfer_config = NS(kv_connector='MooncakeConnector',
                               kv_connector_module_path=None, kv_role='kv_consumer')
    for name in ('HCU_HY4_FLASH_EXPERIMENTAL_PD', 'HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD',
                 'HCU_HY4_FLASH_EXPERIMENTAL_PD_DFLY'):
        monkeypatch.setenv(name, '1')
    assert parallel_pd_enabled(cfg)
    runtime.validate_config(cfg)
    cfg.kv_transfer_config.kv_role = 'kv_producer'
    with pytest.raises(ValueError, match='consumer'):
        runtime.validate_config(cfg)


@pytest.mark.parametrize('eager', [True, False])
@pytest.mark.parametrize('requests', [0, 1, 8])
def test_existing_core_sync_allows_idle_rank_without_another_collective(eager, requests):
    state = NS(eager=eager, num_tokens_across_dp=torch.tensor([6] * 8), num_reqs=8)
    graph.validate_step(8, 7, state, local_reqs=requests, dummy_run=False)
    with pytest.raises(ValueError):
        graph.validate_step(8, 7, None, local_reqs=requests, dummy_run=False)


def test_cpu_traced_inputs_change_between_active_and_empty_replays():
    active = torch.ones((), dtype=torch.bool)
    x, weights = torch.ones(2, 1536), torch.ones(2, 16)
    ids = torch.arange(16).expand(2, -1).clone()
    traced = torch.jit.trace(phase.mask_graph_inputs, (active, x, weights, ids))
    for live, value in ((True, 2), (False, 3), (True, 4), (False, 5)):
        active.fill_(live)
        x.fill_(value)
        actual = traced(active, x, weights, ids)
        assert torch.equal(actual[0], x if live else torch.zeros_like(x))
        assert torch.equal(actual[1], weights if live else torch.zeros_like(weights))
        assert torch.equal(actual[2], ids if live else torch.full_like(ids, -1))


def test_traced_padding_changes_without_mutating_or_sanitizing_real_rows():
    active = torch.ones((), dtype=torch.bool)
    padding = torch.zeros(4, dtype=torch.bool)
    x, weights = torch.ones(4, 1536), torch.ones(4, 16)
    ids = torch.arange(16).expand(4, -1).clone()
    traced = torch.jit.trace(phase.mask_graph_inputs, (active, x, weights, ids, padding))
    for live, rows in ((True, [False, True, False, True]),
                       (True, [True, False, True, False]),
                       (False, [False] * 4), (True, [False] * 4)):
        active.fill_(live)
        padding.copy_(torch.tensor(rows))
        x.fill_(2)
        weights.fill_(3)
        x[padding] = float('nan')
        weights[padding] = float('inf')
        before = tuple(t.clone() for t in (x, weights, ids))
        actual = traced(active, x, weights, ids, padding)
        valid = live & ~padding
        assert torch.equal(actual[0][valid], x[valid])
        assert torch.equal(actual[1][valid], weights[valid])
        assert torch.equal(actual[2][valid], ids[valid])
        assert torch.equal(actual[0][~valid], torch.zeros_like(x[~valid]))
        assert torch.equal(actual[1][~valid], torch.zeros_like(weights[~valid]))
        assert torch.equal(actual[2][~valid], torch.full_like(ids[~valid], -1))
        for source, snapshot in zip((x, weights, ids), before):
            torch.testing.assert_close(source, snapshot, equal_nan=True)
    x[0, 0] = float('nan')
    weights[1, 0] = float('inf')
    actual = traced(active, x, weights, ids, padding)
    assert torch.isnan(actual[0][0, 0]) and torch.isinf(actual[1][1, 0])


@pytest.mark.parametrize('graph', [False, True])
def test_runner_owned_method_excludes_padding_before_prepare(monkeypatch, graph):
    from vllm import forward_context
    from hcu_vllm_das.models.hy_v4_flash.deepep1536_w4a8_moe import (
        FlashDeepEP1536Method, Native1536LLPrepare,
    )

    padding = torch.tensor([False, True])
    monkeypatch.setattr(forward_context, 'is_forward_context_available', lambda: True)
    monkeypatch.setattr(forward_context, 'get_forward_context', lambda: NS(is_padding=padding))
    received = []

    def dispatch(x, ids, weights, *args, **kwargs):
        assert torch.isfinite(x).all() and torch.isfinite(weights).all()
        assert torch.equal(ids[1], torch.full_like(ids[1], -1))
        assert not x[1].any() and not weights[1].any()
        received.append(x[0].clone())
        return (torch.zeros(1, 1, 1536, dtype=torch.int8), torch.ones(1, 1, 1)), \
            torch.ones(1, dtype=torch.int32), object(), NS(event=None), None

    prepare = Native1536LLPrepare.__new__(Native1536LLPrepare)
    prepare._handle, prepare.max_tokens_per_rank = None, 64
    prepare.buffer = NS(low_latency_dispatch=dispatch)

    def kernel(**kwargs):
        return prepare.prepare(kwargs['hidden_states'], kwargs['topk_weights'],
            kwargs['topk_ids'], 512, None, False,
            NS(quant_dtype=torch.int8, per_act_token_quant=True, block_shape=None))

    method = object.__new__(FlashDeepEP1536Method)
    method._failed, method._runner_owned = False, True
    method._packed, method.moe_kernel = NS(state='ready'), NS(apply=kernel)
    if graph:
        method._active_mask = torch.ones((), dtype=torch.bool)
    layer = NS(w13_weight_packed=None, w2_weight_packed=None, activation=None,
               global_num_experts=512, expert_map=None)
    x = torch.ones(2, 1536, dtype=torch.bfloat16)
    weights = torch.ones(2, 16)
    ids = torch.arange(16, dtype=torch.int64).expand(2, -1)
    x[1] = float('nan')
    weights[1] = float('inf')
    with phase.request_scope():
        phase.set_active(1)
        method.apply(layer, x, weights, ids, None, None)
        assert len(received) == 1 and torch.equal(received[0], x[0])
        prepare._handle = None
        x[0, 0] = float('nan')
        with pytest.raises(RuntimeError, match='Flash LL input or router weights are nonfinite'):
            method.apply(layer, x, weights, ids, None, None)
        assert len(received) == 1


@pytest.mark.parametrize('padding', [torch.zeros(1, dtype=torch.bool),
                                     torch.zeros(2), torch.zeros(2, 1, dtype=torch.bool)])
def test_dispatch_rejects_incompatible_padding_metadata(padding):
    with pytest.raises(ValueError, match='unsharded padding'):
        phase.mask_graph_inputs(None, torch.ones(2, 1536), torch.ones(2, 16),
                                torch.zeros(2, 16, dtype=torch.int64), padding)


def test_bound_device_mask_changes_outside_model_forward():
    from hcu_vllm_das.models.hy_v4_flash.deepep1536_w4a8_moe import FlashDeepEP1536Method

    method = object.__new__(FlashDeepEP1536Method)

    class Runner:
        device = torch.device('cpu')
        model = NS(modules=lambda: [NS(quant_method=method)])

        def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False,
                          skip_attn_for_dummy_run=False, is_profile=False, context_len=None,
                          valid_dummy_state_slots=None, randomize_inputs=False):
            if not dummy_run:
                self.prepare_inputs(scheduler_output, None, None, 0)
            return self._hy4_native1536_graph_mask.item()

        def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
            return NS(num_reqs=scheduler_output)

    runner = Runner()
    phase.bind_runner(runner, Runner, graph=True)
    mask = runner._hy4_native1536_graph_mask
    assert method._active_mask is mask
    for live, kwargs, expected in ((2, {}, True), (0, {}, False),
                                   (None, {'dummy_run': True}, False),
                                   (None, {'dummy_run': True, 'is_profile': True}, True),
                                   (1, {}, True)):
        assert runner.execute_model(live, **kwargs) is expected
        assert runner._hy4_native1536_graph_mask is mask
    phase.bind_runner(runner, Runner, graph=True)
    with pytest.raises(RuntimeError, match='ownership changed'):
        phase.bind_runner(runner, Runner)
