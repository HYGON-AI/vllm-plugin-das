"""Mixed EP target/draft ownership; GPU capture and model quality remain separate."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash import ep_dfly_graph as graph
from hcu_vllm_das.models.hy_v4_flash import deepep1536_runtime as runtime
from hcu_vllm_das.models.hy_v4_flash.dfly_topology import make_rank_local_draft_parallel
from test_hyv4_flash_ep_dfly_graph import configuration


def mixed_configuration(monkeypatch, tp, dp):
    from vllm.config.parallel import ParallelConfig

    cfg = configuration(monkeypatch)
    cfg.parallel_config = ParallelConfig(tensor_parallel_size=tp, data_parallel_size=dp,
        data_parallel_size_local=dp, data_parallel_rank=dp - 1,
        enable_expert_parallel=True, all2all_backend='deepep_low_latency')
    cfg.speculative_config.target_parallel_config = cfg.parallel_config
    return cfg


@pytest.mark.parametrize('tp,dp', [(2, 4), (4, 2)])
def test_mixed_graph_requires_additional_opt_in_and_keeps_draft_group(monkeypatch, tp, dp):
    from vllm.compilation import breakable_cudagraph

    monkeypatch.setattr(breakable_cudagraph, 'is_breakable_cudagraph_enabled', lambda: False)
    cfg = mixed_configuration(monkeypatch, tp, dp)
    monkeypatch.delenv('HCU_HY4_FLASH_EXPERIMENTAL_MIXED_EP_DFLY', raising=False)
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_MIXED_EP_DFLY', '1')
    before = deepcopy(cfg)
    assert graph.enabled(cfg)
    runtime.validate_config(cfg)
    assert cfg == before
    target = cfg.parallel_config
    draft = make_rank_local_draft_parallel(target)
    assert (draft.tensor_parallel_size, draft.data_parallel_size) == (tp, dp)
    assert not draft.enable_expert_parallel and not draft.is_moe_model
    graph.validate_runtime_parallel(draft, cfg.model_config, target)
    for field, value in [('tensor_parallel_size', 1), ('data_parallel_rank', 0),
                         ('enable_expert_parallel', True)]:
        invalid = deepcopy(draft)
        setattr(invalid, field, value)
        with pytest.raises(ValueError):
            graph.validate_runtime_parallel(invalid, cfg.model_config, target)


@pytest.mark.parametrize('tp,dp', [(2, 4), (4, 2)])
@pytest.mark.parametrize('eager', [False, True])
@pytest.mark.parametrize('local_reqs', [0, 1, 8])
def test_sync_uses_target_dp_count_and_admits_idle_rank(monkeypatch, tp, dp, eager, local_reqs):
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_MIXED_EP_DFLY', '1')
    state = NS(eager=eager, num_tokens_across_dp=torch.tensor([6] * dp), num_reqs=8)
    graph.validate_step(dp, dp - 1, state, local_reqs=local_reqs,
                        dummy_run=False, target_tp_size=tp)
    with pytest.raises(ValueError):
        graph.validate_step(dp, dp - 1, state, local_reqs=local_reqs, dummy_run=False)
    state.num_tokens_across_dp = torch.tensor([6] * 8)
    with pytest.raises(ValueError):
        graph.validate_step(dp, dp - 1, state, local_reqs=local_reqs,
                            dummy_run=False, target_tp_size=tp)


@pytest.mark.parametrize('tp,dp', [(2, 2), (4, 1), (8, 1), (2, 8), (True, 8), (1, True)])
def test_other_worlds_not_admitted(monkeypatch, tp, dp):
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_MIXED_EP_DFLY', '1')
    assert not graph._topology_enabled(tp, dp)


@pytest.mark.parametrize('tp,dp', [(2, 4), (4, 2)])
def test_mixed_pd_remains_native_consumer_only(monkeypatch, tp, dp):
    cfg = mixed_configuration(monkeypatch, tp, dp)
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_MIXED_EP_DFLY', '1')
    for name in ('HCU_HY4_FLASH_EXPERIMENTAL_PD',
                 'HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD',
                 'HCU_HY4_FLASH_EXPERIMENTAL_PD_DFLY'):
        monkeypatch.setenv(name, '1')
    cfg.kv_transfer_config = NS(kv_connector='MooncakeConnector',
        kv_connector_module_path=None, kv_role='kv_consumer')
    runtime.validate_config(cfg)
    cfg.kv_transfer_config.kv_role = 'kv_producer'
    with pytest.raises(ValueError, match='consumer'):
        runtime.validate_config(cfg)


@pytest.mark.parametrize('tp,dp', [(2, 4), (4, 2)])
@pytest.mark.parametrize('adaptive', [False, True])
def test_adaptive_window_contract_preserves_mixed_target_and_draft(monkeypatch, tp, dp, adaptive):
    from vllm.compilation import breakable_cudagraph
    from hcu_vllm_das.models.hy_v4_flash.dfly_adaptive import requested
    from hcu_vllm_das.models.hy_v4_flash.swa import FlashSparseMetadataBuilder

    monkeypatch.setattr(breakable_cudagraph, 'is_breakable_cudagraph_enabled', lambda: False)
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_MIXED_EP_DFLY', '1')
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_DFLY_AV', '1')
    cfg = mixed_configuration(monkeypatch, tp, dp)
    cfg.speculative_config.enable_adaptive_verification = adaptive
    cfg.speculative_config.parallel_drafting = False
    before = deepcopy(cfg)
    runtime.validate_config(cfg)
    assert graph.enabled(cfg) and requested(cfg.speculative_config) is adaptive
    assert FlashSparseMetadataBuilder.get_varlen_cudagraph_max_query_len(cfg, None) == (6 if adaptive else None)
    assert cfg == before
    draft = make_rank_local_draft_parallel(cfg.parallel_config)
    graph.validate_runtime_parallel(draft, cfg.model_config, cfg.parallel_config)
    assert (draft.tensor_parallel_size, draft.data_parallel_size) == (tp, dp)
    assert draft.enable_expert_parallel is False
    if adaptive:
        monkeypatch.delenv('HCU_HY4_FLASH_EXPERIMENTAL_DFLY_AV')
        with pytest.raises(ValueError, match='explicit opt-in'):
            FlashSparseMetadataBuilder.get_varlen_cudagraph_max_query_len(cfg, None)
