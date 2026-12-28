"""Native non-EP DP ownership, idle-rank synchronization and AV composition."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash import tp_dp_dfly_graph as graph
from hcu_vllm_das.models.hy_v4_flash import tp_dp_runtime as runtime
from hcu_vllm_das.models.hy_v4_flash.dfly_topology import make_rank_local_draft_parallel
from test_hyv4_flash_ep_dfly_graph import configuration as ep_configuration


def configuration(monkeypatch, tp=2, dp=4):
    from vllm.config.parallel import ParallelConfig

    cfg = ep_configuration(monkeypatch)
    cfg.model_config.hf_text_config.flash_deepep_native1536 = False
    cfg.parallel_config = ParallelConfig(tensor_parallel_size=tp,
        data_parallel_size=dp, data_parallel_size_local=dp, data_parallel_rank=dp - 1)
    cfg.speculative_config.target_parallel_config = cfg.parallel_config
    cfg.kernel_config.moe_backend = 'aiter'
    cfg.additional_config = {}
    cfg.scheduler_config = NS(max_num_seqs=64 // dp,
        max_num_batched_tokens=(64 // dp) * 6, max_num_scheduled_tokens=(64 // dp) * 6)
    return cfg


@pytest.mark.parametrize('tp,dp', [(2, 2), (2, 3), (2, 4), (4, 2)])
@pytest.mark.parametrize('adaptive', [False, True])
def test_native_execution_and_av_keep_target_draft_and_geometry(monkeypatch, tp, dp, adaptive):
    from vllm.compilation import breakable_cudagraph
    from hcu_vllm_das.models.hy_v4_flash import pd_runtime, quantization
    from hcu_vllm_das.models.hy_v4_flash.dfly_adaptive import requested
    from hcu_vllm_das.models.hy_v4_flash.swa import FlashSparseMetadataBuilder

    monkeypatch.setattr(breakable_cudagraph, 'is_breakable_cudagraph_enabled', lambda: False)
    cfg = configuration(monkeypatch, tp, dp)
    cfg.speculative_config.enable_adaptive_verification = adaptive
    cfg.speculative_config.parallel_drafting = False
    cfg.kv_transfer_config = NS(kv_connector='MooncakeConnector',
        kv_connector_module_path=None, kv_role='kv_consumer')
    before = deepcopy(cfg)
    assert graph.enabled(cfg) and pd_runtime.parallel_pd_enabled(cfg)
    runtime.validate_config(cfg)
    assert quantization.validate_w4a8_execution(cfg)
    assert requested(cfg.speculative_config) is adaptive
    assert FlashSparseMetadataBuilder.get_varlen_cudagraph_max_query_len(cfg, None) == (6 if adaptive else None)
    assert cfg == before
    draft = make_rank_local_draft_parallel(cfg.parallel_config)
    assert (draft.tensor_parallel_size, draft.data_parallel_size,
            draft.data_parallel_rank) == (tp, dp, dp - 1)
    assert not draft.enable_expert_parallel and not draft.is_moe_model
    graph.validate_runtime_parallel(draft, cfg.model_config, cfg.parallel_config)
    # Routed weights are sharded over TP*DP, unlike the dense TP draft.
    moe = NS(tp_size=tp * dp, dp_size=dp, ep_size=1, pcp_size=1,
             max_num_tokens=cfg.scheduler_config.max_num_batched_tokens,
             moe_parallel_config=NS(use_ep=False))
    assert runtime.moe_input_capacity(cfg, moe) == moe.max_num_tokens * dp
    moe.tp_size = tp
    with pytest.raises(ValueError, match='weight sharding'):
        runtime.validate_moe_config(cfg, moe)


@pytest.mark.parametrize('tp,dp', [(2, 2), (2, 3), (2, 4), (4, 2)])
@pytest.mark.parametrize('eager', [False, True])
@pytest.mark.parametrize('local_reqs', [0, 1, 8])
def test_existing_core_sync_handles_idle_rank(tp, dp, eager, local_reqs):
    state = NS(eager=eager, num_tokens_across_dp=torch.tensor([6] * dp), num_reqs=8)
    graph.validate_step(dp, dp - 1, state, local_reqs=local_reqs,
        dummy_run=False, target_tp_size=tp)
    with pytest.raises(ValueError, match='Core DP synchronization'):
        graph.validate_step(dp, dp - 1, None, local_reqs=local_reqs,
            dummy_run=False, target_tp_size=tp)
    state.num_tokens_across_dp = torch.tensor([6] * (dp + 1))
    with pytest.raises(ValueError):
        graph.validate_step(dp, dp - 1, state, local_reqs=local_reqs,
            dummy_run=False, target_tp_size=tp)


@pytest.mark.parametrize('field,value', [('tensor_parallel_size', 1),
    ('data_parallel_rank', 0), ('data_parallel_size_local', 1),
    ('all2all_backend', 'deepep_low_latency'), ('enable_expert_parallel', True)])
def test_dense_draft_cannot_change_target_owner(monkeypatch, field, value):
    cfg = configuration(monkeypatch)
    draft = make_rank_local_draft_parallel(cfg.parallel_config)
    setattr(draft, field, value)
    with pytest.raises(ValueError):
        graph.validate_runtime_parallel(draft, cfg.model_config, cfg.parallel_config)


@pytest.mark.parametrize('section,field,value', [
    ('parallel_config', 'enable_expert_parallel', True),
    ('parallel_config', 'prefill_context_parallel_size', 2),
    ('parallel_config', 'pipeline_parallel_size', 2),
    ('parallel_config', 'data_parallel_size_local', 2),
    ('parallel_config', 'enable_dbo', True),
    ('model_config', 'enforce_eager', True),
    ('model_config', 'multimodal_config', NS(language_model_only=False)),
    ('speculative_config', 'num_speculative_tokens', 0),
    ('speculative_config', 'enforce_eager', True),
    ('speculative_config', 'rejection_sample_method', 'synthetic'),
    ('scheduler_config', 'max_num_scheduled_tokens', 8),
    ('cache_config', 'enable_prefix_caching', False),
    ('attention_config', 'hisparse_config', NS()),
])
def test_unsupported_compositions_keep_runtime_guards(monkeypatch, section, field, value):
    cfg = configuration(monkeypatch)
    setattr(getattr(cfg, section), field, value)
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)


def test_dfly_requires_matching_tp_dp_topology(monkeypatch):
    cfg = configuration(monkeypatch)
    cfg.parallel_config = deepcopy(cfg.parallel_config)
    cfg.parallel_config.tensor_parallel_size = 1
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)


@pytest.mark.parametrize("steps", [1, 4, 5, 7])
def test_target_budget_counts_bonus_and_keeps_the_draft_owner(monkeypatch, steps):
    cfg = configuration(monkeypatch, tp=1, dp=2)
    cfg.speculative_config.num_speculative_tokens = steps
    budget = cfg.scheduler_config.max_num_seqs * (steps + 1)
    cfg.scheduler_config.max_num_batched_tokens = budget
    cfg.scheduler_config.max_num_scheduled_tokens = budget
    assert graph.enabled(cfg)
    cfg.scheduler_config.max_num_scheduled_tokens = None
    assert graph.enabled(cfg)
    assert cfg.scheduler_config.max_num_scheduled_tokens is None
    del cfg.scheduler_config.max_num_scheduled_tokens
    assert graph.enabled(cfg)
    assert not hasattr(cfg.scheduler_config, "max_num_scheduled_tokens")
    cfg.scheduler_config.max_num_scheduled_tokens = budget - 1
    with pytest.raises(ValueError, match="capacity"):
        graph.enabled(cfg)


@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("steps", [1, 5, 7, None])
def test_owned_dfly_config_and_graph_agree_on_width(monkeypatch, ep, steps):
    from hcu_vllm_das.models.hy_v4_flash import dfly_config, ep_dfly_graph
    from hcu_vllm_das.models.hy_v4_flash.configs import HYV4FlashConfig
    from test_hyv4_flash_aiter_w4a8_selector import recipe

    cfg = ep_configuration(monkeypatch) if ep else configuration(monkeypatch, tp=2, dp=2)
    hf = HYV4FlashConfig(
        num_hidden_layers=2, mlp_layer_types=["dense", "sparse"],
        dfly_num_hidden_layers=1, dfly_target_index_layer=[1], dfly_target_kv_layers=[1],
        dfly_mask_token_id=4, dfly_block_size=8,
    )
    hf.flash_deepep_native1536 = ep
    target = cfg.model_config
    vars(target).update(
        hf_config=hf, hf_text_config=hf, supports_multimodal_inputs=False,
        model_arch_config=NS(quantization_config=recipe()),
        model="flash", model_weights=None, tokenizer="flash", tokenizer_mode="auto",
        skip_tokenizer_init=True, trust_remote_code=False, allowed_local_media_path="",
        allowed_media_domains=None, seed=42, tokenizer_revision=None, max_model_len=4096,
        max_logprobs=20, config_format="auto",
    )

    # Avoid checkpoint I/O. Keep the real speculative config, HF derivation,
    # Core parallel config and graph admission in this test.
    def draft(**kwargs):
        return NS(**kwargs, is_moe=False, verify_with_parallel_config=lambda _: None)

    monkeypatch.setattr(dfly_config, "ModelConfig", draft)
    options = dict(target_model_config=target, target_parallel_config=cfg.parallel_config,
                   method="dfly", enforce_eager=False, kv_cache_dtype="fp8_ds_mla")
    width = {} if steps is None else {"num_speculative_tokens": steps}
    spec = dfly_config.HCUDFlySpeculativeConfig(**options, **width)
    assert spec.num_speculative_tokens == (7 if steps is None else steps)
    assert spec.draft_parallel_config.data_parallel_size == cfg.parallel_config.data_parallel_size
    assert not spec.draft_parallel_config.enable_expert_parallel
    cfg.speculative_config = spec
    cfg.scheduler_config = NS(max_num_seqs=8, max_num_batched_tokens=64,
                              max_num_scheduled_tokens=64)
    assert (ep_dfly_graph if ep else graph).enabled(cfg)
    with pytest.raises(ValueError, match="block size"):
        dfly_config.HCUDFlySpeculativeConfig(**options, num_speculative_tokens=8)
    with pytest.raises(ValueError, match="non-eager"):
        dfly_config.HCUDFlySpeculativeConfig(**dict(options, enforce_eager=True), **width)
