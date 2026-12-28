"""Installed static admission for outer VL and its marked text constructor."""
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das import hy4_static_scope as scope


def config(*, inner=False, legacy=False, role='kv_producer'):
    text = NS(model_type='hy_v4', hy4_standard_vl=not legacy,
              num_hidden_layers=78, num_nextn_predict_layers=1,
              n_routed_experts=256, n_shared_experts=1,
              mlp_layer_types=['dense']+['sparse']*77)
    hf = text if inner or legacy else NS(
        model_type='hy_v4_vl', architectures=['HYV4VLForConditionalGeneration'],
        text_config=text)
    return NS(
        model_config=NS(hf_config=hf, enforce_eager=True,dtype='torch.bfloat16',
                        multimodal_config=NS(get_limit_per_prompt=lambda kind:0)),
        parallel_config=NS(prefill_context_parallel_size=16,
            tensor_parallel_size=1,data_parallel_size=1,pipeline_parallel_size=1,
            decode_context_parallel_size=1,data_parallel_rank=0,
            enable_expert_parallel=True,enable_eplb=False,enable_elastic_ep=False,
            enable_dbo=False,use_ubatching=False,all2all_backend='deepep_high_throughput',
            eplb_config=NS(num_redundant_experts=0)),
        attention_config=NS(backend='FLASHMLA_SPARSE',hisparse_config=None),
        scheduler_config=NS(async_scheduling=False),
        cache_config=NS(cache_dtype='auto'),
        speculative_config=NS(method='dfly'),
        kv_transfer_config=NS(kv_connector='MooncakeConnector',kv_role=role,
            kv_connector_module_path='hcu_vllm_das.hy4_pcp_mooncake'),
        lora_config=None)


def options(recording):
    return NS(recording=recording,num_redundant_experts=16,
              record_start_file='start-recording' if recording else None)


@pytest.mark.parametrize('inner',[False,True])
@pytest.mark.parametrize('recording',[False,True])
def test_explicit_standard_producer_supports_record_and_deploy(inner,recording):
    assert scope.validate_scope(config(inner=inner),options(recording)) is True


@pytest.mark.parametrize('inner',[False,True])
def test_standalone_static_producer_without_dfly(inner):
    cfg=config(inner=inner)
    cfg.kv_transfer_config=None
    cfg.speculative_config=None
    assert scope.validate_scope(cfg,options(False)) is True


@pytest.mark.parametrize('inner',[False,True])
def test_standalone_standard_static_producer_accepts_fp8_ds_mla(inner):
    cfg=config(inner=inner)
    cfg.kv_transfer_config=None
    cfg.cache_config.cache_dtype='fp8_ds_mla'
    assert scope.validate_scope(cfg,options(False)) is True


@pytest.mark.parametrize('inner',[False,True])
def test_pd_static_producer_still_requires_dfly(inner):
    cfg=config(inner=inner)
    cfg.speculative_config=None
    with pytest.raises(ValueError,match='DFly'):
        scope.validate_scope(cfg,options(False))


@pytest.mark.parametrize('inner',[False,True])
def test_standalone_static_producer_rejects_other_speculative_methods(inner):
    cfg=config(inner=inner)
    cfg.kv_transfer_config=None
    cfg.speculative_config.method='mtp'
    with pytest.raises(ValueError,match='DFly'):
        scope.validate_scope(cfg,options(False))


@pytest.mark.parametrize('inner',[False,True])
def test_pd_static_producer_retains_fp8_cache_restriction(inner):
    cfg=config(inner=inner)
    cfg.cache_config.cache_dtype='fp8_ds_mla'
    with pytest.raises(ValueError,match='cache'):
        scope.validate_scope(cfg,options(False))


@pytest.mark.parametrize('inner',[False,True])
def test_standard_scope_owns_target_sparse_layers_only(inner):
    cfg=config(inner=inner)
    assert scope.owns_layer(cfg,'language_model.model.layers.1.mlp.experts')
    assert scope.owns_layer(cfg,'model.layers.77.mlp')
    assert not scope.owns_layer(cfg,'model.layers.0.mlp')
    assert not scope.owns_layer(cfg,'model.layers.78.mtp_block.mlp')
    assert not scope.owns_layer(cfg,'dfly.model.layers.1.mlp.experts')
    assert not scope.owns_layer(cfg,'visual.layers.1.mlp')


@pytest.mark.parametrize('inner',[False,True])
def test_standard_static_scope_rejects_consumer_even_with_producer_width(inner):
    with pytest.raises(ValueError,match='producer'):
        scope.validate_scope(config(inner=inner,role='kv_consumer'),options(False))


@pytest.mark.parametrize('change', ['async','images','simulation','redundancy','fp8','dtype','method'])
def test_standard_scope_does_not_silently_expand_other_features(change):
    cfg=config(inner=True)
    opts=options(False)
    routing=''
    if change=='async':cfg.scheduler_config.async_scheduling=True
    if change=='images':cfg.model_config.multimodal_config.get_limit_per_prompt=lambda kind:1
    if change=='simulation':routing='uniform_random'
    if change=='redundancy':cfg.parallel_config.eplb_config.num_redundant_experts=16
    if change=='fp8':cfg.cache_config.cache_dtype='fp8_e4m3'
    if change=='dtype':cfg.model_config.dtype='torch.float16'
    if change=='method':cfg.speculative_config.method='mtp'
    with pytest.raises(ValueError):scope.validate_scope(cfg,opts,routing_simulation=routing)


def test_legacy_hy4_scope_keeps_existing_mtp_and_recording_contract():
    cfg=config(legacy=True)
    assert scope.validate_scope(cfg,options(False)) is True
    assert scope.owns_layer(cfg,'model.layers.78.mtp_block.mlp')
    with pytest.raises(ValueError,match='calibration'):
        scope.validate_scope(cfg,options(True))


@pytest.mark.parametrize('inner',[False,True])
def test_runtime_normalizes_expert_metadata_before_static_validation(inner,monkeypatch):
    from hcu_vllm_das import static_eplb_runtime as runtime
    from hcu_adapter.bridges import vllm as bridge

    cfg=config(inner=inner)
    cfg.parallel_config.expert_placement_strategy='linear'
    cfg.parallel_config.enable_ep_weight_filter=False
    cfg.kernel_config=NS(moe_backend='deep_gemm')
    cfg.model_config.quantization='hcu_hy4_ct_w4a8'
    cfg.cache_config.swa_bounded_replay=False
    cfg.additional_config={'hcu_static_eplb':{
        'expert_map_record_path':'new-placement.json','num_redundant_experts':16,
        'record_start_file':'start-recording'}}
    calls=[]
    monkeypatch.setattr(bridge,'require_extension_healthy',lambda name:calls.append(name))
    assert runtime.validate_config(cfg) is True
    assert calls==['hy4-static-eplb']


def test_standard_recording_requires_a_post_start_gate():
    opts = options(True)
    opts.record_start_file = None
    with pytest.raises(ValueError, match='start|gate'):
        scope.validate_scope(config(), opts)
