from dataclasses import replace
import pytest

@pytest.fixture(scope="module")
def standard_spec(tmp_path_factory):
    # Verification policy needs real metadata/config validation, not weights,
    # a tokenizer, a device runner or the site's channel-INT4 checkpoint.
    from vllm.config import ModelConfig, ParallelConfig
    from vllm.transformers_utils.configs.hy_v4 import HYV4Config
    from hcu_vllm_das.models.hy_v4_flash.dfly_compat import install_compat
    from hcu_vllm_das.models.hy_v4_flash.dfly_config import HCUDFlySpeculativeConfig

    install_compat()
    root = tmp_path_factory.mktemp('hy4-synthetic-metadata')
    HYV4Config(
        architectures=['HYV4ForCausalLM'], hy4_standard_vl=True,
        vocab_size=128, hidden_size=128, intermediate_size=256,
        moe_intermediate_size=64, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=4,
        n_routed_experts=16, num_experts_per_tok=2,
        q_lora_rank=64, kv_lora_rank=64, qk_nope_head_dim=32,
        qk_rope_head_dim=32, v_head_dim=32,
        max_position_embeddings=512, bos_token_id=0, eos_token_id=1,
        pad_token_id=2, num_nextn_predict_layers=0,
        layer_types=['deepseek_sparse_attention'] * 6,
        indexer_types=['full'] * 6, index_topk=32,
        dfly_num_hidden_layers=5, dfly_block_size=6, dfly_mask_token_id=3,
        dfly_target_index_layer=[1, 2, 3, 4, 5],
        dfly_target_kv_layers=[1, 2, 3, 4, 5],
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000.},
    ).save_pretrained(root)
    target = ModelConfig(model=str(root), skip_tokenizer_init=True,
                         dtype='bfloat16', enforce_eager=False, max_model_len=512)
    parallel = ParallelConfig(
        tensor_parallel_size=1, data_parallel_size=16,
        data_parallel_size_local=16, enable_expert_parallel=True,
        all2all_backend='deepep_low_latency',
    )
    # Keep the original non-eager target / eager draft admission throughout
    # every dataclasses.replace call, without leaking this opt-in to other tests.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('HCU_VLLM_HY4_STANDARD_DECODE_GRAPH', '1')
        yield HCUDFlySpeculativeConfig(
            target_model_config=target, target_parallel_config=parallel,
            num_speculative_tokens=5, enforce_eager=True,
        )

def test_synthetic_mean_length_is_resolved(standard_spec):
    from hcu_vllm_das.models.hy4_standard.decode_graph import requested
    assert standard_spec.target_model_config.enforce_eager is False
    assert standard_spec.enforce_eager is True
    assert requested(standard_spec.target_model_config, standard_spec.target_parallel_config)
    spec=replace(standard_spec,rejection_sample_method='synthetic',synthetic_acceptance_length=4)
    assert spec.num_speculative_tokens==5
    assert spec.synthetic_acceptance_rates==[1.,1.,1.,0.,0.]
    assert spec.synthetic_acceptance_length is None
    assert sum(spec.synthetic_acceptance_rates)/5==pytest.approx(.6)
    assert standard_spec.rejection_sample_method=='standard'
    assert standard_spec.synthetic_acceptance_rates is None

@pytest.mark.parametrize('options',[
    {},
    {'synthetic_acceptance_length':0},
    {'synthetic_acceptance_length':7},
    {'synthetic_acceptance_rates':[1.,1.]},
    {'synthetic_acceptance_rates':[1.,1.,1.,0.,2.]},
    {'synthetic_acceptance_rates':[1.,0.,1.,0.,0.]},
    {'synthetic_acceptance_length':4,'synthetic_acceptance_rates':[1.,1.,1.,0.,0.]},
])
def test_invalid_synthetic_settings_are_rejected(standard_spec,options):
    with pytest.raises(ValueError):replace(standard_spec,rejection_sample_method='synthetic',**options)

def test_synthetic_fields_require_synthetic_mode(standard_spec):
    with pytest.raises(ValueError,match='require synthetic'):
        replace(standard_spec,synthetic_acceptance_length=4)

def test_synthetic_does_not_admit_prefill_producer(standard_spec):
    from copy import copy
    model=copy(standard_spec.target_model_config);model.enforce_eager=True
    parallel=copy(standard_spec.target_parallel_config)
    parallel.prefill_context_parallel_size=16;parallel.data_parallel_size=1
    parallel.all2all_backend='deepep_high_throughput'
    with pytest.raises(ValueError,match='synthetic mode.*DP16 decode'):
        replace(standard_spec,target_model_config=model,target_parallel_config=parallel,rejection_sample_method='synthetic',synthetic_acceptance_length=4)

def test_other_verification_methods_remain_rejected(standard_spec):
    with pytest.raises(ValueError,match='Unsupported DFly'):
        replace(standard_spec,rejection_sample_method='block')
