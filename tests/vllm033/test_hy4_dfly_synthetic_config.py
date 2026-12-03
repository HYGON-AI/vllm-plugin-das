from dataclasses import replace
import pytest

@pytest.fixture(scope="module")
def standard_spec():
    from pathlib import Path
    if not Path("/model_copy/Hy4-Channel-INT4-w4a8").is_dir():
        pytest.skip("requires explicit HY4 checkpoint metadata on the HCU validation node")
    from vllm.engine.arg_utils import EngineArgs
    args=EngineArgs(model='/model_copy/Hy4-Channel-INT4-w4a8',skip_tokenizer_init=True,trust_remote_code=True,dtype='bfloat16',quantization='compressed-tensors',max_model_len=89088,max_num_batched_tokens=64,max_num_seqs=8,tensor_parallel_size=1,data_parallel_size=16,data_parallel_size_local=16,data_parallel_rpc_port=29891,enable_expert_parallel=True,all2all_backend='deepep_low_latency',attention_backend='FLASHMLA_SPARSE',speculative_config={'method':'dfly','num_speculative_tokens':5,'enforce_eager':True},limit_mm_per_prompt={'image':0,'video':0},compilation_config={'mode':0,'cudagraph_mode':'FULL_AND_PIECEWISE'})
    return args.create_engine_config().speculative_config

def test_synthetic_mean_length_is_resolved(standard_spec):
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
