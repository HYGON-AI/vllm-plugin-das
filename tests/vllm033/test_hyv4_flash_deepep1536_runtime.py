"""CPU admission and runner ownership; native model execution is separate."""

from copy import deepcopy
from types import SimpleNamespace as NS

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


@pytest.mark.parametrize('ranks', [4, 8])
def test_eager_admission_preserves_owners(ranks):
    cfg = configuration(ranks)
    before = deepcopy(cfg)
    runtime.validate_config(cfg)
    assert cfg == before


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
    ('parallel_config', 'use_sequence_parallel_moe', True),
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
