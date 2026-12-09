"""Exercise native Core parallel/KV configurations with the real local policies."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.models.hy_v4_flash import deepep1536_runtime as ll
from hcu_vllm_das.models.hy_v4_flash import deepep_ht_runtime as ht
from hcu_vllm_das.models.hy_v4_flash.pd_runtime import experimental_pd_enabled
from test_hyv4_flash_deepep1536_runtime import configuration as ll_configuration
from test_hyv4_flash_deepep_ht_runtime import configuration as ht_configuration


@pytest.mark.parametrize('mode,tp,dp', [('ll', 1, 4), ('ll', 1, 8), ('ll', 2, 2),
    ('ll', 2, 4), ('ll', 4, 2), ('ht', 2, 2), ('ht', 2, 4)])
@pytest.mark.parametrize('role', ['kv_producer', 'kv_consumer'])
def test_native_dp_rank_and_kv_config_keep_both_policy_owners(monkeypatch, mode, tp, dp, role):
    from vllm.config import KVTransferConfig
    from vllm.config.parallel import ParallelConfig

    cfg = ll_configuration(dp) if mode == 'll' else ht_configuration(dp)
    runtime = ll if mode == 'll' else ht
    cfg.parallel_config = ParallelConfig(tensor_parallel_size=tp, data_parallel_size=dp,
        data_parallel_size_local=dp, data_parallel_rank=dp - 1, enable_expert_parallel=True,
        all2all_backend='deepep_low_latency' if mode == 'll' else 'deepep_high_throughput')
    cfg.kv_transfer_config = KVTransferConfig(kv_connector='MooncakeConnector', kv_role=role)
    cfg.cache_config = NS(cache_dtype='fp8_ds_mla')
    cfg.kernel_config.ir_op_priority = NS(rms_norm=['native'], fused_add_rms_norm=['native'])
    before = deepcopy(cfg)
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_PD', '1')
    monkeypatch.delenv('HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD', raising=False)
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD', '1')
    runtime.validate_config(cfg)
    assert experimental_pd_enabled(cfg) and cfg == before
    cfg.scheduler_config.max_num_scheduled_tokens = 385 if mode == 'll' else 8193
    with pytest.raises(ValueError, match='token budgets|transport capacity'):
        runtime.validate_config(cfg)
