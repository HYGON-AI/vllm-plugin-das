"""Check native topology owners before admitting their PD composition."""

from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

from hcu_vllm_das.models.hy_v4_flash import tp_dp_runtime as runtime
from hcu_vllm_das.models.hy_v4_flash.pd_runtime import experimental_pd_enabled

FACTORY = Path(__file__).resolve().parents[1] / 'models/hy_v4/test_flash_parallel_pd_experimental.py'
SPEC = importlib.util.spec_from_file_location('parallel_pd_fixture', FACTORY)
FIXTURE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FIXTURE)


@pytest.mark.parametrize('tp,pp,dp', [(2,1,2),(2,1,3),(2,1,4),(4,1,2)])
@pytest.mark.parametrize('role', ['kv_producer', 'kv_consumer'])
def test_native_topology_and_transfer_keep_both_owners(monkeypatch, tp, pp, dp, role):
    from vllm.config import KVTransferConfig
    from vllm.config.parallel import ParallelConfig

    cfg = FIXTURE.configuration('tp_dp', tp, pp, dp)
    cfg.parallel_config = ParallelConfig(tensor_parallel_size=tp,
        pipeline_parallel_size=pp, data_parallel_size=dp, data_parallel_size_local=dp)
    cfg.kv_transfer_config = KVTransferConfig(kv_connector='MooncakeConnector', kv_role=role)
    before = deepcopy(cfg)
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_PD', '1')
    monkeypatch.delenv('HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD', raising=False)
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD', '1')
    runtime.validate_config(cfg)
    assert experimental_pd_enabled(cfg) and cfg == before
    cfg.parallel_config.prefill_context_parallel_size = 2
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)
