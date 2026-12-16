"""PCP local query rows must not change the producer scheduler admission."""
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.models.hy_v4_flash import indexpool_cache as pool


def config(local):
    return NS(scheduler_config=NS(max_num_seqs=local),
              parallel_config=NS(prefill_context_parallel_size=8),
              model_config=NS(max_model_len=135168))


def test_doubled_metadata_preserves_allocation_and_global_admission(monkeypatch):
    admitted, allocated = [], []
    monkeypatch.setattr(pool, 'validate_indexpool_parallelism',
                        lambda c: admitted.append(c.scheduler_config.max_num_seqs))
    monkeypatch.setattr(pool.AttentionMetadataBuilder, '__init__',
                        lambda self, spec, layers, c, dev:
                        allocated.append(c.scheduler_config.max_num_seqs))
    original = config(32)
    result = pool.IndexPoolMetadataBuilder(None, [], original, 'cpu', global_max_num_seqs=16)
    assert admitted == [16, 16]
    assert allocated == [32, 16]
    assert result.pcp_write_metadata_builder is not None
    assert original.scheduler_config.max_num_seqs == 32


@pytest.mark.parametrize('global_bound,local', [(0, 0), (True, 2), (16, 31), (17, 32)])
def test_invalid_metadata_bounds_fail_before_admission(monkeypatch, global_bound, local):
    monkeypatch.setattr(pool, 'validate_indexpool_parallelism',
                        lambda c: pytest.fail('invalid metadata reached admission'))
    with pytest.raises(ValueError, match='local/global'):
        pool.IndexPoolMetadataBuilder(None, [], config(local), 'cpu',
                                      global_max_num_seqs=global_bound)


def test_unexpanded_scheduler_keeps_its_actual_request_bound(monkeypatch):
    admitted = []
    monkeypatch.setattr(pool, 'validate_indexpool_parallelism',
                        lambda c: admitted.append(c.scheduler_config.max_num_seqs))
    monkeypatch.setattr(pool.AttentionMetadataBuilder, '__init__', lambda *a: None)
    pool.IndexPoolMetadataBuilder(None, [], config(32), 'cpu', create_write_builder=False)
    assert admitted == [32]
