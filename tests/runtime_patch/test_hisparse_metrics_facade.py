"""Exercise the wheel API metrics path without creating connector workers."""
from functools import partial
import json
from types import SimpleNamespace as NS

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
import pytest
import torch

from vllm_hcu.hisparse import alignment


@pytest.fixture
def facade(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('metrics registration must not initialize a GPU')
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(torch.cuda, 'current_device', forbidden)
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
    cls = type('HiSparseConnector', (KVConnectorBase_V1,), {})
    module = NS(HiSparseConnector=cls)
    alignment.install_connector_metadata(module)
    alignment.install_connector_metadata(module)
    return cls


@pytest.mark.parametrize('multi', [False, True])
def test_hisparse_facade_registers_and_observes_real_api_metrics(facade, monkeypatch, multi):
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    monkeypatch.setattr(KVConnectorFactory, 'get_connector_class', classmethod(
        lambda cls, ktc: facade if ktc.kv_connector == 'HiSparseConnector' else KVConnectorBase_V1))
    monkeypatch.setattr(KVConnectorFactory, 'get_connector_class_by_name', classmethod(
        lambda cls, name: facade))
    child = dict(kv_connector='HiSparseConnector', kv_role='kv_both',
                 kv_connector_extra_config={'implementation': 'upstream'})
    transfer = KVTransferConfig(**(dict(kv_connector='MultiConnector', kv_role='kv_both',
        kv_connector_extra_config={'connectors': [
            dict(kv_connector='DecodeBenchConnector', kv_role='kv_both'), child]}) if multi else child))
    config = NS(kv_transfer_config=transfer, observability_config=NS(kv_cache_metrics=False))
    registry = CollectorRegistry()
    types = {kind: partial(kind, registry=registry) for kind in (Counter, Gauge, Histogram)}
    owner = MultiConnector if multi else facade
    metrics = owner.build_prom_metrics(config, types, ['engine'], {0: ['0'], 1: ['1']})
    stats = facade.build_kv_connector_stats()
    stats.record_snapshot(2, 3, 192)
    stats.record_host_usage(.25, 4)
    payload = json.loads(json.dumps(stats.to_dict()))
    if multi:
        payload = {'HiSparseConnector': payload}
    reconstructed = owner.build_kv_connector_stats(payload)
    assert not reconstructed.is_empty()
    assert reconstructed.to_dict() == payload
    metrics.observe(payload, engine_idx=1)
    assert registry.get_sample_value('vllm:hisparse_cache_misses_total', {'engine': '1'}) == 3
    assert registry.get_sample_value('vllm:hisparse_host_to_device_bytes_total', {'engine': '1'}) == 192
    assert registry.get_sample_value('vllm:hisparse_host_cache_usage_perc', {'engine': '1'}) == .25
    assert registry.get_sample_value('vllm:hisparse_pending_page_transfers', {'engine': '1'}) == 4
    assert registry.get_sample_value('vllm:hisparse_cache_misses_total', {'engine': '0'}) == 0


def test_hisparse_facade_keeps_legacy_metrics_disabled(facade, monkeypatch):
    monkeypatch.delenv('VLLM_HCU_HISPARSE_ALIGNMENT', raising=False)
    config = NS(kv_transfer_config=None)
    assert facade.build_kv_connector_stats() is None
    assert facade.build_prom_metrics(config, {}, [], {}) is None
