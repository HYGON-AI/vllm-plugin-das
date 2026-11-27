import os
from types import SimpleNamespace
import pytest
import torch
from vllm_hcu.hisparse.integration.worker_patch import WorkerIntegration
from vllm_hcu.hisparse.sparse_gather import get_row_source


@pytest.fixture(autouse=True)
def enabled(monkeypatch):monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY','1')


@pytest.mark.parametrize('shape',['paged','column_strided','padded','flat'])
def test_lazy_registration_only_reads_requested_rows(shape,monkeypatch):
    base=torch.arange(80,dtype=torch.uint8)
    if shape=='paged': cache=base[:48].view(6,2,4)
    elif shape=='column_strided':cache=base[:48].view(6,8)[:,::2]
    elif shape=='padded':cache=base[:48].view(6,2,4)[::2]
    else:cache=base[:24]
    w=WorkerIntegration(block_size=2,host_capacity=8)
    original=torch.Tensor.copy_
    def no_copy(*a,**k):raise AssertionError('registration copied payload')
    with monkeypatch.context() as m:
        m.setattr(torch.Tensor,'copy_',no_copy)
        w.register_kv_caches({'layer':cache})
    assert w.caches['layer'] is cache and not w.host_views and get_row_source(cache) is None
    desc=w.layers['layer']
    ids=torch.tensor([0,1])
    try:
        if shape=='flat': w.request_rows('layer',ids,row_width=4)
        else:w.request_rows('layer',ids)
        expected=(cache.view(-1,4)[ids] if shape in ('flat','paged') else cache[0] if shape=='padded' else cache[ids])
        _,rows=get_row_source(cache).fetch(ids)
        assert torch.equal(rows,expected)
        assert set(w._valid_host['layer'])=={0,1}
    finally:w.close()


def test_unknown_layout_error_is_lazy_and_names_layer_shape_dtype():
    w=WorkerIntegration(block_size=2,host_capacity=4)
    cache=torch.zeros(2,2,2,2)
    w.register_kv_caches({'strange':cache})
    assert not w.host_views
    with pytest.raises(ValueError,match='strange.*shape=.*dtype='):
        w.request_rows('strange',torch.tensor([0]))
    w.close()


def test_empty_plan_does_not_touch_unknown_layout():
    from vllm_hcu.hisparse.connector_meta import HiSparseConnectorMetadata
    w=WorkerIntegration(block_size=2,host_capacity=4)
    w.register_kv_caches({'unknown':torch.zeros(2,2,2,2)})
    w.start_load_kv(HiSparseConnectorMetadata.empty())
    assert not w.host_views and w.build_connector_worker_meta() is None
    w.close()


@pytest.mark.skipif(os.environ.get('VLLM_HCU_TEST_HISPARSE_GPU')!='1',reason='explicit GPU opt-in')
def test_lazy_paged_cuda_registration_and_row_bytes(monkeypatch):
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    monkeypatch.setenv('VLLM_HCU_HISPARSE_DEVICE','1')
    cache=torch.arange(128,dtype=torch.uint8,device='cuda').view(8,2,8)[::2]
    w=WorkerIntegration(block_size=2,host_capacity=16)
    w.register_kv_caches({'paged':cache})
    assert not w.host_views and get_row_source(cache) is None
    try:
        ids=torch.tensor([0,1,4,5])  # physical stride includes omitted pages
        w.request_rows('paged',ids)
        source=get_row_source(cache)
        expected=torch.cat((cache[0],cache[1])).cpu()
        assert torch.equal(source.host_rows.view(torch.uint8),expected.view(torch.uint8))
    finally:w.close()


def test_flat_registration_derives_width_from_first_forward_view():
    from vllm_hcu.hisparse.sparse_gather import wrap_sparse_fwd
    raw=torch.arange(24,dtype=torch.uint8)
    w=WorkerIntegration(block_size=2,host_capacity=4)
    w.register_kv_caches({'flat':raw})
    assert w.layers['flat'].layout is None and not w.host_views
    def kernel(q,kv,indices,scale,**kwargs):return kv.reshape(-1,4)[indices[indices>=0]]
    try:
        output=wrap_sparse_fwd(kernel)(torch.zeros(1,1,4),raw.view(-1,1,4),torch.tensor([[2,3]]),1.0)
        assert torch.equal(output,raw.view(-1,4)[2:4])
        assert w.layers['flat'].width==4 and w._valid_host['flat']=={2,3}
    finally:w.close()


def test_unknown_forward_layout_reports_registered_layer():
    from vllm_hcu.hisparse.sparse_gather import wrap_sparse_fwd
    cache=torch.zeros(2,2,2,2,dtype=torch.uint8)
    w=WorkerIntegration(block_size=2,host_capacity=4)
    w.register_kv_caches({'unsupported_layer':cache})
    try:
        with pytest.raises(ValueError,match='unsupported_layer.*shape=.*dtype='):
            wrap_sparse_fwd(lambda *a,**k:None)(torch.zeros(1,1,2),cache,torch.tensor([[0]]),1.0)
    finally:w.close()
