from types import SimpleNamespace
import pytest
import torch
from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.types import SparseKVResidencyUpdate, SparseKVPageTransfer, SparseKVOffloadCommand
from vllm_hcu.hisparse.integration.runtime_state import RuntimeState
from vllm_hcu.hisparse.integration.worker_patch import WorkerIntegration
from vllm_hcu.hisparse.integration.manager_patch import bind_resident_blocks
from vllm_hcu.hisparse.integration.attention_patch import prepare_group
from vllm_hcu.hisparse.integration.data_movement import apply_device_transfers
from vllm_hcu.hisparse.runtime import PagedCacheView
from vllm_hcu.hisparse.device_adapter import PackedRowLayout
from vllm_hcu.hisparse.connector_meta import HiSparseConnectorMetadata


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY','1')


def state(groups=2):
    return RuntimeState(num_resident_groups=groups,max_num_reqs=3,max_pages=4,block_size=2)


def test_persistent_rows_batch_indirection_and_atomic_updates():
    s=state(); s.admit('b'); s.admit('a')
    assert s.bind_requests(['a','b']).tolist()==[1,0,-1]
    s.update({'a':SparseKVResidencyUpdate([2],([3],[7]))},['a','b'])
    assert s.residency[:,1,2].tolist()==[3,7]
    before=s.residency.clone()
    with pytest.raises(ValueError):
        s.update({'a':SparseKVResidencyUpdate([0],([1],[2])),
                  'b':SparseKVResidencyUpdate([99],([1],[2]))},['a','b'])
    assert torch.equal(before,s.residency)
    s.free('a'); assert s.admit('c')==1
    assert not bool(s.residency[:,1].any()) and bool((s.host_row_ids[1]==-1).all())


@pytest.mark.parametrize('groups',[1,2,3])
def test_coordinator_snapshot_ownership_and_null_encoding(groups):
    c=HiSparseCoordinator(block_size=2,resident_capacity=3,host_capacity=8,num_resident_groups=groups)
    c.register_request('r',2,resident_pages=(1,))
    s=state(groups).sync(c); snap=s.snapshot(['r'])
    assert snap.residency.shape==(groups,3,4)
    assert snap.host_row_ids[0].tolist()==[0,1,2,3,-1,-1,-1,-1]
    assert s.source_block_table(['r']).tolist()==[[1,2,0,0]]
    host=torch.arange(16).view(8,2)
    padded=s.host_rows_with_null(host)
    assert torch.equal(padded[2:4],host[:2])
    c.free('r'); s.sync(c)
    assert not s.rows and not bool(s.residency.any())
    assert snap.host_row_ids[0,0]==0  # detached metadata remains unchanged


@pytest.mark.parametrize('bad',['groups','rows','pages','block'])
def test_bad_runtime_geometry(bad):
    args=dict(num_resident_groups=1,max_num_reqs=1,max_pages=2,block_size=2)
    args[dict(groups='num_resident_groups',rows='max_num_reqs',pages='max_pages',block='block_size')[bad]]= -1
    with pytest.raises(ValueError): RuntimeState(**args)


def test_actual_resident_binding_is_atomic_and_lease_safe():
    c=HiSparseCoordinator(block_size=2,resident_capacity=3,host_capacity=4,num_resident_groups=2)
    c.register_request('r',2)
    bind_resident_blocks(c,'r',([3,0],[2,0]))
    assert c.planners['r'].residency_update().block_ids==([3,0],[2,0])
    c.planners['r'].leases.acquire(0,step=1)
    with pytest.raises(RuntimeError): bind_resident_blocks(c,'r',([1,0],[1,0]))
    assert c.manager.resident_groups[0].page_to_slot['r',0]==3
    c.release_lease('r',0)
    with pytest.raises(ValueError): bind_resident_blocks(c,'r',([3,1],[2,0]))
    assert ('r',1) not in c.manager.resident.page_to_slot


def test_group_gather_uses_each_groups_distinct_table():
    layouts=[]
    for offset in (0,50):
        raw=torch.arange(32,dtype=torch.uint8)+offset
        view=PagedCacheView.bind(raw,dtype=torch.uint8,row_width=4,byte_offset=0,block_stride=8,num_blocks=4,block_size=2)
        layouts.append(PackedRowLayout.from_paged_view(view,'fp8_ds_mla'))
    result=prepare_group(layouts,torch.tensor([[0,1,-1]]),torch.tensor([0]),
        [torch.tensor([[1]]),torch.tensor([[3]])],block_size=2)
    for layer,block,l in zip(result,(1,3),layouts):
        assert torch.equal(layer.cache.reshape(-1,4)[layer.indices[0,:2]],l.pages[block])
    assert result[0].global_ids.tolist()!=result[1].global_ids.tolist()


def test_worker_snapshot_copies_layers_by_group_before_completion():
    c=HiSparseCoordinator(block_size=2,resident_capacity=2,host_capacity=4,num_resident_groups=2)
    c.register_request('r',2)
    meta=c.plan_step({'r':[0]}); meta.runtime_state=state().sync(c).snapshot()
    w=WorkerIntegration(block_size=2,host_capacity=4)
    a=torch.arange(24,dtype=torch.uint8).view(6,4); b=a.clone()+50
    w.register_kv_caches({'a':a,'b':b}); w.set_layer_groups({'a':0,'b':1})
    w.request_rows('a',torch.tensor([0,1])); w.request_rows('b',torch.tensor([0,1]))
    try:
        expected=(w.host_views['a'][:2].clone(),w.host_views['b'][:2].clone())
        w.start_load_kv(meta)
        assert torch.equal(a[2:4],expected[0]) and torch.equal(b[2:4],expected[1])
        assert w.build_connector_worker_meta().completed_transfer_counts=={1:1}
        assert w.runtime_state.request_ids==('r',)
    finally: w.close()


def test_device_movement_has_tested_cpu_fallback_and_explicit_device_rejection():
    h,r=torch.ones(4,2),torch.zeros(4,2)
    t=SparseKVPageTransfer(1,0,(1,),True)
    assert apply_device_transfers(h,r,[t],{1:'r'},block_size=2).copied_rows==2
    with pytest.raises(NotImplementedError):
        apply_device_transfers(h,SimpleNamespace(device=SimpleNamespace(type='cuda')),[t],{1:'r'},block_size=2)


def test_group_flag_off_identity(monkeypatch):
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    poison=object()
    assert prepare_group(poison,poison,poison,poison,block_size=poison)==(poison,poison)


def test_registered_worker_context_is_consumed_by_installed_gather_and_refreshed():
    from vllm_hcu.hisparse.sparse_gather import wrap_sparse_fwd
    from vllm_hcu.hisparse.integration.attention_patch import layer_context
    from vllm_hcu.hisparse.submission import Deferred
    c=HiSparseCoordinator(block_size=2,resident_capacity=2,host_capacity=4)
    c.register_request('r',1,resident_pages=(0,))
    meta=c.plan_step({'r':[0]}); meta.runtime_state=state(1).sync(c).snapshot()
    cache=torch.arange(24,dtype=torch.uint8).view(6,4)
    worker=WorkerIntegration(block_size=2,host_capacity=4)
    worker.register_kv_caches({'layer':cache})
    def fake(q,kv,indices,sm_scale,**kwargs):
        return kv.reshape(-1,4)[indices[indices>=0]].clone()
    wrapped=wrap_sparse_fwd(fake)
    try:
        worker.start_load_kv(meta)
        cache.add_(1); worker.save_kv_layer('layer',cache)
        result=wrapped(torch.zeros(1,1,4),cache,torch.tensor([[2,3]]),1.0)
        assert torch.equal(result,cache[2:4])
        meta.blocked_pages={'r':(0,)}
        assert isinstance(wrapped(None,cache,None,1.0),Deferred)
    finally: worker.close()
    assert layer_context(cache) is None


def test_worker_runtime_failure_keeps_all_layers_and_completions_unchanged():
    from dataclasses import replace
    c=HiSparseCoordinator(block_size=2,resident_capacity=2,host_capacity=4)
    c.register_request('r',1)
    meta=c.plan_step({'r':[0]}); meta.runtime_state=state(1).sync(c).snapshot()
    worker=WorkerIntegration(block_size=2,host_capacity=4)
    a,b=torch.ones(6,2),torch.ones(4,2)*2
    worker.register_kv_caches({'a':a,'b':b})
    before=(a.clone(),b.clone())
    meta.command=SparseKVOffloadCommand([replace(meta.command.page_transfers[0],resident_block_ids=(2,))])
    try:
        with pytest.raises(ValueError): worker.start_load_kv(meta)
        assert torch.equal(a,before[0]) and torch.equal(b,before[1])
        assert worker.build_connector_worker_meta() is None
    finally: worker.close()


def test_worker_mirrors_nonidentity_resident_ids_into_owned_host_slots():
    c=HiSparseCoordinator(block_size=2,resident_capacity=3,host_capacity=4,num_resident_groups=2)
    c.register_request('r',1)
    bind_resident_blocks(c,'r',([3],[2]))
    meta=c.plan_step({'r':[0]}); meta.runtime_state=state().sync(c).snapshot()
    worker=WorkerIntegration(block_size=2,host_capacity=4)
    a=torch.arange(32,dtype=torch.uint8).view(8,4); b=a.clone()+50
    worker.register_kv_caches({'a':a,'b':b}); worker.set_layer_groups({'a':0,'b':1})
    try:
        worker.start_load_kv(meta)
        assert torch.equal(worker.host_views['a'][:2],a[6:8])
        assert torch.equal(worker.host_views['b'][:2],b[4:6])
        a[6:8].add_(7); worker.save_kv_layer('a',a)
        assert torch.equal(worker.host_views['a'][:2],a[6:8])
        assert set(worker._row_maps['a'])=={6,7}  # no unowned/null-row aliases
    finally: worker.close()


def test_hot_state_generation_invalidates_reused_same_request_id():
    from vllm_hcu.hisparse.integration.runtime_state import HotIndexGroup
    s=state(1); s.admit('r')
    hot=HotIndexGroup(num_groups=1,state_rows=3,region_stride=2,max_query_rows=1,top_k=2)
    first=s.snapshot(); hot.bind(first)
    hot.device_global_indices[0,0]=torch.tensor([8,9])
    hot.lru_slots[0,0]=torch.tensor([1,0])
    hot.bind(first)
    assert hot.device_global_indices[0,0].tolist()==[8,9]
    s.free('r'); s.admit('r'); second=s.snapshot()
    assert not torch.equal(first.state_generations,second.state_generations)
    hot.bind(second)
    assert hot.device_global_indices[0,0].tolist()==[-1,-1]
    assert hot.lru_slots[0,0].tolist()==[0,1]
