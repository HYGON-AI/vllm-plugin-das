"""CPU operator semantics and wrapper ABI; no device compilation or execution."""
import inspect
import pytest
import torch
from vllm_hcu.hisparse.triton import get_impl, cache_ops
from vllm_hcu.hisparse.triton import reference, kernels


def resolver(indices=None):
    ids=torch.tensor([[0,1,0,-1],[2,1,3,-1]],dtype=torch.int32) if indices is None else torch.tensor(indices,dtype=torch.int32)
    n,k=ids.shape
    return dict(host_cache=torch.arange(80,dtype=torch.uint8).view(20,4),
        hot_cache=torch.zeros(4,2,4,dtype=torch.uint8), hot_block_table=torch.tensor([[1,2]],dtype=torch.int32),
        global_indices=ids,hot_indices=torch.full_like(ids,-99),
        device_global_indices=torch.full((2,4),-1,dtype=torch.int32),
        lru_slots=torch.arange(4,dtype=torch.int16).repeat(2,1),request_state_indices=torch.tensor([1],dtype=torch.int32),
        region_stride=4,max_union_rows=4,stats=torch.zeros(2,dtype=torch.uint64),attention_indices=torch.full_like(ids,-99),
        attention_block_stride=4,request_ids=torch.zeros(n,dtype=torch.int32),
        source_block_table=torch.tensor([[1,2,3]],dtype=torch.int32),source_block_size=2,
        valid_counts=torch.full((n,),-99,dtype=torch.int32),swap_host_physical_rows=torch.full_like(ids,-99),
        swap_device_physical_rows=torch.full_like(ids,-99),swap_counts=torch.full((n,),-99,dtype=torch.int32),
        resident_block_table=None,resident_block_size=0,num_valid_rows=torch.tensor([n],dtype=torch.int32))


@pytest.mark.parametrize('impl',['torch','auto','triton'])
def test_resolver_union_speculation_first_reference_order_and_byte_copy(impl):
    if impl=='triton' and kernels.triton is None:
        with pytest.raises(NotImplementedError): get_impl('resolve_residency',implementation=impl)
        return
    a=resolver(); get_impl('resolve_residency',implementation=impl)(**a)
    assert a['hot_indices'].tolist()==[[2,3,2,-1],[4,3,5,-1]]
    assert a['attention_indices'].tolist()==[[4,5,4,-1],[8,5,9,-1]]
    assert a['valid_counts'].tolist()==[3,3]
    assert a['swap_counts'].tolist()==[4,0]
    assert a['swap_host_physical_rows'][0].tolist()==[2,3,4,5]
    assert a['swap_device_physical_rows'][0].tolist()==[2,3,4,5]
    assert a['device_global_indices'].tolist()==[[-1]*4,[2,3,4,5]]
    assert a['stats'].tolist()==[2,4]
    get_impl('gather_compact',implementation=impl)(a['host_cache'],a['hot_cache'],a['swap_host_physical_rows'],
                                                a['swap_device_physical_rows'],a['swap_counts'])
    assert torch.equal(a['hot_cache'].view(-1,4)[2:6],a['host_cache'][2:6])


def test_existing_union_hits_survive_misses_and_lru_matches_hand_loop():
    a=resolver([[3,0,4,-1]])
    a['device_global_indices'][1]=torch.tensor([2,3,4,5])
    reference.resolve_residency(**a)
    assert a['hot_indices'].tolist()==[[5,2,3,-1]]
    assert a['lru_slots'][1].tolist()==[2,1,0,3]
    assert a['device_global_indices'][1].tolist()==[2,6,4,5]
    assert a['stats'].tolist()==[2,1]


def resident_resolver(case='resident'):
    a=resolver([[0,1,2,-1],[3,2,0,-1]])
    a['resident_block_table']=torch.tensor([[0,0,0],[3,4,5]],dtype=torch.int32)
    a['resident_block_size']=2
    a['device_global_indices'][1]=torch.tensor([2,3,4,5],dtype=torch.int32)
    a['lru_slots'][1]=torch.tensor([2,0,3,1],dtype=torch.int16)
    a['stats'][:]=torch.tensor([7,11],dtype=torch.uint64)
    if case=='host_hole':a['resident_block_table'][1,1]=0
    elif case=='padding':a['num_valid_rows'][0]=1
    elif case=='missing_state':a['request_state_indices'][0]=-1
    return a


@pytest.mark.parametrize('case',['resident','padding'])
def test_resident_only_union_preserves_hot_state_and_counts(case):
    a=resident_resolver(case)
    tags=a['device_global_indices'].clone(); lru=a['lru_slots'].clone()
    reference.resolve_residency(**a)
    assert a['hot_indices'][0].tolist()==[6,7,8,-1]
    assert a['hot_indices'][1].tolist()==([9,8,6,-1] if case=='resident' else [-1]*4)
    assert a['attention_indices'][0].tolist()==[12,13,16,-1]
    assert a['valid_counts'].tolist()==([3,3] if case=='resident' else [3,0])
    assert a['swap_counts'].tolist()==[0,0]
    assert a['stats'].tolist()==[7,11]
    assert torch.equal(a['device_global_indices'],tags)
    assert torch.equal(a['lru_slots'],lru)


@pytest.mark.parametrize('case',['resident','missing_state','padding_rows','invalid_positions','no_tables'])
def test_resolver_residency_and_invalid_masking(case):
    a=resolver([[0,1,-1,-1]])
    if case=='resident':
        a['resident_block_table']=torch.tensor([[0,0,0],[3,0,0]],dtype=torch.int32);a['resident_block_size']=2
        expected=[[6,7,-1,-1]]
    elif case=='missing_state':
        a['request_state_indices'][0]=-1; expected=[[-1]*4]
    elif case=='padding_rows':
        a['num_valid_rows'][0]=0; expected=[[-1]*4]
    elif case=='invalid_positions':
        a['global_indices'][0]=torch.tensor([-9,99,-1,6]); expected=[[-1]*4]
    else:
        a['source_block_table']=None; a['request_state_indices']=None
        a['request_ids']=None; a['num_valid_rows']=None; expected=[[2,3,-1,-1]]
    reference.resolve_residency(**a)
    assert a['hot_indices'].tolist()==expected
    if case=='resident':
        assert a['swap_counts'].tolist()==[0] and a['stats'].tolist()==[0,0]
        assert a['lru_slots'][1].tolist()==[0,1,2,3]


@pytest.mark.parametrize('bad',['union','lru','swap_tuple','counts','noncontiguous_requests'])
def test_resolver_bad_inputs_do_not_mutate_outputs(bad):
    a=resolver()
    if bad=='union': a['max_union_rows']=2
    if bad=='lru': a['lru_slots'][1]=torch.tensor([0,0,2,3])
    if bad=='swap_tuple': a['swap_counts']=None
    if bad=='counts': a['valid_counts']=torch.zeros(9,dtype=torch.int32)
    if bad=='noncontiguous_requests':
        a=resolver([[0],[0],[0]]);a['request_ids']=torch.tensor([0,1,0],dtype=torch.int32)
    before=a['hot_indices'].clone()
    with pytest.raises(ValueError): reference.resolve_residency(**a)
    assert torch.equal(a['hot_indices'],before)
    assert bool((a['device_global_indices']==-1).all())


@pytest.mark.parametrize('impl',['torch','auto'])
@pytest.mark.parametrize('dtype',[torch.uint8,torch.float16,torch.float32])
def test_gather_plan_mask_bounds_and_strided_page_bytes(impl,dtype):
    host=torch.arange(16).view(4,4).to(dtype)
    backing=torch.full((3,4,4),77,dtype=dtype)
    hot=backing[:,:2]  # page stride includes two padding rows
    source=torch.tensor([[0,2,99,-1,1]],dtype=torch.int32)
    dest=torch.tensor([[2,3,4,5,0]],dtype=torch.int32)
    mask=torch.tensor([[0,1,1,1,1]],dtype=torch.int32)
    get_impl('gather_plan',implementation=impl)(host,hot,source,dest,mask)
    assert bool((hot[1,0]==77).all())  # hit untouched
    assert torch.equal(hot[1,1].view(torch.uint8),host[2].view(torch.uint8))
    assert not bool(hot[2,0].any()) and bool((hot[2,1]==77).all())
    assert bool((backing[:,2:]==77).all())


@pytest.mark.parametrize('counts', [[-2],[0],[1],[99]])
def test_compact_count_clamping(counts):
    host=torch.arange(16).view(4,4)
    hot=torch.zeros(2,2,4,dtype=torch.int64)
    get_impl('gather_compact')(host,hot,torch.tensor([[0,1,2]]),torch.tensor([[0,1,2]]),torch.tensor(counts))
    n=max(0,min(3,counts[0]))
    assert torch.equal(hot.view(-1,4)[:n],host[:n])
    assert not bool(hot.view(-1,4)[n:].any())


@pytest.mark.parametrize('groups',[1,2,3])
def test_invalidation_uses_request_state_indirection_in_every_group(groups):
    dgi=torch.tensor([[[0,4,9],[0,4,9]]]*groups,dtype=torch.int32)
    get_impl('invalidate_written_slots')(dgi,torch.tensor([1,-1,0]),torch.tensor([0,2,1,-1,99,0]),
                                       torch.tensor([4,9,0,4,4,2**32]),2,3)
    assert dgi[0].tolist()==[[0,4,-1],[0,-1,9]]
    assert all(torch.equal(dgi[g],dgi[0]) for g in range(groups))


@pytest.mark.parametrize('name',['resolve_residency','invalidate_written_slots','gather_plan','gather_compact'])
def test_wrapper_signature_and_device_status_match_reference(name):
    assert inspect.signature(get_impl(name))==inspect.signature(getattr(reference,name))
    assert 'UNTESTED ON DEVICE' in get_impl(name).__doc__
    assert callable(getattr(cache_ops(),'hisparse_'+name))


def test_missing_triton_and_bad_dispatch_are_explicit(monkeypatch):
    monkeypatch.setattr(kernels,'triton',None)
    with pytest.raises(NotImplementedError): get_impl('gather_plan',implementation='triton')
    with pytest.raises(ValueError): get_impl('nonexistent')
    with pytest.raises(ValueError): get_impl('gather_plan',implementation='silent_gpu_fallback')
    host,hot=torch.ones(1,2),torch.zeros(1,1,2)
    get_impl('gather_plan')(host,hot,torch.tensor([[0]]),torch.tensor([[0]]),torch.tensor([[1]]))
    assert bool((hot==1).all())


def test_resolver_signature_matches_supplied_upstream_runtime_call():
    import ast
    from pathlib import Path
    p=Path('/pod/workspace/nw_night/20261124_k31_anomaly/reference/upstream_hisparse_latest/runtime.py')
    tree=ast.parse(p.read_text())
    call=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
              and n.func.attr=='hisparse_resolve_residency')
    assert len(call.args)==len(inspect.signature(reference.resolve_residency).parameters)==23


def test_backend_factory_is_flag_gated_and_cpu_event_fallback(monkeypatch):
    from vllm_hcu.hisparse.backend import HCUHiSparseBackend
    from vllm_hcu.hisparse.worker_state import CPUCompletionEvent, WorkerTransferTracker
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY',raising=False)
    with pytest.raises(NotImplementedError): HCUHiSparseBackend().create_cache_ops(None)
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY','1')
    assert callable(HCUHiSparseBackend().create_cache_ops(None).hisparse_gather_plan)
    event=CPUCompletionEvent(); tracker=WorkerTransferTracker()
    tracker.record_transfer_completion([1],event)
    assert tracker.take_transfer_updates()==([1],[])
    event.record()
    assert tracker.take_transfer_updates()==([],[1])


def test_cpu_protocol_cli_runs_both_groups_and_frees_every_slot(monkeypatch):
    from vllm_hcu.hisparse.integration.verify import run
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY','1')
    result=run()
    assert result['status']=='CPU_PROTOCOL_PASS' and result['device_validation'] is False
    assert result['copied_rows']==4 and result['freed_host_slots']==4
