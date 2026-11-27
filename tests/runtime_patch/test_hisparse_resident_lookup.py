from types import SimpleNamespace as NS
import pytest
import torch

from vllm_hcu.hisparse.triton.resident_lookup import resident_lookup


@pytest.mark.parametrize('valid',[0,1,2])
def test_hisparse_resident_lookup_masks_padding_null_states_and_pages(valid):
    indices=torch.tensor([[0,1,2,-1,99],[3,2,0,-1,99]],dtype=torch.int32)
    out=torch.full_like(indices,-99);counts=torch.full((2,),-99,dtype=torch.int32)
    resident_lookup(indices,torch.tensor([0,0]),torch.tensor([1]),
        torch.tensor([[0,0],[3,4]],dtype=torch.int32),torch.tensor([valid]),2,4,out,counts)
    expected=torch.tensor([[12,13,16,-1,-1],[17,16,12,-1,-1]],dtype=torch.int32)
    expected[valid:]=-1
    assert torch.equal(out,expected)
    assert counts.tolist()==[3 if valid>0 else 0,3 if valid>1 else 0]


def test_hisparse_resident_decode_eliminates_hot_work_and_follows_new_tables(monkeypatch):
    from vllm_hcu.hisparse.upstream.index_group import HiSparseMLAIndexGroup
    class Stream:
        def wait_stream(self,stream):pass
        def wait_event(self,event):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
    class Event:
        def record(self,stream):pass
    def forbidden(*a,**k):
        pytest.fail('resident decode must not resolve or stage hot rows')
    stream=Stream()
    runtime=NS(max_swap_rows=8,request_state_indices=torch.tensor([0]),
               hot=NS(attention_block_stride=4))
    cache=NS(all_context_pages_resident=True,num_decode_tokens=2,num_actual_tokens=2,
        runtime=runtime,view=NS(block_size=2),block_table=torch.tensor([[3,4]],dtype=torch.int32),
        swap_in=forbidden)
    group=object.__new__(HiSparseMLAIndexGroup)
    group.caches=[cache,cache];group.has_indexer=False
    group.physical_topk_indices=torch.full((2,4),-99,dtype=torch.int32)
    group.valid_topk_counts=torch.full((2,),-99,dtype=torch.int32)
    group.side_stream=stream;group.physical_topk_ready=Event()
    group._current_stream=lambda:stream
    metadata=NS(req_id_per_token=torch.tensor([0,0]),query_start_loc=torch.tensor([0,2]))
    indices=torch.tensor([[0,1,2,-1],[3,2,0,-1]],dtype=torch.int32)
    args=dict(block_stride_rows=None,return_valid_counts=True)
    first,counts=group.convert_logical_to_physical_topk(0,indices,metadata,**args)
    follower,_=group.convert_logical_to_physical_topk(1,indices,metadata,**args)
    assert follower.data_ptr()==first.data_ptr()
    assert first.tolist()==[[12,13,16,-1],[17,16,12,-1]] and counts.tolist()==[3,3]
    # A page reuse/rebind cannot leave the previous physical result cached.
    cache.block_table[0,0]=5
    first,_=group.convert_logical_to_physical_topk(0,indices,metadata,**args)
    assert first[0,:2].tolist()==[20,21]
    cache.all_context_pages_resident=False
    cache.source_block_table=torch.tensor([[1,2]],dtype=torch.int32)
    metadata.block_size=2
    marker=object();cache.swap_in=lambda *a,**k:marker
    assert group.convert_logical_to_physical_topk(0,indices,metadata,**args) is marker
