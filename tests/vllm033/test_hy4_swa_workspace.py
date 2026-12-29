# SPDX-License-Identifier: Apache-2.0
"""Physical-key address oracle for bounded SWA prefill workspaces."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def cpu_transfers(monkeypatch):
    from vllm.utils import torch_utils
    monkeypatch.setattr(torch_utils,'PIN_MEMORY',False)


def case(ends=(100000,103680,100000,103680), queries=(3,5,1,7), *, block_size=64):
    ids=np.arange(len(ends))//2
    width=(max(ends)+block_size-1)//block_size
    table=torch.tensor([[1+int(i)*10000+j for j in range(width)] for i in ids],dtype=torch.int32)
    common=NS(req_idx=ids,seq_lens_cpu_upper_bound=torch.tensor(ends,dtype=torch.int32),
        seq_lens=torch.tensor(ends,dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0,*np.cumsum(queries)],dtype=torch.int32),
        block_table_tensor=table,num_actual_tokens=sum(queries))
    builder=NS(_window_owned_kv=True,use_pcp=True,pcp_dcp_kv_gather=False,use_hisparse=False,
        device=torch.device('cpu'),vllm_config=NS(model_config=NS(max_model_len=327680),
        attention_config=NS(sparse_mla_prefill_workspace_factor=2)))
    metadata=NS(num_decodes=0,num_decode_tokens=0,num_prefills=len(ends))
    return builder,common,metadata


@pytest.mark.parametrize('ends,queries', [
    ((100000,103680,100000,103680),(3,5,1,7)),
    ((300000,306688,300000,306688),(3,5,1,7)),
    ((8,1000),(8,11)),
    ((4096,4160),(64,64)),
    ((8193,9001),(5,131)),
])
@pytest.mark.parametrize('block_size',[64,256])
def test_every_window_key_keeps_its_original_cache_address(ends,queries,block_size):
    from hcu_vllm_das.hy4_swa_workspace import build_window_pure_prefill

    builder,common,metadata=case(ends,queries,block_size=block_size)
    result=build_window_pure_prefill(builder,common,metadata,block_size=block_size)
    assert result is not None
    origins=result.hcu_swa_workspace_origins
    starts=result.prefill.workspace_starts
    chunk,=result.prefill.chunks
    assert (starts>=0).all() and (origins%block_size==0).all()
    assert chunk.chunk_tot_seqlen==sum(end-int(origin) for end,origin in zip(ends,origins))
    assert chunk.chunk_tot_seqlen<sum(ends)
    assert chunk.tokens_slice==slice(0,sum(queries))
    token=0
    for row,(end,qlen) in enumerate(zip(ends,queries)):
        origin=int(origins[row]);start=int(starts[row])
        for position in range(end-qlen,end):
            keys=torch.arange(max(0,position-511),position+1,dtype=torch.long)
            relative=keys-origin
            assert (relative>=0).all() and (relative<chunk.seq_lens[row]).all()
            actual=chunk.block_table[row,relative//block_size]*block_size+relative%block_size
            expected=common.block_table_tensor[row,keys//block_size]*block_size+keys%block_size
            assert torch.equal(actual,expected)
            assert result.prefill.request_ids[token]==row
            assert start+int(relative.max())<chunk.chunk_tot_seqlen
            token+=1
    assert token==common.num_actual_tokens


@pytest.mark.parametrize('mode', ['not_window','no_pcp','dcp','hisparse','decode',
    'padding_decode','missing_ids','zero_query','table_too_short','no_savings'])
def test_declined_layout_does_not_allocate_device_metadata(monkeypatch,mode):
    from hcu_vllm_das.hy4_swa_workspace import build_window_pure_prefill
    from vllm.utils import torch_utils

    builder,common,metadata=case()
    if mode=='not_window':builder._window_owned_kv=False
    elif mode=='no_pcp':builder.use_pcp=False
    elif mode=='dcp':builder.pcp_dcp_kv_gather=True
    elif mode=='hisparse':builder.use_hisparse=True
    elif mode=='decode':metadata.num_decodes=metadata.num_decode_tokens=1
    elif mode=='padding_decode':metadata.num_decodes=1
    elif mode=='missing_ids':common.req_idx=None
    elif mode=='zero_query':common.query_start_loc_cpu[1]=0
    elif mode=='table_too_short':common.block_table_tensor=common.block_table_tensor[:,:2]
    else:builder,common,metadata=case((8,16),(3,5))
    monkeypatch.setattr(torch_utils,'async_tensor_h2d',lambda *a,**kw:pytest.fail('allocated device metadata'))
    assert build_window_pure_prefill(builder,common,metadata) is None


def test_published_origins_keep_their_address_and_reset_for_native_fallback():
    from hcu_vllm_das.hy4_swa_workspace import build_window_pure_prefill, publish_window_origins

    builder,common,metadata=case()
    builder._hcu_swa_origins_buffer=torch.full((32,),-7,dtype=torch.int32)
    expected=build_window_pure_prefill(builder,common,metadata)
    original_origins=expected.hcu_swa_workspace_origins.clone()
    bounded=publish_window_origins(builder,common,expected)
    pointer=bounded.hcu_swa_workspace_origins.data_ptr()
    assert pointer==builder._hcu_swa_origins_buffer.data_ptr()
    assert torch.equal(bounded.hcu_swa_workspace_origins,original_origins)
    native=publish_window_origins(builder,common,NS())
    assert native.hcu_swa_workspace_origins.data_ptr()==pointer
    assert not native.hcu_swa_workspace_origins.any()
    assert builder._hcu_swa_origins_buffer[4:].tolist()==[-7]*28


@pytest.mark.parametrize('bad',['capacity','rows'])
def test_invalid_published_origins_fail_before_indexing(bad):
    from hcu_vllm_das.hy4_swa_workspace import publish_window_origins

    builder,common,_=case()
    builder._hcu_swa_origins_buffer=torch.zeros(2 if bad=='capacity' else 32,dtype=torch.int32)
    extra=NS(hcu_swa_workspace_origins=torch.zeros(1,dtype=torch.int32))
    with pytest.raises(ValueError):publish_window_origins(builder,common,extra)


@pytest.mark.parametrize('block_size',[64,256])
def test_experiment_allocates_stable_storage_only_when_explicitly_enabled(monkeypatch,block_size):
    from hcu_vllm_das.hy4_swa_workspace import configure_window_workspace
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

    builder,_,_=case();builder._hcu_pcp_bf16_prefill=True
    spec=SlidingWindowMLASpec(block_size=block_size,num_kv_heads=1,head_size=576,
        dtype=torch.uint8,cache_dtype_str='fp8_ds_mla',state_content_bytes=656,sliding_window=512)
    config=NS(scheduler_config=NS(max_num_batched_tokens=10240,max_num_seqs=64),
        parallel_config=NS(prefill_context_parallel_size=4))
    flag='HCU_HY4_FLASH_EXPERIMENTAL_SWA_WINDOW_WORKSPACE'
    monkeypatch.delenv(flag,raising=False)
    configure_window_workspace(builder,spec,config,'cpu')
    assert builder._hcu_swa_origins_buffer is None
    monkeypatch.setenv(flag,'1')
    configure_window_workspace(builder,spec,config,'cpu')
    assert builder._hcu_swa_origins_buffer.numel()==10240+2*64*4
    assert builder._hcu_swa_workspace_block_size==block_size
    assert not builder._hcu_swa_origins_buffer.any()
    for name,value in [('use_hisparse',True),('_hcu_pcp_bf16_prefill',False)]:
        previous=getattr(builder,name);setattr(builder,name,value)
        with pytest.raises(ValueError,match='requires'):configure_window_workspace(builder,spec,config,'cpu')
        setattr(builder,name,previous)
    monkeypatch.setenv(flag,'yes')
    with pytest.raises(ValueError,match='0 or 1'):configure_window_workspace(builder,spec,config,'cpu')


@pytest.mark.parametrize('mode',['window','missing_layer','wrong_indexer','wrong_window'])
@pytest.mark.parametrize('block_size',[64,256])
def test_promoted_allocation_requires_each_actual_window_indexer(monkeypatch,mode,block_size):
    from hcu_vllm_das.hy4_swa_workspace import configure_window_workspace
    from hcu_vllm_das.models.hy_v4_flash.swa import FlashWindowIndexer
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_SWA_WINDOW_WORKSPACE','1')
    builder,_,_=case();builder._hcu_pcp_bf16_prefill=True
    spec=MLAAttentionSpec(block_size=block_size,num_kv_heads=1,head_size=576,
        dtype=torch.uint8,cache_dtype_str='fp8_ds_mla',state_content_bytes=656)
    indexer=FlashWindowIndexer(512,torch.empty((1,2048),dtype=torch.int32),'layer')
    layers={'layer':NS(indexer=indexer)}
    if mode=='missing_layer':layers={}
    elif mode=='wrong_indexer':layers['layer'].indexer=NS(window=512)
    elif mode=='wrong_window':indexer.window=256
    config=NS(scheduler_config=NS(max_num_batched_tokens=16384,max_num_seqs=16),
        parallel_config=NS(prefill_context_parallel_size=4),
        compilation_config=NS(static_forward_context=layers))
    if mode=='window':
        configure_window_workspace(builder,spec,config,'cpu',layer_names=['layer'])
        assert builder._hcu_swa_origins_buffer is not None
    else:
        with pytest.raises(ValueError):configure_window_workspace(builder,spec,config,'cpu',layer_names=['layer'])
