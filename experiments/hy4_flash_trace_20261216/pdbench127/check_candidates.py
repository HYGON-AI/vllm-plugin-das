"""Test the ownership seam and the reviewed CPU helper functions without HCU use."""
import ast
from functools import wraps
from pathlib import Path
from types import CellType, FunctionType, SimpleNamespace as NS
import os
import sys
from unittest.mock import Mock, patch

src = Path(__file__).resolve().parents[3]/'adapter_extension/src'
sys.path.insert(0, str(src))
from hcu_vllm_das.models.hy_v4_flash import deepep1536_phase as phase
from hcu_vllm_das.models.hy_v4_flash import flash_dp_metadata as md
from hcu_vllm_das.models.hy_v4_flash import packed_ids


def refs():
    p=src/'hcu_vllm_das/hy4_dp_metadata.py'
    tree=ast.parse(p.read_text())
    nodes=[x for x in tree.body if getattr(x,'name','') in ('_copy','_bind_native','_GroupProxy')]
    env=dict(FunctionType=FunctionType,CellType=CellType)
    exec(compile(ast.Module(nodes,[]), str(p),'exec'),env)
    return env['_GroupProxy'],env['_bind_native']


group=NS(world_size=16,rank_in_group=3,cpu_all_reduce_=lambda x: ('native',x))


def get_dp_group():
    return group


def sync_cudagraph_and_dp_padding(x):
    return get_dp_group().cpu_all_reduce_(x)


def dispatch_cg_and_sync_dp(x):
    return sync_cudagraph_and_dp_padding(x)


def decorate(fn):
    @wraps(fn)
    def call(*a,**kw):
        return fn(*a,**kw)
    return call


class Runner:
    dp_size,dp_rank=16,3

    def prepare_inputs(self,scheduler_output,batch_req_state,batch_desc,num_active_loras):
        return NS(num_reqs=scheduler_output)

    @decorate
    def execute_model(self,scheduler_output,intermediate_tensors=None,dummy_run=False,
                      skip_attn_for_dummy_run=False,is_profile=False,context_len=0,
                      valid_dummy_state_slots=False,randomize_inputs=False):
        if not dummy_run:
            self.prepare_inputs(scheduler_output,None,None,0)
        return dispatch_cg_and_sync_dp(scheduler_output),phase.is_active()


def check_bind():
    parallel=NS(enable_expert_parallel=True,data_parallel_backend='mp',enable_elastic_ep=False,
                enable_dbo=False,nnodes=1,data_parallel_size=16,data_parallel_size_local=16,
                tensor_parallel_size=1,pipeline_parallel_size=1,prefill_context_parallel_size=1,
                decode_context_parallel_size=1)
    model=NS(hf_text_config=NS(model_type='hy_v4_flash',flash_deepep_native1536=True))
    cfg=NS(use_v2_model_runner=True,parallel_config=parallel,model_config=model)
    assert md.supported(cfg)
    for name,value in [('data_parallel_size',8),('data_parallel_size_local',8),('enable_elastic_ep',True),
                       ('tensor_parallel_size',2),('enable_expert_parallel',False),('nnodes',2),('enable_dbo',True)]:
        with patch.object(parallel,name,value):
            assert not md.supported(cfg)
    packet=NS(all_reduce_=lambda v:('shm',v))
    lib=NS(create_transport=Mock(return_value=packet))
    proxy,bind=refs()
    def compose(runner,fn,config):
        return md.bind_transport(runner,fn,sys.modules[__name__],lib,proxy,bind)[0]
    for use,available in [(True,True),(False,True),(True,False)]:
        lib.create_transport.reset_mock()
        lib.create_transport.return_value=packet if available else None
        worker=Runner()
        with patch.dict(os.environ,{'HCU_HY4_FLASH_DP_METADATA_SHM':str(int(use))}),patch.object(md,'compose',compose):
            phase.bind_runner(worker,Runner,config=cfg)
            phase.bind_runner(worker,Runner,config=cfg)
            for n,dummy,profile,active in [(0,True,False,False),(0,True,True,True),(1,False,False,True),(0,False,False,False)]:
                assert worker.execute_model(n,dummy_run=dummy,is_profile=profile)==(('shm' if use and available else 'native',n),active)
            if use:
                lib.create_transport.assert_called_once_with(group,112)
            else: lib.create_transport.assert_not_called()
        assert dispatch_cg_and_sync_dp(3)==('native',3)
    bad=Runner()
    bad.dp_rank=2
    try:
        compose(bad,bad.execute_model,cfg)
    except RuntimeError:
        pass
    else: raise AssertionError('topology mismatch')
    print('PASS Flash native1536 hook, dummy / empty / profile / real rows, bootstrap fallback, ownership and topology')


def check_p():
    worker=NS()
    modules={'vllm.logger':NS(init_logger=Mock()),'vllm.v1.worker.gpu.model_runner':NS(GPUModelRunner=NS)}
    parallel=NS(prefill_context_parallel_size=16,data_parallel_size=1,tensor_parallel_size=1,enable_expert_parallel=True)
    cfg=NS(use_v2_model_runner=True,parallel_config=parallel,model_config=NS(hf_text_config=NS(model_type='hy_v4_flash')))
    ctx=NS(vllm_config=cfg,worker=NS(model_runner=worker))
    with patch.dict(sys.modules,modules),patch.object(packed_ids,'bind_packed_ids',return_value=True) as bind:
        packed_ids._bind_prefill(ctx)
        for key,val in [('prefill_context_parallel_size',8),('data_parallel_size',16),('tensor_parallel_size',4),('enable_expert_parallel',False)]:
            with patch.object(parallel,key,val):
                packed_ids._bind_prefill(ctx)
        bind.assert_called_once_with(worker)
    print('PASS PCP16 prefill registration guard')


if __name__=='__main__':
    check_bind()
    check_p()
