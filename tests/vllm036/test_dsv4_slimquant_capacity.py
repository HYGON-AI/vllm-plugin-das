"""Replay the actual post-load body with explicit CPU leaf doubles."""
import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as S
import pytest

@pytest.mark.parametrize("tokens",[None,0,5])
@pytest.mark.parametrize("graph_mode",[0,1])
def test_auto_postload_without_speculation(tokens,graph_mode):
    path=Path(__file__).resolve().parents[2]/"adapter_extension/src/hcu_vllm_das/moe/dsv4_slimquant.py"
    tree=ast.parse(path.read_text())
    method=next(n for c in tree.body if isinstance(c,ast.ClassDef)
                for n in c.body if isinstance(n,ast.FunctionDef) and n.name=="process_weights_after_loading")
    method.decorator_list=[]
    @dataclass
    class Parallel:all2all_backend:str="deepep_auto"
    @dataclass
    class Moe:
        moe_parallel_config:Parallel
        max_num_tokens:int=100
    buffer=object();calls=[]
    def prepare(m,*args,**kwargs):
        calls.append(m)
        return S(buffer=buffer,num_dispatchers=lambda:8)
    def auto(ht,ll,w1,w2,capacity,**kwargs):
        return S(capacity=capacity,**kwargs)
    from hcu_vllm_das.moe.deepep_auto import prepare_w4a8_pair
    ns=dict(prepare_w4a8_pair=prepare_w4a8_pair,make_prepare=prepare,
            HcuCTContiguousExperts=lambda *a:S(),
            HcuCTMaskedExperts=lambda *a:S(),
            FusedMoEKernel=lambda *a:S(),DeepEPAutoKernel=auto,
            CUDAGraphMode=S(NONE=0))
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),"exec"),ns)
    packed=[]
    obj=S(_failed=False,_pro_tp16=False,_weights=S(state="loaded",bundle=S(w1=object(),w2=object()),
          views=object(),pack=lambda op:packed.append(True)),_ops=object(),
          _backend="deepep_auto",moe=Moe(Parallel()),
          _config=S(scheduler_config=S(max_num_seqs=17),
              speculative_config=None if tokens is None else S(num_speculative_tokens=tokens),
              compilation_config=S(cudagraph_mode=graph_mode)),
          get_fused_moe_quant_config=lambda layer:S())
    ns["process_weights_after_loading"](obj,S(_expert_routing_tables=lambda:None))
    assert not obj._failed and packed==[True]
    assert obj.moe_kernel.capacity==17*(1+(tokens or 0))
    assert calls[0].max_num_tokens==obj.moe_kernel.capacity
    assert obj.moe_kernel.full_decode_only==(graph_mode!=0)
