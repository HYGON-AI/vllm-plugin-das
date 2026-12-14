# SPDX-License-Identifier: Apache-2.0
"""Offline combined attention implementation; caller must omit its outer gate."""
import ast
import os
import inspect
import textwrap
import torch
from .low_latency_qsa_merge_gate_candidate import make_launch, reference_gate


def make_combination(original):
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
    fn=tree.body[0]
    fn.decorator_list=[]
    fn.args.kwonlyargs.append(ast.arg(arg='gate'))
    fn.args.kw_defaults.append(None)
    counts={'clear':0,'call':0,'import':0}
    for i,node in enumerate(fn.body):
        if isinstance(node,ast.Expr) and ast.unparse(node)=='output.zero_()':
            fn.body[i]=ast.parse('if output.shape[0] > num_tokens:\n    output[num_tokens:].zero_()').body[0]
            counts['clear']+=1
        if isinstance(node,ast.ImportFrom) and node.module in ('ops.qsa', 'vllm.models.qwen4_exp.amd.ops.qsa'):
            assert [x.name for x in node.names]==['qsa_sparse_paged_attention']
            fn.body[i]=ast.Pass();counts['import']+=1
    for node in ast.walk(fn):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='qsa_sparse_paged_attention':
            node.func.id='_attend_with_gate'
            node.args.append(ast.parse('gate[:num_tokens]',mode='eval').body);counts['call']+=1
    assert counts=={'clear':1,'call':1,'import':1},counts
    ast.fix_missing_locations(tree)
    launch=make_launch()
    def attend(q,k,v,ids,table,req,out,gate):
        if q.shape[0]>=1024 and os.getenv('HCU_QWEN4_QSA_G12_GATE_FUSED','0')=='1':
            from .low_latency_qsa_native_g12_gated import try_launch
            result=try_launch(q,k,v,ids,table,req,out,gate)
            if result is not None:
                return result
            from .low_latency_qsa_prefill_union import launch as original_union
            original_union(q,k,v,ids,table,req,out,False)
            return reference_gate(out,gate,out)
        bn,ns=(32,32) if q.shape[0]==1 else (64,16)
        return launch(q,k,v,ids,table,req,gate,out,bn=bn,ns=ns)
    namespace=dict(original.__globals__,_attend_with_gate=attend)
    exec(compile(tree,__file__,'exec'),namespace)
    rewritten=namespace[fn.name]

    def combined(impl,layer,query,kv_cache,metadata,output,*,token_to_req,gate):
        n=metadata.num_actual_tokens
        selected=(0<=n<=4 or (1024<=n<=16384
            and os.getenv('HCU_QWEN4_QSA_G12_GATE_FUSED','0')=='1'))
        supported=(impl.octave_fmt is None and selected
            and query.ndim==output.ndim==gate.ndim==3
            and query.shape[1:]==output.shape[1:]==gate.shape[1:]==(16,256)
            and query.shape[0]>=n and output.shape==gate.shape and output.shape[0]>=n
            and query.dtype==output.dtype==gate.dtype==torch.bfloat16
            and query.device==output.device==gate.device and query.is_cuda
            and output.stride(-1)==gate.stride(-1)==1)
        if supported:
            return rewritten(impl,layer,query,kv_cache,metadata,output,token_to_req=token_to_req,gate=gate)
        original(impl,layer,query,kv_cache,metadata,output,token_to_req=token_to_req)
        reference_gate(output,gate,output)
        return output
    combined.rewritten_source=ast.unparse(tree)
    return combined
