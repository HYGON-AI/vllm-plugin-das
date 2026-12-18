"""Offline check of the staged forward hooks through the actual wheel's Python signatures.

Use CPU math for both scorers. No HCU extension is imported or executed here.
"""
import argparse
import ast
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import zipfile

import torch
import torch.nn.functional as F


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def wrapper(wheel, op):
    with zipfile.ZipFile(wheel) as z:
        source=z.read('deepgemm/paged_mqa_logits.py')
        check(sha256(source).hexdigest()=='95819df7ded0585f8fd3bb309ade0ee3c5a35b3354dd60418cd76e0fcced9115',
              'unreviewed DeepGEMM Python wrapper')
    node=ast.parse(source)
    names=['get_paged_mqa_logits_metadata','fp8_fp4_paged_mqa_logits']
    node.body=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name in names]
    from typing import Optional
    ns=dict(torch=torch,Optional=Optional,op=op)
    exec(compile(node,'wheel_wrapper','exec'),ns)
    return tuple(ns[k] for k in names)


def forward(model, ns):
    """Replay the actual score and expand region after Q rotation and FWHT."""
    source=ast.parse((model/'compressed_indexer.py').read_text())
    cls=next(c for c in source.body if getattr(c,'name',None)=='FlashCompressedIndexer')
    fn=next(c for c in cls.body if getattr(c,'name',None)=='forward')
    split=next(i for i,x in enumerate(fn.body) if 'quant_q, scales_q = fwht_quantize(' in ast.unparse(x))
    staged=ast.parse('def replay(self,quant_q): pass')
    staged.body[0].body=fn.body[split+1:]
    ops=ast.parse((model/'indexpool_ops.py').read_text())
    names={'_expand_groups_torch','expand_groups','select_groups','_fwht_quantize_torch'}
    ops.body=[x for x in ops.body if isinstance(x,ast.FunctionDef) and x.name in names]
    for n in ops.body:
        n.body=[x for x in n.body if not isinstance(x,ast.ImportFrom)]
    exec(compile(ops,'indexpool_ops','exec'),ns)
    exec(compile(staged,'staged_score','exec'),ns)
    return ns['replay']


def run(model, wheel, width, step=None):
    torch.manual_seed(412)
    spec=importlib.util.spec_from_file_location('dgmqa',model/'indexpool_deepgemm.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows=9
    cols=width//64
    upper=torch.tensor([0,64,511,512,width-10,width-1,width-63,width,0],dtype=torch.int32)
    owner=torch.tensor([0,0,0,0,1,1,3,3,3])
    n_pages=cols+12
    table=torch.randperm(n_pages-1,dtype=torch.int32)[:cols].add(1).repeat(4,1)
    table[1,-5:]=torch.arange(cols+1,cols+6,dtype=torch.int32)
    table[3,-5:]=torch.arange(cols+6,cols+11,dtype=torch.int32)
    # Padded, non-zero storage offset and unshared tails in a shared prefix batch.
    raw=torch.empty(n_pages+1,8544,dtype=torch.uint8)[1:,16:16+8448]
    raw[:,:8192].copy_(torch.randn(n_pages,8192).to(torch.float8_e4m3fn).view(torch.uint8))
    raw[:,8192:].view(torch.float32).copy_(torch.rand(n_pages,64)*0.25+0.125)
    q=torch.randn(rows*16,128,dtype=torch.bfloat16)
    head=torch.randn(rows,16)
    modes=NS(NONE=0,PIECEWISE=1,FULL=2)
    ctx=NS(cudagraph_runtime_mode=1)
    metadata=NS(block_table=table,pcp=object())
    flags=[]
    ns=dict(step=step,torch=torch,F=F,INDEX_DIM=128,FP8_MAX=448.0,km=metadata,tokens=rows,
            get_forward_context=lambda:ctx,context=ctx,CUDAGraphMode=modes,POOL_PAGE_SIZE=64,
            cdiv=lambda a,b:(a+b-1)//b,scoring_max_seq_len=lambda self,n:n,max_seq_len=width*4,
            score_deepgemm=mod.score_deepgemm,report_deepgemm=lambda *args:flags.append(args),
            cache=raw.view(n_pages,64,132),logical=upper.long()*4+1,live=torch.arange(rows)<rows-1,
            owner=owner,upper=upper,hidden_states=None,output=torch.empty(rows,2048,dtype=torch.int32),
            use_lightop_scorer=lambda *args:False,use_aiter_prefill_scorer=lambda *args:False)
    replay=forward(model,ns)
    quant,scales=ns['_fwht_quantize_torch'](q)
    ns.update(scales_q=scales)
    def scores(q,kv,w,lens,maps,prefix):
        # Reference for the wrapper contract. The GPU reduction accuracy is tested separately.
        out=torch.full((len(q),width),torch.nan)
        for i in range(len(q)):
            n=int(lens[i,0]); blocks=(n+63)//64
            if not n:
                continue
            idx=maps[0 if prefix else i,:blocks].long()
            packed=kv.view(len(kv),8448)[idx]
            keys=packed[:,:8192].view(torch.float8_e4m3fn).float().reshape(-1,128)[:n]
            scale=packed[:,8192:].view(torch.float32).flatten()[:n]
            values=(keys @ q[i,0].float().T).relu()*w[i]
            out[i,:n]=values[:,:16].sum(-1)*scale
        return out
    def plan(lens,block,num_sms,indices):
        check(block==64 and num_sms is None and indices is None,'bad metadata call')
        return lens.view(-1)
    def prefix(query,kv,w,lens,maps,meta,extent,indices,*,is_prefill):
        check(query[1] is None and query[0].shape[2]==16 and is_prefill and extent==width
              and indices is None and torch.equal(meta,lens[:,0]),'bad prefix ABI')
        return scores(query[0],kv,w,lens,maps,True)
    def baseline(query,kv,w,lens,maps,meta,*,max_model_len,indices):
        check(max_model_len==width and indices is None and query[0].shape[2]==32 and
              not w[:,16:].any() and not query[0][:,:,16:].float().any(),'bad original padding')
        return scores(query[0],kv,w,lens,maps,False)
    obj=NS(num_heads=16,ratio=4,logits_budget=width*3,group_budget=511,use_mx_scales=False,
           num_sms=64,varlen=False,head_weight_projection=lambda x:(head,),_dg_mqa=None,
           _lightop_prefill_scorer=None,_aiter_prefill_scorer=None,_prefix_scorer=None,
           _paged_metadata=lambda *a,**kw:None,_paged_logits=baseline)
    ref=replay(obj,quant).clone()
    check(not flags and bool((ref[-1]==-1).all()),'control used candidate or ignored inactive row')
    api=wrapper(wheel,NS(get_paged_mqa_logits_metadata=plan,fp8_fp4_paged_mqa_logits=prefix))
    obj._dg_mqa=api
    for mode,capture,pcp,expected in [(1,False,True,True),(0,False,True,True),
                                      (2,False,True,False),(1,True,True,False),(0,False,False,False)]:
        ctx.cudagraph_runtime_mode=mode
        metadata.pcp=object() if pcp else None
        flags.clear()
        ns['output'].fill_(-7)
        with patch.object(torch.cuda,'is_current_stream_capturing',return_value=capture):
            got=replay(obj,quant)
        check(bool(flags)==expected and torch.equal(got,ref),f'dispatch or expansion mismatch {mode,capture,pcp}')
    return dict(width=width,rows=rows,expanded_ids=ref.numel(),modes=5,identical=True,device='cpu')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('variants',type=Path)
    p.add_argument('wheel',type=Path)
    args=p.parse_args()
    for b,width in [('256k',25920),('1m',76672)]:
        src=args.variants/f'p_dgmqa_{b}_ef0832_v2/adapter_extension/src/hcu_vllm_das/models/hy_v4_flash'
        print(json.dumps(dict(bucket=b,**run(src,args.wheel,width))),flush=True)
