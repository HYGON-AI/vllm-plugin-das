"""V2 eager HT: complete the native MTP state transaction when *Core* needs no drafts.

Never infer this from a length, prompt, client or max_tokens. The scheduler,
rank-wide skip decision, propose(), native padding, MTP layer inputs, all KV
writers, index selection and compaction still run. Only the post-write part
of the single draft layer has no consumers under skip_sample. No installation
files, model classes, engine config or process-global methods are replaced.
"""
from __future__ import annotations
import os,sys,json,inspect,hashlib
from pathlib import Path
from collections import Counter
import torch


def legal(skip,mode,mm,across,n,meta,attn):
    try:
        return _legal(skip,mode,mm,across,n,meta,attn)
    except Exception:
        return 'unrecognized_metadata'


def _legal(skip,mode,mm,across,n,meta,attn):
    if skip is not True:return 'drafts_needed'
    if mode.name!='NONE' or mm is not None or not 512<=n<=8192:return 'context'
    if not isinstance(meta,dict) or across is None or across.numel()!=2:return 'metadata'
    if not attn.use_fused_qsa_prepare or attn.indexer.skip_topk:return 'path'
    idx=attn.indexer
    main,raw,comp=[meta.get(k) for k in (attn.layer_name,idx.raw_key_cache.prefix,idx.compressed_key_cache.prefix)]
    if not all(x is not None and x.num_actual_tokens==n for x in (main,raw,comp)):return 'padded'
    if raw.num_decodes or comp.num_decodes or not raw.num_prefills:return 'mixed'
    if main.slot_mapping.shape[0]<n or not attn.kv_cache.numel():return 'slots'
    if not (raw.num_prefill_tokens==comp.num_prefill_tokens==n and raw.num_prefills==comp.num_prefills):return 'mixed'
    if not (main.slot_mapping.is_cuda and main.slot_mapping.is_contiguous() and idx.raw_key_cache.kv_cache.numel() and idx.compressed_key_cache.kv_cache.numel()):return 'binding'
    return 'eligible'


def choose(vote):
    # Both ranks must select the identical transaction before entering or
    # dropping the final MTP expert all-to-all. 0=original 1=check 2=cache.
    if vote in ([2,3],[3,2],[3,3]):return 'cache_or_empty'
    if vote==[2,2]:return 'cache'
    if vote==[1,1]:return 'check'
    return 'native'


class View:
    # Only for qualification: immutable overrides. Never rebind a model tensor.
    def __init__(self, original, **values):
        self.original=original
        vars(self).update(values)
    def __getattr__(self,key):return getattr(self.original,key)


def private_pages(x,slots,page):
    # Copy the exact old pages with all untouched positions, including shared
    # prefix bytes. Remap *only* output slots. No read-side table is changed.
    good=slots>=0
    pages,inverse=torch.unique(slots[good].long()//page,sorted=True,return_inverse=True)
    assert pages.numel() and pages[-1].item()<len(x)
    assert pages.numel()*x[0].numel()*x.element_size()<=192*1024**2
    def read():return x.view(torch.uint8).index_select(0,pages)
    tmp=read();dest=tmp.view(x.dtype)
    compact=slots.clone()
    compact[good]=(inverse*page+slots[good]%page).to(slots.dtype)
    assert dest.data_ptr()!=x.data_ptr()
    return dest,compact,lambda:torch.equal(tmp,read())


def prepare_shadow(a,meta,n,block,pos,qkv):
    # The native fused prepare reads only the raw ring for history. It writes
    # K/V and compressed K by slot, so private compact output pages suffice.
    idx=a.indexer;r=idx.raw_key_cache;c=idx.compressed_key_cache
    main=meta[a.layer_name];raw=meta[r.prefix];comp=meta[c.prefix]
    assert a.kv_cache.ndim==4 and a.kv_cache.shape[1]==a.num_kv_heads
    assert r.kv_cache.numel()*r.kv_cache.element_size()<64*1024**2
    mk,ms,cm=private_pages(a.kv_cache,main.slot_mapping[:n],a.kv_cache.shape[2])
    ck,cs,cc=private_pages(c.kv_cache,comp.slot_mapping,c.kv_cache.shape[1])
    rk=r.kv_cache.contiguous().clone();assert rk.data_ptr()!=r.kv_cache.data_ptr()
    private=View(idx,raw_key_cache=View(r,kv_cache=rk),compressed_key_cache=View(c,kv_cache=ck))
    pq,rkeys=idx.project(block)
    _,qg=type(idx)._fused_prepare(private,pq,rkeys,pos,raw,View(comp,slot_mapping=cs),View(a,kv_cache=mk),qkv,ms,None)
    def verify(ret):
        return dict(main_pages=len(mk),compressed_pages=len(ck),ring_blocks=len(rk),
                    main_bits=cm(),compressed_bits=cc(),ring_bits=torch.equal(rk.view(torch.uint8),r.kv_cache.view(torch.uint8)),
                    query_bits=torch.equal(qg[0].view(torch.int16),ret[1][0].view(torch.int16)),
                    gate_bits=torch.equal(qg[1].view(torch.int16),ret[1][1].view(torch.int16)))
    return verify


class CacheOnly:
    def __init__(self,worker):
        from vllm.distributed.parallel_state import get_dp_group
        import vllm
        self.s=worker.model_runner.speculator
        s=self.s
        self.mode='observe';self.calls=Counter();self.probes=[];self.fail=[];self.observed=[]
        self.idle_call=None
        self.pad_ok=0
        self.pad_bad=0
        self.original=s._prefill;self.dp=get_dp_group();self.rank=self.dp.rank_in_group
        model=s.model;self.net=net=model.model
        self.layer=layer=net.layers[0];self.attn=a=layer.self_attn
        self.idx=a.indexer
        cfg=worker.vllm_config;pc=cfg.parallel_config
        assert not s.supports_mm_inputs and not self.idx.skip_topk
        assert cfg.model_config.enforce_eager and not pc.enable_dbo and not pc.enable_eplb
        assert pc.enable_expert_parallel and pc.all2all_backend=='deepep_high_throughput'
        assert (pc.tensor_parallel_size,pc.data_parallel_size,pc.pipeline_parallel_size,pc.prefill_context_parallel_size)==(1,2,1,1)
        assert (self.dp.world_size,self.rank)==(2,pc.data_parallel_rank) and s.pcp_manager is None
        assert type(s).__name__=='MTPSpeculator' and type(model).__name__=='Qwen4ExpMTP'
        assert type(net).__name__=='Qwen4ExpMultiTokenPredictor' and len(net.layers)==net.num_mtp_layers==1
        assert (net.hc_count,net.hidden_size)==(4,2048) and not net.use_hc_sequence_parallel
        assert not layer.use_hc_sequence_parallel and not layer.use_sequence_parallel and layer.ple is None
        assert type(a).__module__.endswith('compat033_qsa') and type(a.indexer).__module__.endswith('compat033_qsa_indexer')
        assert cfg.speculative_config.num_speculative_tokens==s.num_speculative_steps==3 and s.share_mtp_topk_indices
        from .low_latency_qsa_predecoded import requested
        assert not requested() and a.use_fused_qsa_prepare
        assert a.kv_cache_dtype in ('fp8','fp8_e4m3')
        assert s.vllm_config.model_config.enforce_eager and cfg.lora_config is None
        assert list(inspect.signature(self.original).parameters)==['num_reqs','num_tokens','attn_metadata','slot_mappings','num_tokens_across_dp','cudagraph_runtime_mode','mm_inputs','skip_sample']
        base=Path(__file__).resolve().parent;root=Path(vllm.__file__).resolve().parent
        self.manifest=json.loads((base.parents[4]/'mtp-owners.raw.json').read_text())
        for path,sig in self.manifest.items():
            src=(root if '/' in path else base)/path
            assert hashlib.sha256(src.read_bytes()).hexdigest()==sig,('source changed',path)

    def proj(self,n):
        # Same embedding, HC branches and QKV owner as the native MTP module.
        s=self.s;m=self.net
        ids=s.input_buffers.input_ids[:n];pos=s.input_buffers.positions[:n]
        x=m.embed_input_ids(ids)
        emb=m.fc_embedding(m.pre_fc_norm_embedding(x))
        hidden=s.hidden_states[:n].view(n,4,2048)
        hidden=m.pre_fc_norm_hidden(hidden.flatten(-2)).view(n,4,2048)
        hidden=(emb.unsqueeze(-2)+m.fc_hidden(hidden)).flatten(-2)
        _,block,_inj=self.layer.attn_hyper_connection.mix(hidden)
        qkv,_=self.attn.qkv_proj(block)
        return block,pos,qkv

    def write(self,meta,n,block,pos,qkv):
        from . import low_latency_qsa_predecoded as cache
        a=self.attn;slots=meta[a.layer_name].slot_mapping
        gate=qkv.new_empty(n,a.num_heads,a.head_dim)
        selected,main=a.indexer(block,pos,a.topk_indices_buffer[:n],attn=a,qkv=qkv,slot_mapping=slots,gate_out=gate)
        if main is None or selected.shape!=(n,a.indexer.output_width):
            raise RuntimeError('MTP prerequisite: native fused main/side KV transaction failed')
        cache.publish(a.kv_cache,slots[:n])
        self.calls['cache_rows']+=n

    def status(self):
        return dict(mode=self.mode,calls=dict(self.calls),probes=self.probes,fail=self.fail,
                    observed=self.observed,pad_ok=self.pad_ok,pad_bad=self.pad_bad,rank=self.rank,mtp=self.s.num_speculative_steps,owner=type(self.s).__name__)

    def __call__(self,num_reqs,num_tokens,attn_metadata,slot_mappings,num_tokens_across_dp,
                 cudagraph_runtime_mode,mm_inputs=None,skip_sample=False):
        from vllm.forward_context import set_forward_context, BatchDescriptor
        n=num_tokens;meta=attn_metadata
        def native():
            return self.original(num_reqs,n,meta,slot_mappings,num_tokens_across_dp,
                        cudagraph_runtime_mode,mm_inputs=mm_inputs,skip_sample=skip_sample)
        why=legal(skip_sample,cudagraph_runtime_mode,mm_inputs,num_tokens_across_dp,n,meta,self.attn)
        self.calls[why]+=1
        # Provenance is the installed runner dummy batch and its own
        # slot-mapping dict. Verify PAD values only during qualification.
        synthetic=(self.idle_call is not None and self.idle_call[1] is slot_mappings
                   and self.idle_call[2] is meta and n==4 and num_reqs==1
                   and cudagraph_runtime_mode.name=='NONE' and mm_inputs is None
                   and isinstance(slot_mappings,dict) and isinstance(meta,dict)
                   and self.attn.layer_name in slot_mappings and self.attn.layer_name in meta)
        if synthetic and self.mode!='live' and self.pad_ok<8 and not self.pad_bad:
            from vllm.v1.attention.backends.utils import PAD_SLOT_ID
            tensors={a.data_ptr():a for a in slot_mappings.values() if isinstance(a,torch.Tensor)}
            good=bool(tensors) and all(isinstance(a,torch.Tensor) for a in slot_mappings.values())
            good=good and all(a.is_cuda and a.numel()==4 and torch.all(a==PAD_SLOT_ID).item() for a in tensors.values())
            self.pad_ok+=int(good);self.pad_bad+=int(not good)
        if self.mode=='observe':
            self.observed.append((int(n),bool(skip_sample),why))
            return native()
        vote=0
        if why=='eligible' and not self.fail:
            if self.mode=='live':vote=2
            if self.mode=='shadow' and len(self.probes)<12:
                # Reserve four checks for a multi-request full step. Votes
                # remain collective. No allocation from live model pages.
                if len(self.probes)<8 or (n==8192 and 2<=num_reqs<=32):vote=1
        if (synthetic and skip_sample is True and self.idle_call[0].skip_drafts
                and self.mode=='live' and self.pad_ok and not self.pad_bad and not self.fail):
            vote=3
        ballot=torch.zeros(2,dtype=torch.int32,device='cpu');ballot[self.rank]=vote
        self.dp.cpu_all_reduce_(ballot)
        what=choose(ballot.tolist())
        if what=='cache_or_empty':
            if vote==3:
                assert synthetic and self.pad_ok and skip_sample is True
                self.calls['idle_no_slots']+=1
                return None
            assert vote==2
            self.calls['real_with_idle_peer']+=1
            what='cache'
        self.calls[what]+=1
        if what=='native':return native()
        assert skip_sample is True and why=='eligible'
        # No communication here: supplied per-DP token counts, TP=PP=PCP=1,
        # HC sequence parallelism off. All new buffers are scoped to this call.
        with set_forward_context(meta,self.s.vllm_config,num_tokens=n,
                 num_tokens_across_dp=num_tokens_across_dp,cudagraph_runtime_mode=cudagraph_runtime_mode,
                 batch_descriptor=BatchDescriptor(num_tokens=n),slot_mapping=slot_mappings,is_padding=None):
            if what=='check':
                try:
                    block,pos,qkv=self.proj(n)
                    verify=prepare_shadow(self.attn,meta,n,block,pos,qkv)
                except Exception as error:
                    import traceback
                    self.fail.append(dict(n=n,where='private_probe',reason=traceback.format_exc()[-1350:]))
                    verify=None
            else:
                block,pos,qkv=self.proj(n)
            if what=='cache':
                self.write(meta,n,block,pos,qkv)
                return None
        # Qualification must return the stock path. Compare the exact arguments
        # actually seen by the *same* indexer (all rows), its native outputs,
        # slot addresses and the identity of the three cache owners.
        from vllm.forward_context import get_forward_context
        if verify is None:return native()
        checked=[];a=self.attn;idx=self.idx;proof={}
        def inspect_args(module,args,kwargs,ret):
            ctx=get_forward_context();slots=meta[a.layer_name].slot_mapping
            same=(module is idx and kwargs['attn'] is a and ctx.attn_metadata is meta and
                kwargs['slot_mapping'] is slots and args[2].data_ptr()==a.topk_indices_buffer.data_ptr() and
                ret[1] is not None and ret[0].shape==(n,idx.output_width) and
                tuple(kwargs['gate_out'].shape)==(n,a.num_heads,a.head_dim) and
                all(x.numel()>0 for x in [a.kv_cache,idx.raw_key_cache.kv_cache,idx.compressed_key_cache.kv_cache]) and
                torch.equal(args[0].view(torch.int16),block.view(torch.int16)) and
                torch.equal(args[1],pos) and torch.equal(kwargs['qkv'].view(torch.int16),qkv.view(torch.int16)))
            proof.update(verify(ret))
            checked.append(bool(same and all(proof.values())))
        def audit(module,args,kwargs,ret):
            try:inspect_args(module,args,kwargs,ret)
            except Exception:
                import traceback
                self.fail.append(dict(n=n,where='cache_check',reason=traceback.format_exc()[-1350:]))
        hook=idx.register_forward_hook(audit,with_kwargs=True)
        try:result=native()
        finally:hook.remove()
        if checked!=[True] or result is not None:
            self.fail.append(dict(n=n,seen=checked,bits=proof));return result
        self.probes.append(dict(n=n,req=num_reqs,block=block.numel(),qkv=qkv.numel(),slots=n,bits=proof))
        return result


def policy(worker,mode):
    if mode=='check' and not hasattr(worker,'_w4_kvonly'):
        try:
            pipe=CacheOnly(worker)
        except Exception as e:
            import traceback
            traceback.print_exc()
            worker._w4_mtp_reason=repr(e);pipe=None
        worker._w4_kvonly=pipe
    pipe=getattr(worker,'_w4_kvonly',None)
    if pipe is None:return dict(mode='unsupported',reason=getattr(worker,'_w4_mtp_reason','not installed'))
    if mode=='start':
        assert pipe.mode=='observe' and '_prefill' not in vars(pipe.s)
        pipe.s._prefill=pipe
    if mode=='shadow':
        assert pipe.mode=='observe' and pipe.s._prefill is pipe and pipe.observed
        pipe.mode='shadow'
    if mode=='on':
        assert pipe.s._prefill is pipe and pipe.mode=='shadow' and not pipe.fail and len(pipe.probes)>=8
        pipe.mode='live'
    if mode=='off' and pipe.s._prefill is pipe:
        del pipe.s._prefill
        pipe.mode='off'
    return pipe.status()
