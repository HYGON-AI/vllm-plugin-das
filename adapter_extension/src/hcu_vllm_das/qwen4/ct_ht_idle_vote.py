"""TP1DP2 HT only. Treat the single synthetic idle batch as allowing K=0.
The actual decision remains the original all-rank DPSyncState. Always run
host, target, EP, MTP prefill and all cache writers. No extra collective.
Only an instance installed by a quiescent worker-extension RPC is affected.
"""
import copy,os,time,json,inspect
from collections import Counter


def idle_input(out,kw):
    return (kw.get('dummy_run') is True and not kw.get('skip_attn_for_dummy_run',False)
            and not kw.get('is_profile',False) and not kw.get('context_len',0)
            and not kw.get('valid_dummy_state_slots',False)
            and out.total_num_scheduled_tokens==4
            and out.num_scheduled_tokens=={'_dummy_req_0':4}
            and not out.scheduled_new_reqs and not out.finished_req_ids
            and not out.scheduled_spec_decode_tokens and not out.skip_drafts)


class IdleVote:
    def __init__(self,runner,rank):
        self.r=runner;self.s=runner.speculator;self.rank=rank
        self.orig_execute=runner.execute_model;self.orig_propose=self.s.propose
        assert runner.decode_query_len==4 and runner.num_speculative_steps==self.s.num_speculative_steps==3
        assert 'execute_model' not in vars(runner) and 'propose' not in vars(self.s)
        assert type(runner).__name__=='GPUModelRunner' and type(self.s).__name__=='MTPSpeculator'
        assert 'num_speculative_tokens' in inspect.signature(self.orig_propose).parameters
        self.pending=None;self.ct=Counter();self.live=False;self.installed=False

    def attach(self):
        assert not self.installed
        self.r.execute_model=self.execute;self.s.propose=self.propose;self.installed=True

    def close(self):
        assert self.installed and self.pending is None
        assert self.r.execute_model==self.execute and self.s.propose==self.propose
        del self.r.execute_model;del self.s.propose
        self.installed=False

    def execute(self,scheduler_output,*args,**kw):
        assert self.pending is None
        candidate=not args and idle_input(scheduler_output,kw)
        if candidate:
            from vllm.v1.worker.dp_utils import should_skip_dp_coordination
            candidate=not should_skip_dp_coordination()
        if not candidate:
            if kw.get('dummy_run'):self.ct['other_dummy']+=1
            return self.orig_execute(scheduler_output,*args,**kw)
        start=time.perf_counter_ns();self.ct['synthetic']+=1
        if self.live:
            # The tiny synthetic object is private to this invocation. No request
            # is added, rescheduled, reclassified or changed by this copy.
            scheduler_output=copy.copy(scheduler_output)
            scheduler_output.skip_drafts=True;self.ct['allowed']+=1
        result=self.orig_execute(scheduler_output,*args,**kw)
        state=self.r.execute_model_state;sync=state.dp_sync_state
        assert sync is not None and sync.num_tokens_across_dp.numel()==2
        assert not sync.skip_drafts or (self.live and state.num_spec_tokens_to_schedule==0)
        self.pending=(sync,start,time.perf_counter_ns());return result

    def propose(self,*args,**kw):
        if self.pending is None:return self.orig_propose(*args,**kw)
        sync,start,forward=self.pending;self.pending=None
        # _dummy_run in the installed V2 runner calls propose with keywords,
        # without K. The real rank already honors the exact same DPSyncState.
        assert kw.get('dummy_run') is True and not args and kw['dp_sync_state'] is sync
        assert not kw.get('is_profile') and 'num_speculative_tokens' not in kw
        if sync.skip_drafts:
            assert self.live
            kw['num_speculative_tokens']=0;self.ct['global_skip']+=1
        elif self.live:self.ct['peer_requires_drafts']+=1
        else:self.ct['observe']+=1
        # Bind only the active *synthetic* call, by object identity. Never infer
        # empty work from a 4-token shape. The real rank votes independently.
        owner=getattr(self.s,'_prefill',None)
        if owner is not None and hasattr(owner,'idle_call'):
            assert owner.idle_call is None
            owner.idle_call=(sync,kw.get('slot_mappings'),kw.get('attn_metadata'))
            try: result=self.orig_propose(**kw)
            finally: owner.idle_call=None
        else:
            result=self.orig_propose(**kw)
        self.ct['finished']+=1
        if self.ct['finished']<=4096:
            # Host submission timestamps only. No stream wait or GPU readback.
            print('HT_DP_IDLE',self.rank,start,forward,time.perf_counter_ns(),int(sync.skip_drafts),flush=True)
        return result

    def report(self):
        assert self.pending is None
        assert self.ct['finished']==self.ct['synthetic']==sum(self.ct[k] for k in ('global_skip','peer_requires_drafts','observe'))
        return dict(live=self.live,counts=dict(self.ct))


def get_tails(worker):
    from vllm.distributed.parallel_state import get_tp_group
    from .ct_ht_join_tail import GuardedTail
    tp=get_tp_group();model=worker.model_runner.model
    # Select only the main 40 blocks, never the MTP or other model instances.
    if hasattr(model,'language_model'):model=model.language_model
    assert type(model).__name__=='Qwen4ExpForCausalLM',type(model).__name__
    layers=list(model.model.layers);assert len(layers)==40
    hooks=[]
    for i,layer in enumerate(layers):
        assert type(layer).__name__=='Qwen4ExpDecoderLayer' and not layer.use_sequence_parallel and not layer.use_hc_sequence_parallel
        mlp=layer.mlp;r=mlp.experts
        assert not mlp.replicate_shared_expert and not mlp.is_sequence_parallel
        assert type(mlp).__name__=='Qwen4ExpSparseMoeBlock' and type(r).__name__=='MoERunner'
        assert r._shared_experts._layer is mlp.shared_expert and mlp.shared_expert.expert_gate is mlp.shared_expert_gate
        assert 'forward' not in vars(mlp.shared_expert) and 'forward' not in vars(r)
        assert type(r._quant_method).__name__=='Qwen4CTPackedAiterExperts' and r._quant_method._qwen4_ct_ht
        assert not mlp.shared_expert._forward_hooks and not mlp.shared_expert._forward_pre_hooks
        hooks.append(GuardedTail(r,tp))
    assert len({id(h.shared) for h in hooks})==len({id(h.runner) for h in hooks})==40
    return hooks


def extend(worker,mode,info):
    if info.get('mode')=='unsupported':return info
    if mode=='check':
        assert not hasattr(worker,'_ht_idle_vote')
        worker._ht_idle_vote=IdleVote(worker.model_runner,info['rank'])
        try:
            worker._ht_tails=get_tails(worker);worker._ht_tail_reason=''
        except Exception:
            import traceback
            worker._ht_tails=[];worker._ht_tail_reason=traceback.format_exc()[-1000:]
    idle=worker._ht_idle_vote;tails=worker._ht_tails
    if mode=='start':idle.attach()
    if mode=='shadow':
        for h in tails:h.arm()
    if mode in ('on','tail-off'):
        if mode=='tail-off':
            for h in tails:
                if h.armed:h.close()
            worker._ht_tails=tails=[]
        else:
            assert idle.installed and idle.ct['observe']>0 and idle.pending is None
            idle.live=True
            for h in tails:h.freeze()
    if mode=='off':
        for h in tails:
            if h.armed:h.close()
        idle.close()
    info['idle']=idle.report()
    info['epilogue']=dict(num=len(tails),reason=worker._ht_tail_reason,
         ok=bool(tails) and all(h.armed and not h.bad and h.good>=8 and 8192 in h.sizes for h in tails),
         live=bool(tails) and all(h.live for h in tails),bad=sum(h.bad for h in tails),
         checked=[h.good for h in tails],sizes=sorted(set().union(*(h.sizes for h in tails))),
         calls=sum(h.used for h in tails))
    from .ct_ht_joint_idle import extend as pair_guard
    return pair_guard(worker,mode,info)
