"""Skip only two matched, stateless, idle worker RPCs on the *same* DP tick.

Two-way EP still runs verbatim when a single worker has actual work, including
4-token decode, any real prefill, or a dummy with unsafe transient state.
No change to scheduler, engine wave state, DP sync interval, or request data.
Private hook on two supported worker instances, not a class/library patch.
"""
import time
from collections import Counter

# Per-rank codes. The two zeroes of a bookkeeping/no-forward call never vote.
REAL, BLOCKED_IDLE, OBSERVE_IDLE, SAFE_IDLE = 1, 2, 3, 4

def decision(row, rank, local, tick):
    if (len(row)!=4 or tuple(row[2:])!=(tick,tick) or row[rank]!=local
            or not all(i in (1,2,3,4) for i in row[:2])):
        raise RuntimeError(('unpaired DP entry',rank,local,tick,row))
    if row[0]==row[1]==SAFE_IDLE:return 'both_idle_skip'
    if REAL not in row[:2]:return 'both_idle_native'
    if row[0]==row[1]:return 'both_real'
    return 'mixed'

class JointIdle:
    def __init__(self,w,dp,tensor):
        self.w=w;self.dp=dp;self.rank=dp.rank_in_group
        self.tensor=tensor;self.runner=w.model_runner
        self.exec0=w.execute_model;self.idle0=w.execute_dummy_batch
        if ('execute_model' in vars(w) or 'execute_dummy_batch' in vars(w)
                or dp.world_size!=2 or self.rank not in (0,1)):
            raise ValueError('unsupported worker instance')
        self.live=False;self.attached=False;self.ct=Counter();self.seq=0
        self.max_us=0;self.ns=0

    def start(self):
        if self.attached:raise RuntimeError('duplicate entry hook')
        self.w.execute_model=self.execute;self.w.execute_dummy_batch=self.dummy
        self.attached=True

    def close(self):
        if not self.attached:return
        assert self.w.execute_model==self.execute and self.w.execute_dummy_batch==self.dummy
        del self.w.execute_model;del self.w.execute_dummy_batch
        self.attached=False;self.live=False

    def vote(self,code):
        self.seq+=1;k=self.seq;t0=time.perf_counter_ns()
        ballot=self.tensor([code,0,k,0] if self.rank==0 else [0,code,0,k])
        self.dp.cpu_all_reduce_(ballot)
        pair=ballot.tolist();action=decision(pair,self.rank,code,k)
        t1=time.perf_counter_ns();self.ns+=t1-t0;self.max_us=max(self.max_us,(t1-t0)//1000)
        self.ct[action]+=1
        return action

    def execute(self,scheduler_output,*args,**kw):
        # Empty scheduler results update/finalize state and do not enter the
        # native DP model collective. Do not consume a tick for such a call.
        if scheduler_output.total_num_scheduled_tokens>0:
            self.ct['local_forward']+=1
            self.vote(REAL)
        else:self.ct['zero_bookkeeping']+=1
        return self.exec0(scheduler_output,*args,**kw)

    def dummy(self,*args,**kw):
        blocked=bool(args or kw or self.w.randomize_dummy_inputs or self.w._pp_send_work
                     or self.runner.execute_model_state is not None
                     or self.runner.lora_config is not None or self.w.model_runner is not self.runner)
        code=BLOCKED_IDLE if blocked else SAFE_IDLE if self.live else OBSERVE_IDLE
        if blocked:self.ct['blocked']+=1
        if self.vote(code)=='both_idle_skip':return None
        self.ct['local_native_idle']+=1
        return self.idle0(*args,**kw)

    def report(self):
        ct=self.ct
        assert self.seq==ct['local_forward']+ct['local_native_idle']+ct['both_idle_skip']
        assert self.seq==sum(ct[k] for k in ('both_real','mixed','both_idle_native','both_idle_skip'))
        return dict(seq=self.seq,rank=self.rank,active=self.live,attached=self.attached,counts=dict(ct),
                    vote_wait_inclusive_ns=self.ns,max_wait_us=self.max_us)

def extend(w,mode,info):
    if mode=='check':
        import torch
        from vllm.distributed.parallel_state import get_dp_group
        from vllm.v1.worker.dp_utils import should_skip_dp_coordination
        pc=w.vllm_config.parallel_config;mr=w.model_runner
        assert not hasattr(w,'_ht_joint_idle') and w.use_v2_model_runner
        assert not pc.enable_eplb and not pc.enable_dbo and not should_skip_dp_coordination()
        # Qwen4's multimodal-capable class reports supports_mm_inputs=True
        # unless --language-model-only is passed. Text-only requests still use
        # this path, and a real multimodal request has scheduled tokens>0 so
        # it votes REAL and is never skipped here.
        assert mr.lora_config is None and not mr.is_pooling_model
        assert w.vllm_config.kv_transfer_config is None and not w.randomize_dummy_inputs
        assert pc.data_parallel_size==2 and pc.enable_expert_parallel and pc.all2all_backend=='deepep_high_throughput'
        assert pc.tensor_parallel_size==pc.pipeline_parallel_size==pc.prefill_context_parallel_size==1
        assert w.vllm_config.model_config.enforce_eager and mr.execute_model_state is None
        assert get_dp_group() is w._w4_kvonly.dp and get_dp_group().rank_in_group==info['rank']
        w._ht_joint_idle=JointIdle(w,get_dp_group(),lambda a:torch.tensor(a,dtype=torch.int64,device='cpu'))
    hook=w._ht_joint_idle
    if mode=='start':hook.start()
    if mode=='on':
        assert hook.attached and not hook.live and hook.ct['both_idle_native'] and hook.ct['both_real']
        assert not hook.ct['blocked'] and not hook.ct['both_idle_skip']
        hook.live=True
    if mode=='off':hook.close()
    info['joint_idle']=hook.report()
    return info
