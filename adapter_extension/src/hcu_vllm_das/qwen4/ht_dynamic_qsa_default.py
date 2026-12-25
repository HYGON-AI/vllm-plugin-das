"""Dynamic QSA routing defaults for the gfx936 TP1/DP2 HT path."""
from collections import Counter
from contextvars import ContextVar
import inspect, os
import torch


def refuse(q,k,m,top,ratio,out):
    if top!=2048 or ratio!=4 or not 1<=m.num_prefills<=64 or m.num_decodes!=0:return 'traffic'
    n=q.shape[0]
    if not q.is_cuda or k.device!=q.device or q.dtype!=torch.float8_e4m3fn or k.dtype!=q.dtype:return 'dtype_device'
    if tuple(q.shape[1:])!=(4,128) or q.stride()!=(512,128,1) or not 512<=n<=8192:return 'q_shape'
    if k.ndim!=4 or tuple(k.shape[1:])!=(536,1,128) or k.stride()[1:]!=(128,128,1) or k.stride(0)<536*128:return 'k_layout'
    t,r,p,z=m.block_table,m.token_to_req,m.logical_positions,m.seq_lens
    if t.ndim!=2 or t.shape[0]!=m.num_prefills or t.stride(1)!=1 or t.dtype!=torch.int32:return 'page_map'
    if any(v.device!=q.device for v in (t,r,p,z)):return 'metadata_device'
    if r.shape!=(n,) or p.shape!=(n,) or z.shape!=(m.num_prefills,) or r.dtype!=torch.int32 or z.dtype!=torch.int32 or p.dtype not in (torch.int64,torch.int32):return 'metadata_envelope'
    if type(m.max_seq_len) is not int or not 48000 <= m.max_seq_len <= 65536:return 'length_bound'
    columns=min(t.shape[1]*k.shape[1],-(-m.max_seq_len//ratio))
    if not 12032<=columns<=16384:return 'column_bound'
    if torch.cuda.is_current_stream_capturing():return 'graph'
    return None


class Routed:
    def __init__(self,hip):
        from hcu_vllm_das.qwen4.ct_ht_index_envelope import Coverage
        self.coverage=Coverage()
        self.hip=hip
        self.scope=ContextVar('qsa_stable_topk_slice',default=None)
        self.tag='both'
        self.tot=Counter();self.by_batch=Counter();self.shapes=Counter()
    def top512(self,scores,counts,pos,lengths,req,out):
        rec=self.scope.get()
        if rec is None:return False
        if self.hip is None:return False
        why=self.hip.refused(scores,counts,pos,lengths,req,out)
        if why:
            rec['reject:'+why]+=scores.shape[0];return False
        self.hip.run(scores,counts,pos,lengths,req,out)
        rec['top_rows']+=scores.shape[0];rec['top_chunks']+=1
        return True
    def __call__(self,q,k,m,top,ratio,out,*,selector):
        n=q.shape[0];b=m.num_prefills;tag=self.tag
        def original(x,dest):
            return selector(x,k,m.block_table,m.token_to_req,m.logical_positions,m.seq_lens,top,ratio,dest,
                     single_row_decode=False,max_seq_len=m.max_seq_len)
        self.tot['prefill_calls']+=1;self.tot['prefill_rows']+=n
        if tag in ('base','back','control'):return original(q,out)
        extra = b==1 or b>16
        if extra and tag!="both":return original(q,out)
        reject=refuse(q,k,m,top,ratio,out)
        if reject:
            self.tot['reject:'+reject]+=n;return original(q,out)
        self.tot['eligible_rows']+=n;self.by_batch[b]+=n;self.shapes[(b,n)]+=1
        def route(which,dest,c):
            if which in ('mqa','both'):
                x=q.to(torch.bfloat16);c['mqa_rows']+=n;c['mqa_calls']+=1
            else:x=q
            if which=='mqa':return original(x,dest)
            token=self.scope.set(c)
            try:return original(x,dest)
            finally:self.scope.reset(token)
        if extra:
            return self.coverage.select(b,n,lambda target:original(q,target),
                lambda target,rec:route('both',target,self.tot if rec is None else rec),out)
        return route(tag,out,self.tot)


def update(worker):
    from hcu_vllm_das.qwen4 import compat033_qsa_indexer as idx,compat033_qsa_kernels as kernels
    from vllm.models.qwen4_exp.amd.ops import qsa
    cfg=worker.vllm_config
    assert cfg.model_config.enforce_eager and cfg.parallel_config.tensor_parallel_size==1 and cfg.parallel_config.data_parallel_size==2 and cfg.parallel_config.enable_expert_parallel and cfg.parallel_config.all2all_backend=="deepep_high_throughput"
    assert torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(':')[0]=='gfx936'
    assert os.getenv('HCU_QWEN4_QSA_DETERMINISTIC')=='1' and not torch.cuda.is_current_stream_capturing()
    assert inspect.unwrap(qsa.qsa_select_paged_tokens).__globals__ is vars(kernels)
    if not hasattr(worker,'_w4_dynamic_retest'):
        assert idx._ISOLATED_QSA_QUERY_POLICY is None and kernels._GUARDED_HIP_TOP512 is None
        if os.getenv('DAS_QWEN4_QSA_TOP512_TRITON')=='1':
            from .qsa_top512_triton import Candidate
            worker._w4_dynamic_retest=Routed(Candidate())
        else:
            worker._w4_dynamic_retest=Routed(None)
    policy=worker._w4_dynamic_retest
    policy.coverage.enable_default()
    policy.tag='both'
    idx._ISOLATED_QSA_QUERY_POLICY=policy
    kernels._GUARDED_HIP_TOP512=policy.top512 if policy.hip is not None else None
    return policy


_DEFAULT_INSTALLED = False

def install_model(model_class):
    import functools
    original_init = model_class.__init__
    if getattr(original_init, '_das_ht_dynamic_qsa_default', False):
        return
    @functools.wraps(original_init)
    def initialize(self, *args, **kwargs):
        global _DEFAULT_INSTALLED
        original_init(self, *args, **kwargs)
        if _DEFAULT_INSTALLED or os.getenv('HCU_QWEN4_QSA_DETERMINISTIC') != '1' or os.getenv('DAS_QWEN4_HT_GDN_WIDE') != '1':
            return
        # Reviewed W8A8-QSA already owns the QSA attention/indexer path and
        # intentionally skips the legacy compat033 provider that this adapter
        # patches.  Leave that provider intact instead of asserting its
        # replaced qsa_select_paged_tokens globals.
        from vllm.models.qwen4_exp.amd import model as _core_model
        _attention = getattr(_core_model, 'Qwen4ExpQSAAttention', None)
        if _attention is not None and getattr(
            _attention.__init__, '_hcu_vendor_qsa', False
        ):
            return
        import types
        worker = types.SimpleNamespace(vllm_config=kwargs['vllm_config'])
        update(worker)
        _DEFAULT_INSTALLED = True
    initialize._das_ht_dynamic_qsa_default = True
    model_class.__init__ = initialize
