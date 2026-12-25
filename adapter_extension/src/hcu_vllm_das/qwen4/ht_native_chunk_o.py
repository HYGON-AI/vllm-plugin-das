"""Native scheduler ChunkO fast path for qualifying gfx936 prefills."""
from collections import Counter
from functools import wraps
from itertools import accumulate
from pathlib import Path
import importlib, inspect, os
from types import SimpleNamespace
D=Path(__file__).resolve().parent
HOST_TAG='_w4a8_chunk_o_bench_cpu_layout_v1'
ACTIVE_TAG='_w4a8_chunk_o_bench_pure_c16_v1'
TARGETS={(6144,96,False):(384,)*16,(8192,128,False):(512,)*16,(6496,103,False):(64,96,96,96)+(512,)*12}
CU_TO_SHAPE={tuple(accumulate(lengths,initial=0)):s for s,lengths in TARGETS.items()}

def spec_guard(q,k,v,h,g,scale,cu,ci,chunk_size,out):
    import torch
    if any(x is None for x in (q,k,v,h,g,cu,ci)):
        return 'missing_input_or_ragged_meta'
    if q.ndim!=4 or q.shape[0]!=1 or not 1408<=q.shape[1]<=8192:
        return 'row_window'
    n=q.shape[1]
    if tuple(q.shape)!=(1,n,16,128) or tuple(k.shape)!=tuple(q.shape) or tuple(v.shape)!=(1,n,32,128) or tuple(g.shape)!=(1,n,32):
        return 'head_layout'
    if chunk_size!=64 or (scale is not None and type(scale) is not float):
        return 'chunk_or_scale_type'
    if cu.ndim!=1 or not 2<=cu.shape[0]<=65 or ci.ndim!=2 or ci.shape[1]!=2 or not 22<=ci.shape[0]<=143 or tuple(h.shape)!=(1,ci.shape[0],32,128,128):
        return 'varlen_or_h_layout'
    if any(x.dtype!=torch.bfloat16 for x in (q,k,v,h)) or g.dtype!=torch.float32 or cu.dtype!=torch.int32 or ci.dtype!=torch.int32:
        return 'dtype'
    if q.device.type!='cuda' or any(x.device!=q.device or not x.is_contiguous() for x in (q,k,v,h,g,cu,ci)):
        return 'stride_or_placement'
    if out is not None:
        return 'core_out_not_supported'
    return None



def geometry(cu, n_chunks):
    # Called once per builder from the same original CPU CU used to build chunk_indices.
    if not 2<=len(cu)<=65 or cu[0]!=0 or not 1408<=cu[-1]<=8192:return
    lens=tuple(b-a for a,b in zip(cu,cu[1:]))
    if min(lens)<=0 or sum((n+63)//64 for n in lens)!=n_chunks:return
    if n_chunks>143 or n_chunks<22:return
    if len(lens)>16 and (cu[-1]!=8192 or n_chunks<128 or any(n%32 for n in lens)):return
    return (len(lens),cu[-1],n_chunks,any(n%64 for n in lens))

def qualify_host(cu,cu_cpu,indices):
    if cu is None or cu_cpu is None or indices is None:return
    if cu_cpu.device.type!='cpu' or cu_cpu.ndim!=1 or tuple(cu.shape)!=tuple(cu_cpu.shape) or not 2<=cu_cpu.shape[0]<=65:return
    if indices.ndim!=2 or indices.shape[1]!=2:return
    vec=tuple(cu_cpu.tolist())
    tag=geometry(vec,indices.shape[0])
    if tag:
        setattr(indices,HOST_TAG,(cu,tag))
        if tag[0]>16:setattr(indices,"_ht_gdn_wide_cpu_cu",vec)

def pin_pure(meta):
    if not 1<=meta.num_prefills<=64 or meta.num_decodes or meta.num_spec_decodes or meta.num_prefill_tokens!=meta.num_actual_tokens:return
    cu,ci=meta.prefill_query_start_loc,meta.chunk_indices
    t=getattr(ci,HOST_TAG,None)
    if t and t[0] is cu and t[1][0]==meta.num_prefills and t[1][1]==meta.num_prefill_tokens:setattr(ci,ACTIVE_TAG,t)

def hook_builder(cls):
    fn=cls._build_chunk_metadata; build=cls.build
    assert tuple(inspect.signature(fn).parameters)==('self','prefill_query_start_loc','prefill_query_start_loc_cpu','device')
    assert not getattr(build,'_chunk_o_private_native_aba',False)
    @wraps(fn)
    def build_chunk(self,prefill_query_start_loc,prefill_query_start_loc_cpu,device):
        ci,co=fn(self,prefill_query_start_loc,prefill_query_start_loc_cpu,device)
        if self.gdn_prefill_backend != 'cutedsl':qualify_host(prefill_query_start_loc,prefill_query_start_loc_cpu,ci)
        return ci,co
    @wraps(build)
    def build_meta(self,*a,**kw):
        result=build(self,*a,**kw);pin_pure(result);return result
    build_meta._chunk_o_private_native_aba=True
    cls._build_chunk_metadata=build_chunk;cls.build=build_meta

class NativeAxis:
    def __init__(self,orig,op):
        self.orig=orig;self.op=op;self.mode='candidate';self.counters=Counter();self.shapes=Counter()
    def apply(self,q,k,v,h,g=None,scale=None,cu_seqlens=None,chunk_indices=None,chunk_size=64,core_attn_out=None):
        import torch
        def native():return self.orig(q,k,v,h,g,scale,cu_seqlens,chunk_indices,chunk_size,core_attn_out)
        if cu_seqlens is None or len(cu_seqlens.shape)!=1 or cu_seqlens.shape[0]<2:
            self.counters['fallback:single_or_no_varlen']+=1;return native()
        rejected=spec_guard(q,k,v,h,g,scale,cu_seqlens,chunk_indices,chunk_size,core_attn_out)
        if rejected:self.counters['fallback:'+rejected]+=1;return native()
        tag=getattr(chunk_indices,ACTIVE_TAG,None)
        if tag is None or tag[0] is not cu_seqlens or tag[1][0:3]!=(cu_seqlens.shape[0]-1,q.shape[1],chunk_indices.shape[0]):
            self.counters['fallback:source_geometry']+=1;return native()
        shape=tag[1]
        extra=shape[0]==1 or shape[1]<4096
        if extra:
            from hcu_vllm_das.qwen4 import ct_ht_short_qual as short
            key_short=short.group(shape[0],shape[1])
            if not short.want(key_short):return native()
        if shape[0]>16:
            from hcu_vllm_das.qwen4 import ct_ht_wide_gdn as wide
            if not wide.want_o():return native()
        from .axis_chunk_o import chunk_fwd_kernel_o
        o=torch.empty_like(v)
        chunk_fwd_kernel_o[(32,2,chunk_indices.shape[0])](q,k,v,h,g,o,cu_seqlens,chunk_indices,128**-.5 if scale is None else scale,
            T=q.shape[1],H=32,Hg=16,K=128,V=128,BT=64,BK=64,BV=64,USE_G=True,IS_VARLEN=True,num_warps=8,num_stages=2,num_ctas=1)
        if extra:return short.verify_o(key_short,o,native)
        if shape[0]>16:
            if not wide.check_o(shape,o,native):return native()
        self.counters['actual_returns']+=1;self.shapes[shape]+=1
        return o

def activate_for_worker(worker):
    assert os.getenv('W4A8_CHUNKO_WIDE_PREFILL')=='1' and os.getenv('W4A8_CHUNKO_NATIVE_ABA')=='1' and os.getenv('W4A8_CHUNKO_RAGGED_ONLY') is None
    import torch
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
    p=worker.vllm_config
    assert p.model_config.enforce_eager is True and p.parallel_config.tensor_parallel_size==1 and p.parallel_config.data_parallel_size==2 and p.parallel_config.enable_expert_parallel and p.parallel_config.all2all_backend=="deepep_high_throughput"
    sched=p.scheduler_config.scheduler_cls
    assert (sched if isinstance(sched,str) else sched.__module__+'.'+sched.__name__)=='hcu_vllm_das.qwen4.prefix_admission_scheduler.HybridPrefillAsyncScheduler'
    assert torch.cuda.device_count() in (1,2) and torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(':')[0]=='gfx936'
    base='vllm.third_party.flash_linear_attention.ops.'
    chunk=importlib.import_module(base+'chunk');op=importlib.import_module(base+'chunk_o')
    # Reviewed gdn_aiter wraps chunk.chunk_fwd_o with its own marker.  Its
    # hcu-ck/hcu-aiter GDN prefill provider supersedes this legacy CHUNKO
    # adapter, so skip instead of asserting the old identity.
    if (getattr(chunk, '_hcu_gdn_aiter_fla_applied', False)
            and chunk.chunk_fwd_o is not op.chunk_fwd_o):
        return None
    assert chunk.chunk_fwd_o is op.chunk_fwd_o
    hook_builder(GDNAttentionMetadataBuilder)
    h=NativeAxis(op.chunk_fwd_o,op);chunk.chunk_fwd_o=h.apply
    return h




_DEFAULT_INSTALLED = False

def install_model(model_class):
    original_init = model_class.__init__
    if getattr(original_init, '_das_ht_chunk_o_default', False):
        return
    @wraps(original_init)
    def initialize(self, *args, **kwargs):
        global _DEFAULT_INSTALLED
        original_init(self, *args, **kwargs)
        if _DEFAULT_INSTALLED or os.environ.get('DAS_QWEN4_HT_GDN_WIDE') != '1':
            return
        os.environ.setdefault('W4A8_CHUNKO_WIDE_PREFILL', '1')
        os.environ.setdefault('W4A8_CHUNKO_NATIVE_ABA', '1')
        h = activate_for_worker(SimpleNamespace(vllm_config=kwargs['vllm_config']))
        if h is None:
            _DEFAULT_INSTALLED = True
            return
        h.mode = 'candidate'
        _DEFAULT_INSTALLED = True
    initialize._das_ht_chunk_o_default = True
    model_class.__init__ = initialize
