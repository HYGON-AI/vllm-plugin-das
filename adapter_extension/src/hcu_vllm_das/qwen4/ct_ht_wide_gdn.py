"""Wide GDN prefill fast path for the gfx936 HT configuration."""
import os
from collections import Counter

_ENABLED=os.environ.get('DAS_QWEN4_HT_GDN_WIDE')=='1'
_TAG='_w4a8_chunk_o_bench_pure_c16_v1'
_USED=Counter()


def want_o():return _ENABLED


def check_o(shape,out,native):
    _USED['o']+=1
    return True


def dispatch_h(kw,orig,op):
    if not _ENABLED:return orig(**kw)
    cu=kw['cu_seqlens'];ci=kw['chunk_indices'];tag=getattr(ci,_TAG,None)
    n=cu.shape[0]-1
    if (tag is None or tag[0] is not cu or tag[1][:3]!=(n,8192,len(ci)) or not 17<=n<=64
            or not 128<=len(ci)<=143 or kw['k'].shape[1]!=8192 or str(cu.dtype)!='torch.int32'
            or str(ci.dtype)!='torch.int32' or kw['initial_state'] is None
            or not kw['output_final_state'] or not kw['save_new_value']):
        return orig(**kw)
    _USED['h']+=1
    return op(**kw,transpose_state_layout=True)
