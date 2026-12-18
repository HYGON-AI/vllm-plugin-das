"""R15: only enable locally checked MoE trimming and short-step GDN.
No memory reads from the device in steady-state timing or routing decisions.
"""
import os,time
from collections import Counter

from .ct_ht_trim_one import trim

_enabled = os.getenv('DAS_QWEN4_HT_TAIL_ONCE') == '1'
_checked=Counter()
_calls=Counter()
_allowed=set()
_slow=[]
_frozen=False
_bad=False


def status(freeze=False):
    global _frozen
    if freeze:
        assert _enabled and not _bad and not _frozen
        _allowed.update(k for k,v in _checked.items() if v>=8)
        _frozen=True
    return dict(enabled=_enabled,frozen=_frozen,checked=dict(_checked),allowed=sorted(_allowed),calls=dict(_calls),bad=_bad,slow=list(_slow))


def apply(experts,count,bm,original,aligned_ns):
    global _bad
    key='trim:'+str(bm)
    start=time.monotonic_ns()
    n=experts.numel()
    def prior():
        original[(1,)](experts,count,n,BM=bm,BLOCK=1<<(n-1).bit_length(),num_warps=4)
    if not _enabled or n<=0 or n>8192 or bm not in (16,32,64,128):
        prior();return
    if not _frozen:
        if _checked[key]>=12:
            prior();return
        import torch
        e,c=experts.clone(),count.clone()
        if not trim(e,c,bm):
            prior();return
        prior()
        if not torch.equal(e,experts) or not torch.equal(c,count):
            _bad=True
            raise RuntimeError(('R15 trim differs',n,bm))
        _checked[key]+=1
        return
    active=key in _allowed and trim(experts,count,bm)
    if active:_calls[key]+=1
    else:prior()
    end=time.monotonic_ns()
    if len(_slow)<80 and end-aligned_ns>5000000:
        _slow.append(dict(at_ns=time.time_ns(),cap=n,bm=bm,hit=active,align_us=(start-aligned_ns)/1000,trim_us=(end-start)/1000))


def group(n,t):
    if n==1 and t in (1408,6432):return 'o:one:'+str(t)
    if n in (2,3) and t in (2816,3200,3552):return 'o:few:'+str(n)+':'+str(t)
    return None


def want(key):
    return _enabled and bool(key) and (key in _allowed if _frozen else _checked[key]<12)


def verify_o(key,alt,native):
    global _bad
    if _frozen:
        assert key in _allowed
        _calls[key]+=1
        return alt
    import torch
    ref=native()
    if ref.shape!=alt.shape or ref.dtype!=alt.dtype or not torch.equal(ref.view(torch.int16),alt.view(torch.int16)):
        _bad=True
        raise RuntimeError(('R15 GDN short step differs',key))
    _checked[key]+=1
    return ref
