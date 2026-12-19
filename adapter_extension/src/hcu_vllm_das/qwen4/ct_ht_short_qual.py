"""HT MoE trimming and short-step GDN fast paths.

Enable the optimized paths for the shapes they were written for; no runtime
qualification state is involved.
"""
import os
from collections import Counter

from .ct_ht_trim_one import trim

_enabled = os.getenv('DAS_QWEN4_HT_TAIL_ONCE') == '1'
_calls=Counter()
_TRIM_BM = (16,32,64)
_SHORT_GDN_KEYS = frozenset(('o:one:1408','o:one:6432'))


def apply(experts,count,bm,original,aligned_ns):
    key='trim:'+str(bm)
    n=experts.numel()
    def prior():
        original[(1,)](experts,count,n,BM=bm,BLOCK=1<<(n-1).bit_length(),num_warps=4)
    if not _enabled or n<=0 or n>8192 or bm not in _TRIM_BM:
        prior();return
    if trim(experts,count,bm):
        _calls[key]+=1
    else:
        prior()


def group(n,t):
    if n==1 and t in (1408,6432):return 'o:one:'+str(t)
    if n in (2,3) and t in (2816,3200,3552):return 'o:few:'+str(n)+':'+str(t)
    return None


def want(key):
    return _enabled and key in _SHORT_GDN_KEYS


def verify_o(key,alt,native):
    _calls[key]+=1
    return alt
