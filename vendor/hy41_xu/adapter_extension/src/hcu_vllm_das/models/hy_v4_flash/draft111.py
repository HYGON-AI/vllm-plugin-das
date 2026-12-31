import torch
from torch.nn import functional as F
from .roc80 import call
# Only solutions that won every M=10 timing round against the torch baseline.
PICKS={(18432,3072):('NN',3966),(3072,9216):('TN',24281),(8192,3072):('TN',24316),
       (3072,8192):('TN',24316),(8192,1024):('NN',3962)}
PICKS40={(18432, 3072): ('NN', 2653), (3072, 9216): ('TN', 24282), (8192, 3072): ('NN', 3959), (3072, 8192): ('TN', 24282), (8192, 1024): ('NN', 2190)}
_seen=set()
@torch.library.custom_op("hy41_dp8::draft111",mutates_args=(),device_types="cuda")
def project111(x:torch.Tensor,w:torch.Tensor,bank:torch.Tensor|None)->torch.Tensor:
    n,k=w.shape
    if (x.shape[-1]!=k or x.numel() not in (10*k,40*k) or not x.is_contiguous() or x.device!=w.device
        or x.dtype!=w.dtype or w.dtype!=torch.bfloat16 or not w.is_contiguous()
        or (n,k) not in PICKS or torch.cuda.get_device_properties(x.device).gcnArchName.split(':')[0]!='gfx938'):
        return F.linear(x,w)
    rows=x.numel()//k
    layout,idx=(PICKS40 if rows==40 else PICKS)[n,k]
    weight=w
    if layout=='NN':
        assert bank is not None and bank.shape==(k,n) and bank.is_contiguous()
        weight=bank
    v=call(x.reshape(rows,k),weight,n,k,layout,idx)
    if torch.cuda.is_current_stream_capturing() and (rows,w.data_ptr()) not in _seen:
        _seen.add((rows,w.data_ptr()))
        print('D128_DRAFT_M40' if rows==40 else 'D111_DRAFT_CAPTURE',n,k,layout,idx,flush=True)
    return v.reshape(*x.shape[:-1],n)
@project111.register_fake
def _(x,w,bank):return x.new_empty((*x.shape[:-1],w.shape[0]))

