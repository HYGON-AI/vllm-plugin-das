import torch
from torch.nn import functional as F
from .roc80 import call
SOLUTIONS={10: 3977, 5: 3977, 15: 3977, 20: 3965, 30: 3965, 40: 3959}
_SEEN=set()
@torch.library.custom_op("hy41_d89::projection",mutates_args=(),device_types="cuda")
def project89(x:torch.Tensor,w:torch.Tensor,packed:torch.Tensor)->torch.Tensor:
    m=x.numel()//3072
    if (m not in SOLUTIONS or x.dtype!=torch.bfloat16 or w.dtype!=x.dtype or packed.dtype!=x.dtype
        or x.device!=w.device or x.device!=packed.device or w.shape!=(120832,3072)
        or x.shape[-1]!=3072 or packed.shape!=(3072,120832)
        or not x.is_contiguous() or not packed.is_contiguous()
        or torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]!="gfx938"):
        return F.linear(x,w)
    v=call(x.view(m,3072),packed,120832,3072,"NN",SOLUTIONS[m])
    if torch.cuda.is_current_stream_capturing() and m not in _SEEN:
        _SEEN.add(m)
        print("D89_DRAFT_HEAD",m,SOLUTIONS[m],flush=True)
    return v.reshape(*x.shape[:-1],120832)
@project89.register_fake
def _(x,w,packed):
    return x.new_empty((*x.shape[:-1],120832))
