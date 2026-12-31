# SPDX-License-Identifier: Apache-2.0
"""Optional BF16 GEMM for 128-channel DFly correction. Preserve D60 inputs."""
import os
import torch
from torch.nn import functional as F
from .roc80 import call
from .plan90b import SOLUTIONS

_ENABLED = os.getenv('HY41_CORR90B')=='1'
_PACKED = {}
_SEEN = set()


@torch.library.custom_op('hy41_d90b::correction_out',mutates_args=(),device_types='cuda')
def correction_out(x:torch.Tensor,w:torch.Tensor) -> torch.Tensor:
    n = x.shape[0]
    rule = SOLUTIONS.get(n) if _ENABLED else None
    if (not rule or x.shape!=(n,128) or w.shape!=(120832,128)
            or x.dtype!=torch.bfloat16 or x.dtype!=w.dtype or x.device!=w.device
            or not x.is_contiguous() or not w.is_contiguous()
            or torch.cuda.get_device_properties(x.device).gcnArchName.split(':')[0]!='gfx938'):
        return F.linear(x,w)
    layout,idx = rule
    arg = w
    if layout=='NN':
        key = (w.device,w.data_ptr())
        if key not in _PACKED:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('D90B transpose missed warmup')
            _PACKED[key] = (w,w.T.contiguous())
        arg = _PACKED[key][1]
    y = call(x,arg,120832,128,layout,idx)
    if torch.cuda.is_current_stream_capturing() and n not in _SEEN:
        _SEEN.add(n)
        print('D8_D90B_CORRECTION',n,layout,idx,flush=True)
    return y


@correction_out.register_fake
def _fake(x,w):
    return x.new_empty((x.shape[0],w.shape[0]))
