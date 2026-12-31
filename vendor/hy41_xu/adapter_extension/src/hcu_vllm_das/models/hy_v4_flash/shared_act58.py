# SPDX-License-Identifier: Apache-2.0
"""Bind only a validated, native BF16 shared-expert activation."""
import os,torch
from types import MethodType
from .lut58 import activation_table,fused
from .approved_lut import LUT58
from .index_fusion import _hit
def _fast(self,x):
    if (x.is_cuda and x.ndim==2 and x.dtype==torch.bfloat16
            and x.shape[1]==3072 and x.is_contiguous() and x.shape[0] in LUT58
            and not torch.is_grad_enabled()
            and torch.cuda.get_device_properties(x.device).gcnArchName.split(':')[0]=='gfx938'):
        lut=activation_table(x.device)
        result=fused(x,lut,LUT58[x.shape[0]])
        if torch.cuda.is_current_stream_capturing():
            _hit('shared58_rows_'+str(x.shape[0]))
        return result
    return self._native58(x)
def bind(module):
    from vllm.model_executor.layers.activation import SiluAndMul
    act=module.act_fn
    fn=getattr(act,'_forward_method',None)
    if (not hasattr(act,'_native58') and fn is SiluAndMul.forward_native
            and os.getenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM")=="1"
            and os.getenv("DG_HY41_EP8")=="1"):
        act._native58=fn
        act._forward_method=MethodType(_fast,act)
        _hit('shared58_native_bound')

