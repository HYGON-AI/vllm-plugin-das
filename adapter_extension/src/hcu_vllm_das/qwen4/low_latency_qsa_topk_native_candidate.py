# SPDX-License-Identifier: Apache-2.0
"""Small-row QSA top-k using the container's installed vLLM operator."""
import torch
def topk(x,visible,*,mode=0,warps=4,resources=None):
 from vllm import _custom_ops as ops
 assert x.ndim==2 and x.stride(1)==1 and x.dtype==torch.float32 and visible.dtype==torch.int32
 y=torch.empty((x.shape[0],512),device=x.device,dtype=torch.int32)
 ops.top_k_per_row_decode(x,1,visible,y,x.shape[0],x.stride(0),x.stride(1),512)
 if resources is not None:resources.update(provider='installed-vllm')
 return y
