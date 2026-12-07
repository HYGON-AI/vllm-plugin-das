# SPDX-License-Identifier: Apache-2.0
"""Offline native top-k launch/sort variants, built only under the plugin."""
import ctypes,os
import torch
_lib=None
def topk(x,visible,*,mode=0,warps=4,resources=None):
 global _lib
 if _lib is None:
  _lib=ctypes.CDLL(os.environ['QWEN4_TOPK_NATIVE_LIB'])
  _lib.qwen4_topk_variant.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*4+[ctypes.c_void_p]
  _lib.qwen4_topk_variant.restype=ctypes.c_int
 assert x.ndim==2 and x.stride(1)==1 and x.dtype==torch.float32 and visible.dtype==torch.int32
 y=torch.empty((x.shape[0],512),device=x.device,dtype=torch.int32)
 rc=_lib.qwen4_topk_variant(x.data_ptr(),visible.data_ptr(),y.data_ptr(),x.shape[0],x.shape[1],x.stride(0),mode,torch.cuda.current_stream().cuda_stream)
 assert rc==0,('HIP launch error',mode,rc)
 if resources is not None:resources.update(native_variant=mode,threads=[64,128,256,512,1024,128,256,512,1024][mode],radix=mode>=5,topk512_specialized=mode==8)
 return y
