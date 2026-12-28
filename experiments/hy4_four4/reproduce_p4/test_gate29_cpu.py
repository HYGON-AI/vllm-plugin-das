# SPDX-License-Identifier: Apache-2.0
"""Gate29 Python dispatch checks, no HCU or vLLM dependencies."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

import hashlib

HERE=Path(__file__).resolve().parent
BASE=HERE/'overlays'/'gate29'/'hcu_vllm_das/models/hy_v4_flash'
KERNEL=BASE/'gate29.py'
PIN='297871479ec1553fc9af8c6efb3797e4e2d669c40023198361486c86dc256e28'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Tensor:
    def __init__(self,n,k,dtype='bf16',arch='gfx938:xnack-',cu=64,contiguous=True):
        self.shape=(n,k)
        self.is_cuda=True
        self.ndim=2
        self.dtype=dtype
        self.device=NS(gcnArchName=arch,multi_processor_count=cu)
        self.contiguous=contiguous

    def is_contiguous(self):
        return self.contiguous

    def numel(self):
        return self.shape[0]*self.shape[1]

    def new_empty(self,shape,dtype):
        return Tensor(*shape,dtype=dtype)


class Kernel:
    def __init__(self,calls):
        self.calls=calls

    def __getitem__(self,grid):
        def call(x,g,q,s,width,**kwargs):
            self.calls.append((grid,x,g,q,s,width,kwargs))
        return call


class Tests(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        self.ref=[]
        self.check=[]
        self.captured=False
        self.env=dict(torch=NS(cuda=NS(get_device_properties=lambda d:d,
                                          is_current_stream_capturing=lambda:self.captured),
                                 bfloat16='bf16',int8='i8',float32='fp32',Tensor=Tensor,
                                 empty_like=lambda x,dtype:x.new_empty(x.shape,dtype)),
                      _HITS=set(),_CHECK=True,_ref=lambda *a:self.ref.append(a),
                      _verify=lambda *a:self.check.append(a),os=os,
                      _gate29_quantize=Kernel(self.calls),print=lambda *a,**kw:None)
        nodes=[f for f in ast.parse(KERNEL.read_text()).body if isinstance(f,ast.FunctionDef)
               and f.name in {'_impl','_fake','project','enabled'}]
        exec(compile(ast.Module(nodes,[]),'gate29.py','exec'),self.env)

    def test_pin(self):
        self.assertEqual(sha(KERNEL),PIN)
        new=(BASE/'attention.py').read_text()
        self.assertEqual(sha(BASE/'attention.py'),'5fc4fd3d545a1003787e26e0e71c942fd744789227b2d64f48b4580fa2ae62b2')
        self.assertEqual(new.count('self._gate29 and torch.compiler.is_compiling()'),1)
        self.assertEqual(new.count('projected = gate29.project(self.o_proj, out, gate)'),1)
        self.assertIn('self.o_proj(out * torch.sigmoid(gate))[0] if projected is None',new)

    def test_opaque(self):
        for n in (0,1,1023,1024,10208,10220,16384,16385,40832):
            for width in (8192,16384):
                for arch,cu in (('gfx938:xnack-',64),('gfx938',72),('gfx936',64)):
                    x,g=[Tensor(n,width,arch=arch,cu=cu) for _ in range(2)]
                    self.calls.clear()
                    self.ref.clear()
                    q,s=self.env['_impl'](x,g)
                    self.assertEqual(q.shape,(n,width))
                    self.assertEqual(s.shape,(n,1))
                    self.assertEqual((q.dtype,s.dtype),('i8','fp32'))
                    if n==0:
                        self.assertFalse(self.calls or self.ref)
                    elif 1024<=n<=16384 and arch.startswith('gfx938:') and cu==64:
                        self.assertFalse(self.ref)
                        self.assertEqual(self.calls,[((n,),x,g,q,s,width,dict(
                            num_warps=4,num_stages=1,enable_fp_fusion=True))])
                    else:
                        self.assertFalse(self.calls)
                        self.assertEqual(self.ref,[(x,g,q,s)])
        self.assertEqual(len(self.check),2)

    def test_capture(self):
        self.captured=True
        x,g=Tensor(10220,8192),Tensor(10220,8192)
        self.env['_impl'](x,g)
        self.assertFalse(self.check)
        self.assertFalse(self.env['_HITS'])
        self.captured=False
        self.env['_impl'](x,g)
        self.assertEqual(len(self.check),1)

    def test_project(self):
        result=object()
        calls=[]
        class Scaled:
            config=NS(is_static_input_scheme=False,input_symmetric=True,is_channelwise=True)
            def _get_layer_params(self,layer):return layer.params

        def mm(*a):
            calls.append(a)
            return result
        self.env['torch'].ops=NS(vllm=NS(hcu_hyv4_flash_gate29=self.env['_impl'],int8_scaled_mm_func=mm))
        path='vllm.model_executor.kernels.linear.scaled_mm.triton'
        with patch.dict(sys.modules,{path:NS(TritonInt8ScaledMMLinearKernel=Scaled)}):
            for width in (8192,16384):
                x,g=Tensor(10218,width),Tensor(10218,width)
                w=Tensor(width,3072,'i8')
                ws=Tensor(3072,1,'fp32')
                layer=NS(tp_size=1,bias=None,input_is_parallel=True,
                         params=(w,ws,None,None,None),scheme=NS(kernel=Scaled()))
                self.assertIs(self.env['project'](layer,x,g),result)
                q,s=self.calls[-1][3:5]
                self.assertEqual(calls[-1],(q,w,s,ws,'bf16',None))
                for k,v in (('tp_size',2),('bias',object()),('input_is_parallel',False),
                            ('params',(w,ws,object(),None,None)),('scheme',None)):
                    with patch.object(layer,k,v):
                        self.assertIsNone(self.env['project'](layer,x,g))
                bad=Tensor(10218,width,contiguous=False)
                self.assertIsNone(self.env['project'](layer,bad,g))
                layer.scheme.kernel.apply_weights=lambda:None
                self.assertIsNone(self.env['project'](layer,x,g))
        self.assertEqual(len(calls),2)

    def test_reject(self):
        for n,k,dtype in ((10220,3072,'bf16'),(10220,16384,'fp32')):
            with self.assertRaises(ValueError):
                self.env['_impl'](Tensor(n,k,dtype=dtype),Tensor(n,k,dtype=dtype))


if __name__=='__main__':
    unittest.main()
