"""CPU-only ABI, page routing and causal masking tests. No device kernel is run."""
import ast
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

MODEL = Path(__file__).resolve().parents[4] / 'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash'
spec = importlib.util.spec_from_file_location('dg_indexpool', MODEL/'indexpool_deepgemm.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def selector():
    # Run the real fallback with vLLM imports omitted in this CPU-only environment.
    nodes=ast.parse((MODEL/'indexpool_ops.py').read_text()).body
    sel=next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name=='select_groups')
    sel.body=[n for n in sel.body if not isinstance(n,ast.ImportFrom)]
    ns={'torch':torch,'F':torch.nn.functional}
    exec(compile(ast.Module(body=[sel], type_ignores=[]),'selector','exec'),ns)
    return ns['select_groups']


class TestMqa(unittest.TestCase):
    def setUp(self):
        self.width=640
        self.owner=torch.tensor([0,0,0,0,2,2,2,2,3,3,3])
        self.bounds=torch.tensor([0,1,63,64,65,511,512,640,0,0,0],dtype=torch.int32)
        self.table=torch.full((4,15),-17,dtype=torch.int32)
        self.table[0,0]=10
        self.table[2,:10]=torch.tensor([3,2,6,4,9,1,8,5,10,7])
        self.table[3,:]=100000
        self.q=torch.zeros((11,1,16,128),dtype=torch.float8_e4m3fn)
        self.weights=torch.ones((11,16))
        buf=torch.full((12,8592),255,dtype=torch.uint8)[1:,16:16+8448]
        self.cache=buf.view(11,64,132)
        for i,page in enumerate(buf):
            page[:8192].fill_(i)
            page[8192:].view(torch.float32).copy_(torch.arange(64).float()+i*100)
        self.select=selector()
        self.calls=[]

    def plan(self,lens,n):
        self.assertEqual(n,64)
        self.assertEqual(lens.dtype,torch.int32)
        self.assertTrue(lens.is_contiguous())
        return lens.view(-1)

    def score(self,qkv,kv,w,lens,maps,meta,width,*,is_prefill):
        q,scales=qkv
        self.assertIsNone(scales)
        self.assertTrue(is_prefill)
        self.assertEqual(q.shape,(len(lens),1,16,128))
        self.assertEqual(w.shape,(len(lens),16))
        self.assertEqual(maps.shape,(len(lens),width//64))
        self.assertEqual(kv.shape[1:],(64,1,132))
        self.assertTrue(kv.is_contiguous())
        self.assertTrue(torch.equal(meta,lens[:,0]))
        self.assertTrue(torch.equal(maps,maps[0].expand_as(maps)))
        self.calls.append(len(lens))
        # Emulate ef0832's shared page map. Each key is scored by its scale.
        raw=kv.view(-1,8448)[maps[0].long()]
        vals=raw[:,8192:].view(torch.float32)
        self.assertTrue(torch.equal(raw[:,0].float()*100,vals[:,0]))
        out=vals.reshape(1,-1).repeat(len(lens),1)
        out[torch.arange(width)[None,:]>=lens]=torch.nan
        return out

    def invoke(self,chunk=3):
        return mod.score_deepgemm((self.plan,self.score),self.q,self.cache,self.weights,
                                   self.table,self.owner,self.bounds,self.width,chunk,self.select)

    def test_segmented_and_uninitialized(self):
        result,n=self.invoke()
        self.assertEqual(n,4)
        self.assertEqual(self.calls,[3,1,3,1])
        for row,(owner,length) in enumerate(zip(self.owner.tolist(),self.bounds.tolist())):
            order=sorted(range(length),key=lambda j:(int(self.table[owner,j//64]),j%64),reverse=True)
            want=sorted(order[:511])+[-1]*max(0,511-length)
            self.assertEqual(result[row].tolist(),want)
        self.assertTrue(torch.equal(result,self.invoke(12)[0]))

    def test_empty(self):
        self.bounds.zero_()
        result,n=self.invoke()
        self.assertTrue((result==-1).all())
        self.assertEqual(n,0)
        self.assertFalse(self.calls)

    def test_invalid_before_native(self):
        for x,i,bad in [(self.table,(0,0),0),(self.table,(2,9),11),(self.owner,2,-1),
                        (self.owner,3,4),(self.owner,7,1),(self.bounds,1,641),(self.bounds,1,-1)]:
            old=x[i].item()
            x[i]=bad
            with self.assertRaises(ValueError):
                self.invoke()
            x[i]=old
        with self.assertRaises(ValueError):
            self.invoke(0)
        self.assertFalse(self.calls)

    def test_worker_receipt(self):
        import io
        import sys
        from contextlib import redirect_stdout
        from types import SimpleNamespace as NS

        group=NS(rank_in_group=5)
        dist=NS(get_pcp_group=lambda:group,get_ep_group=lambda:group)
        receipt=io.StringIO()
        with patch.dict(sys.modules,{'vllm.distributed':dist}), patch.object(mod,'_reported_pid',None), \
                patch.object(os,'getpid',side_effect=[212,212,215]), redirect_stdout(receipt):
            for _ in range(3):
                mod.report_deepgemm(2015232,298,25920)
        lines=receipt.getvalue().splitlines()
        self.assertEqual(len(lines),2)
        self.assertIn('pid=212 pcp=5 ep=5 heads=16',lines[0])
        self.assertIn('pid=215 pcp=5 ep=5 heads=16',lines[1])

    def test_disabled(self):
        with patch.dict(os.environ,{'HY4_P_DG_MQA':'off'}):
            self.assertIsNone(mod.resolve_deepgemm(None,None))
        with patch.dict(os.environ,{'HY4_P_DG_MQA':'prefix','HY4_COMPACT_TRIAL':'1'}):
            with self.assertRaises(ValueError):
                mod.resolve_deepgemm(None,None)


if __name__=='__main__':
    unittest.main()
