"""Test paired empty, nonempty and legacy dispatch without a GPU."""
import ast
import contextlib
from pathlib import Path
import os
from types import SimpleNamespace as NS
from unittest.mock import patch,Mock
import unittest

def staging():
    p=Path(__file__).resolve().parents[3]/'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/megamoe_w4a8.py'
    node,=[x for x in ast.parse(p.read_text()).body if getattr(x,'name',None)=='_FlashW4A8Staging']
    env=dict(os=os,_retirement_scope=lambda *_:contextlib.nullcontext(),stage_ct_w4a8=Mock())
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),env)
    return env['_FlashW4A8Staging'],env['stage_ct_w4a8']

class Base:
    def __init__(self,mega,buf,hang_fix):
        self.mega,self.buffer,self.l1,self.l2=mega,buf,(1,2),(3,4)
    def run(self,out,x,ids,weights):
        if x.shape[0] or self.stage_empty:
            self.stage(x,ids,weights)
        self.launch(out)
    def launch(self,out):
        self.mega.launch(out)

class TestStaging(unittest.TestCase):
    def test_routes(self):
        for mls in (False,True):
            mixin,legacy=staging()
            class Impl(mixin,Base): pass
            mega=Mock()
            mega._C.w4a8_mls_repack_weights.return_value=(NS(ndim=5),2,NS(ndim=5),4)
            buf=NS(_w4a8_mls=object() if mls else None)
            with patch.dict(os.environ,DG_W4A8_MLS=str(int(mls))):
                unit=Impl(mega,buf,hang_fix=False)
                for n in (0,1,256):
                    unit.run(NS(shape=(n,)),Mock(shape=(n,)),Mock(),Mock())
                self.assertEqual(mega.launch.call_count,3)
                self.assertEqual(mega._C.w4a8_mls_repack_weights.call_count,int(mls))
                self.assertEqual(legacy.call_count,0 if mls else 2)
                self.assertEqual([c.args[4] for c in mega.mega_moe_preprocess.call_args_list],[0,1,256] if mls else [])
            with patch.dict(os.environ,DG_W4A8_MLS='1'):
                with self.assertRaises(RuntimeError): Impl(mega,NS(),hang_fix=False)
if __name__=='__main__':unittest.main()
