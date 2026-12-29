# SPDX-License-Identifier: Apache-2.0
"""Check the isolated patch and its inactive paths without importing Torch."""
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace as NS, ModuleType
import unittest
from unittest.mock import patch
import stage_scratch as s


class TestScratch(unittest.TestCase):
    def test_plan(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/'src'
            src.mkdir()
            for name in s.FILES:
                base = 'overlays/rpc' if name=='mqa_rank_top511.py' else 'base/overlay'
                shutil.copyfile(root/base/'hcu_vllm_das/models/hy_v4_flash'/name,src/name)
            dest = Path(tmp)/'out'
            s.stage(src,dest)
            self.assertRaises(FileExistsError,s.stage,src,dest)
            (src/name).write_text('unknown')
            self.assertRaises(ValueError,s.stage,src,Path(tmp)/'refuse')
            code = (dest/'indexpool_prefix_plan.py').read_text()
        for mode, paired, capture, expect in [('off',True,False,1),('meta',True,False,0),
                                              ('reuse',False,False,1),('reuse',True,True,1)]:
            calls = []
            class T:
                shape = (1,512)
                dtype = 'float'
                is_cuda = True
                def __getitem__(self, key): return self
                def __getattr__(self, name): return lambda *a: self
                def numel(self): return 1
            t = T()
            def score(*args,**kw): return t
            def select(*args): return t
            def metadata(*args): calls.append(args)
            mock = NS(encoded_score=score,encoded_select=select,
                      paired_api=lambda api,sel: ((metadata,score),select) if paired else (api,sel))
            mod = ModuleType('sample.plan')
            mod.__package__='sample'
            torch = NS(cuda=NS(is_current_stream_capturing=lambda: capture),float32='float')
            with patch.dict('sys.modules',{'torch':torch,'sample.mqa_rank_adapter':mock}), \
                    patch.dict(os.environ,{'HY4_MQA_SCRATCH':mode}):
                exec(code,mod.__dict__)
                result,n = mod.score_plan((metadata,lambda *a,**k:t),t,t,t,t,512,1,select,[(t,[(0,1,t)])])
                self.assertEqual((n,len(calls)),(1,expect))
