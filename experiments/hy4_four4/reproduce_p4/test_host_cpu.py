# SPDX-License-Identifier: Apache-2.0
"""Validate the optional pinned lookup selection without importing a device backend."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

BASE=Path(__file__).resolve().parent/'overlays/ep4_host/hcu_vllm_das/models/hy_v4_flash'
KEY='HCU_HY4_FLASH_EP4_PINNED_ENGRAM'


def load_helper(name, env):
    tree=ast.parse((BASE/'engram_ep8.py').read_text())
    fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name)
    exec(compile(ast.Module([fn],type_ignores=[]),'engram_ep8.py','exec'),env)
    return env[name]


class PinnedSelection(unittest.TestCase):
    def test_default_and_rejections(self):
        env={}
        check=load_helper('ep4_host_enabled',{'os':NS(environ=env)})
        for size in (4,8):
            self.assertFalse(check(None,size))
        env[KEY]='1'
        with self.assertRaises(ValueError):
            check(None,8)
        env[KEY]='true'
        with self.assertRaises(ValueError):
            check(None,4)

    def test_producer(self):
        mock=NS(ep4_producer=lambda config:config)
        env={'os':NS(environ={KEY:'1'}),'__name__':'dummy.engram_ep8','__package__':'dummy'}
        check=load_helper('ep4_host_enabled',env)
        with patch.dict('sys.modules',{'dummy.indexpool_dynamic_gate':mock}):
            self.assertTrue(check(True,4))
            with self.assertRaises(ValueError):
                check(False,4)

    def test_lookup_table(self):
        seen=[]
        def lookup(hashes,tables,starts,slots,out):
            seen.append((tables,starts,slots,out))
        ops=NS(vllm=NS(hcu_hyv4_flash_engram_ep8=lookup))
        env={'torch':NS(ops=ops,bfloat16='bf16'),'WIDTH':96}
        prepare=load_helper('prepare_rows',env)
        hashes=NS(shape=(4,2,16),new_empty=lambda shape,dtype:(shape,dtype))
        for offload in (False,True):
            embeddings=[NS(embedding=NS(weight=i),cpu_offload=offload,
                           _uva_weight=i+10,vocab_start=i) for i in range(4)]
            out=prepare(hashes,embeddings,2048)
            self.assertEqual(out,((4,2,16,96),'bf16'))
            self.assertEqual(seen[-1],([10,11,12,13] if offload else [0,1,2,3],
                                        [0,1,2,3],2048,out))


if __name__=='__main__':
    unittest.main()
