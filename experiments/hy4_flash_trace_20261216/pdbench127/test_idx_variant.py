"""Exercise run selection safely with isolated metadata. No connections or hardware."""
import unittest
from unittest.mock import patch
from pathlib import Path

import run_candidate as rc


class TestIndexSelection(unittest.TestCase):
    def test_identical_options(self):
        for profile in ('256k','1m'):
            with patch.object(rc,'inventory',side_effect=lambda **kw:
                              Path('/idx' if kw.get('indexed') else '/old')), \
                    patch.object(rc,'prompt_env',return_value={'PATH':'/cli'}):
                old = rc.setup('p4off',profile)
                cur = rc.setup('p4ioff',profile)
                self.assertEqual(old[0],cur[0])
                self.assertTrue(old[1]['PYTHONPATH'].startswith('/old:'))
                self.assertTrue(cur[1]['PYTHONPATH'].startswith('/idx:'))
                self.assertEqual(old[1].pop('PYTHONPATH')[4:],cur[1].pop('PYTHONPATH')[4:])
                self.assertEqual(old,cur)
                self.assertEqual(cur[1]['DG_W4A8_MLS_DECODE'],'4')
                self.assertEqual(cur[1]['DG_W4A8_MLS_DECODE_BF16'],'0')

    def test_names(self):
        for candidate,base in rc.INDEX.items():
            self.assertEqual(rc.CHOICES[candidate],rc.CHOICES[base])
            self.assertEqual(rc.FOUR[candidate],base)
            for b in ('256k','1m'):
                tag=rc.tag_for(candidate,b)
                self.assertEqual(tag,'fix_'+candidate+'_'+b)
                self.assertLessEqual(len(str(rc.ct.N/tag/'p/cc/tmp'/('x'*36)).encode()),107)

    def test_unsupported(self):
        with self.assertRaises(RuntimeError):
            rc.inventory(indexed=True)
        with self.assertRaises(RuntimeError):
            rc.inventory(fix=True,local=True,mls=True,budget=True,matched=True,tiled=True,indexed=True)

    def test_graph_trial(self):
        with patch.object(rc,'inventory',return_value=Path('/old')), \
                patch.object(rc,'prompt_env',return_value={'PATH':'/cli'}):
            p,base=rc.setup('p4off','256k')
            role,opts=rc.setup('p4goff','256k')
            self.assertEqual(role,p)
            self.assertEqual(opts,dict(base,HY4_WIDE_P_GRAPH='1'))
        for c in rc.GRAPH:
            with self.assertRaises(ValueError):
                rc.setup(c,'1m')

    def test_budget(self):
        with patch.object(rc,'large_control',side_effect=RuntimeError("not checked")):
            for name in rc.LARGE:
                with self.assertRaisesRegex(RuntimeError,"not checked"):
                    rc.setup(name,'1m')
        with patch.object(rc,'large_control') as gate, patch.object(rc,'inventory',return_value=Path('/same')), \
                patch.object(rc,'prompt_env',return_value={'PATH':'/cli'}):
            for profile in ('1m','256k'):
                self.assertEqual(rc.setup('p4boff',profile),rc.setup('p4off',profile))
                self.assertEqual(rc.MATCHED[rc.FOUR['p4boff']],'p65q256')
            self.assertEqual(gate.call_count,2)

    def test_long_compact(self):
        with self.assertRaises(RuntimeError):
            rc.inventory(mqa=True)
        with patch.object(rc,'inventory',side_effect=lambda **kw: Path('/compact' if kw.get('mqa') else '/base')), \
                patch.object(rc,'prompt_env',return_value={'PATH':'/cli'}), \
                patch.object(rc.ct,'N',Path('/nowhere')), \
                patch.dict(rc.FOUR,{'p4qmap':'p41off','p4cmap':'p41off'}):
            with self.assertRaises(ValueError):
                rc.setup('p4qmap','256k')
            p,control=rc.setup('p4cmap','1m')
            role,trial=rc.setup('p4qmap','1m')
            self.assertEqual(p,role)
            self.assertEqual(trial.pop('HY4_COMPACT_TRIAL'),'1')
            self.assertEqual(trial.pop('PYTHONPATH'),control.pop('PYTHONPATH').replace('/base:', '/compact:'))
            self.assertEqual(trial,control)
            self.assertEqual(trial['HCU_HY4_FLASH_P_PACKED_IDS'],'chunks')
        self.assertEqual(rc.FOUR['p4qmap'],'p41map')

    def test_chunks(self):
        with patch.object(rc,'inventory',side_effect=lambda **opts:Path('/chunk' if opts.get('chunks') else '/base')), \
                patch.object(rc,'prompt_env',return_value={'PATH':'/cli'}):
            for profile in ('1m','256k'):
                _,opts=rc.setup('p4coff',profile)
                _,base=rc.setup('p4off',profile)
                self.assertEqual(opts.pop('HCU_HY4_FLASH_P_PACKED_IDS'),'chunks')
                self.assertEqual(opts['PYTHONPATH'].split(':')[0],'/chunk')
                opts['PYTHONPATH']=opts['PYTHONPATH'].replace('/chunk:', '/base:')
                self.assertEqual(opts,base)
        with self.assertRaises(RuntimeError):
            rc.inventory(chunks=True)

    def test_kv(self):
        with patch('p_budget.kv_exchange.qualify',side_effect=ValueError('no result')), \
                patch.object(rc,'inventory',return_value=Path('/base')), \
                patch.object(rc,'prompt_env',return_value={'PATH':'/cli'}):
            with self.assertRaisesRegex(ValueError,'no result'):
                rc.setup('p4koff','1m')
        with patch('p_budget.kv_exchange.qualify') as probe, \
                patch.object(rc,'inventory',side_effect=lambda **opts:Path('/packed' if opts.get('packed_kv') else '/base')), \
                patch.object(rc,'prompt_env',return_value={'PATH':'/cli'}):
            for profile in ('1m','256k'):
                _,opts=rc.setup('p4koff',profile)
                _,base=rc.setup('p4off',profile)
                self.assertEqual(opts.pop('HCU_HY4_FLASH_P_KV_GATHER_656'),'1')
                self.assertEqual(opts['PYTHONPATH'].split(':')[0],'/packed')
                opts['PYTHONPATH']=opts['PYTHONPATH'].replace('/packed:', '/base:')
                self.assertEqual(opts,base)
            self.assertEqual(probe.call_count,2)
        with self.assertRaises(RuntimeError):
            rc.inventory(packed_kv=True)

    def test_warm_control(self):
        with patch.object(rc,'inventory',return_value=Path('/same')), \
                patch.object(rc,'prompt_env',return_value={'PATH':'/cli'}):
            for profile in ('256k','1m'):
                self.assertEqual(rc.setup('p4woff',profile),rc.setup('p4off',profile))
                self.assertEqual(rc.tag_for('p4woff',profile),'fix_p4woff_'+profile)
