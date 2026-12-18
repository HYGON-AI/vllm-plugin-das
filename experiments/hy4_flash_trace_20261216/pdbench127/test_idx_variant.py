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

    def test_deepgemm(self):
        with self.assertRaises(RuntimeError):
            rc.inventory(dg_mqa=True)
        with patch.object(rc,'inventory',side_effect=lambda **kw: Path('/dg' if kw.get('dg_mqa') else '/base')), \
                patch.object(rc,'prompt_env',return_value={'PATH':'/cli'}), \
                patch.dict(rc.FOUR,{'p4dmap':'p41off','p4cmap':'p41off','p4map':'p41off'}):
            for bucket,base in (('256k','p4map'),('1m','p4cmap')):
                role,control=rc.setup(base,bucket)
                trial,options=rc.setup('p4dmap',bucket)
                self.assertEqual(role,trial)
                self.assertEqual(options.pop('HY4_P_DG_MQA'),'prefix')
                self.assertEqual(options.pop('PYTHONPATH'),control.pop('PYTHONPATH').replace('/base:', '/dg:'))
                self.assertEqual(options,control)
        self.assertEqual(rc.FOUR['p4dmap'],'p41map')

    def test_deepgemm_evidence(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            log=Path(tmp)/'server.log'
            lines=[f'HY4 P DeepGEMM MQA pid={500+i} pcp={i} ep={i} heads=16 stride=2015232 rows=298 width=25920\n'
                   for i in range(16)]
            log.write_text(''.join(lines[:-1]+lines[:1]))
            self.assertEqual(len(rc.ct.deepgemm_workers(log)),15)
            log.write_text(''.join(lines))
            self.assertEqual(len(rc.ct.deepgemm_workers(log)),16)
            log.write_text(lines[0]+lines[1].replace('pid=501','pid=500'))
            with self.assertRaises(RuntimeError):
                rc.ct.deepgemm_workers(log)
            log.write_text(lines[0]+lines[0].replace('pid=500','pid=600'))
            with self.assertRaises(RuntimeError):
                rc.ct.deepgemm_workers(log)
            log.write_text(lines[0].replace('ep=0','ep=1'))
            with self.assertRaises(RuntimeError):
                rc.ct.deepgemm_workers(log)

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

class TestTraceReview(unittest.TestCase):
    def test_require_all_workers(self):
        from p_budget.dg_mqa_trace import review
        import gzip
        import json
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            def emit(i,name):
                with gzip.open(path/f'torch_rank{i}.42.pt.trace.json.gz','wt') as stream:
                    json.dump({'traceEvents':[{'name':name,'cat':'kernel','dur':3}]},stream)
            symbol='deepgemm::paged_mqa_logits_prefill_fp8_kernel<16, 64, false, true>'
            for r in range(15):
                emit(r,symbol)
            self.assertFalse(review(path)['verified'])
            emit(15,'aiter_paged_mqa_hcu::paged_mqa_mls_single')
            self.assertFalse(review(path)['verified'])
            emit(15,symbol)
            self.assertTrue(review(path)['verified'])


class TestIndexStep(unittest.TestCase):
    def test_only_switch_overlay_and_step(self):
        aliases = {key:'p41off' for key in ('p4map','p4cmap','p4dmap','p4rmap','p4drmap','p4jmap')}
        with patch.object(rc,'inventory',side_effect=lambda **kw: Path('/reuse' if kw.get('index_step') else '/orig')), \
                patch.object(rc,'prompt_env',return_value={'PATH':'/cli'}), patch.dict(rc.FOUR, aliases):
            for name in ('p4rmap','p4drmap','p4jmap'):
                for bucket in ('256k','1m'):
                    ref = 'p4dmap' if name != 'p4rmap' else ('p4map' if bucket=='256k' else 'p4cmap')
                    _, control = rc.setup(ref, bucket)
                    role, test = rc.setup(name, bucket)
                    self.assertEqual(role, 'p')
                    self.assertEqual('fix_'+name+'_'+bucket, rc.tag_for(name, bucket))
                    self.assertEqual(test.pop('HY4_P_INDEX_STEP'), '1')
                    self.assertEqual(test.pop('PYTHONPATH'),control.pop('PYTHONPATH').replace('/orig:', '/reuse:'))
                    self.assertEqual(control,test)
        for name in rc.REUSE:
            self.assertEqual(rc.FOUR[name],'p41map')
            self.assertEqual(rc.CHOICES[name],rc.CHOICES['p41map'])
        with self.assertRaises(RuntimeError):
            rc.inventory(index_step=True)

    def test_page_join_evidence(self):
        from tempfile import TemporaryDirectory
        with self.assertRaises(RuntimeError):
            rc.inventory(join_pages=True)
        hits={i: {'pid': 2000+i} for i in range(16)}
        with TemporaryDirectory() as root:
            log=Path(root)/"server.log"
            lines=[f"HY4 P MQA joined pid={2000+i} live=6 groups=3\n" for i in range(16)]
            log.write_text("".join(lines[:-1]+lines[:1]))
            self.assertEqual(len(rc.ct.joined_workers(log,hits)),15)
            log.write_text("".join(lines))
            self.assertEqual(set(rc.ct.joined_workers(log,hits)),set(range(16)))
            for pid,g in [(777,3),(2000,2),(2000,6),(2000,0)]:
                log.write_text(f"HY4 P MQA joined pid={pid} live=6 groups={g}\n")
                with self.assertRaises(RuntimeError):
                    rc.ct.joined_workers(log,hits)

    def test_require_all_position_and_key_calls(self):
        from p_budget.communications import validate_index_step
        calls = [('Engram ID','Int'),('Engram rows','BFloat16'),('Index keys','BFloat16'),
                 ('Index positions','Long')] + 11*[('Index keys','BFloat16')] + 42*[
                 ('KV latent','BFloat16'),('K RoPE','BFloat16')] + [('Hidden','BFloat16')]
        events = [dict(step=s,site=kind,dtype=dtype) for s in range(5) for kind,dtype in calls]
        validate_index_step(events)
        extended = [dict(step=s,site=kind,dtype=dtype) for s in range(9) for kind,dtype in calls]
        for count in range(5,9):
            validate_index_step(extended[:100*count])
        for case in (events[:400], extended[:799], extended, extended[:400]+extended[500:]):
            with self.assertRaises(ValueError):
                validate_index_step(case)
        for idx in [3, 107, 201, 395, 499]:
            with self.assertRaises(ValueError):
                validate_index_step(events[:idx]+events[idx+1:])
        with self.assertRaises(ValueError):
            validate_index_step(events+[events[3]])
        with self.assertRaises(ValueError):
            validate_index_step(events[:3]+[dict(events[3],dtype='Int')]+events[4:])

class TestProfileCoverage(unittest.TestCase):
    def test_diagnostic_slots(self):
        import ast
        import json
        import hashlib
        import re
        root=Path(__file__).parent
        source=(root/'trace_only.py').read_bytes()
        self.assertEqual(hashlib.sha256(source).hexdigest(),
                         json.loads((root/'kit_sources.json').read_bytes())['trace_only.py'])
        # Keep the post-score wrapper offline: load only its pure context check.
        fn=next(n for n in ast.parse(source).body if getattr(n,'name','')=='validate_contexts')
        ns={'re':re}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'context_check','exec'),ns)
        ctx='execute_context_5(23680)_generation_0(0)'
        empty='execute_context_0(0)_generation_0(0)'
        def build(names):
            return [dict(path=str(i),contexts=list(names)) for i in range(16)]
        verify=ns['validate_contexts']
        for n in range(5,9):
            verify(build([empty]*(8-n)+[ctx]*n),8)
        mismatch=build([ctx]*8)
        mismatch[12]['contexts'][1]=empty
        for bad in (build([empty]+[ctx]*4),build([ctx]*9),mismatch,build([ctx]*6)[:-1],
                    build([ctx]*6+['execute_context_0(0)_generation_5(30)'])):
            with self.assertRaises(ValueError):
                verify(bad,8)
