"""Temporary paths and fakes only. No controller runs or SSH."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import controller as ct
import noon_p
import run_candidate as trial
from dfly_op import prepare_variant as variant
from build_pgraph_stage import build as build_p


class TestPause(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        p=patch.multiple(ct,N=self.root,STOP=self.root/'STOP')
        p.start()
        self.addCleanup(p.stop)

    def test_noon_window(self):
        ct.STOP.touch()
        old=noon_p.identity(ct.STOP)
        with patch.object(noon_p,'OLD_STOP',old), patch.object(ct,'now') as now:
            now.return_value=noon_p.START-ct.dt.timedelta(seconds=1)
            with self.assertRaisesRegex(RuntimeError,'approved start'):
                noon_p.retire_old_marker()
            self.assertTrue(ct.STOP.exists())
            now.return_value=noon_p.START+ct.dt.timedelta(days=1)
            with self.assertRaises(RuntimeError):
                noon_p.retire_old_marker()
            now.return_value=noon_p.START
            noon_p.retire_old_marker()
            self.assertTrue((self.root/noon_p.ARCHIVE).exists())
            self.assertFalse(ct.STOP.exists())
            ct.STOP.touch()
            with self.assertRaises(InterruptedError):
                ct.checkpoint()

    def test_second_stop(self):
        ct.STOP.touch()
        old=noon_p.identity(ct.STOP)
        ct.STOP.write_text('cancel')
        with patch.object(noon_p,'OLD_STOP',old), patch.object(ct,'now',return_value=noon_p.START):
            with self.assertRaisesRegex(RuntimeError,'new stop'):
                noon_p.retire_old_marker()
        self.assertEqual(ct.STOP.read_text(),'cancel')

    def test_stopped_before_touching_node(self):
        ct.STOP.touch()
        with patch.object(ct,'check_config',side_effect=AssertionError), \
             patch.object(sys,'argv',['test','pwideencode','256k','--attempt','2','--start']):
            with self.assertRaisesRegex(InterruptedError,'stop requested'):
                trial.main()
        self.assertTrue(ct.STOP.exists())
        self.assertEqual(list(self.root.iterdir()),[ct.STOP])

    def test_attempt_after_release(self):
        old=self.root/'segment_pwideencode_256k'
        (old/'p').mkdir(parents=True)
        state=old/'p/status.json'
        def retry():
            return trial.check_prior('pwideencode','256k',2)
        with self.assertRaisesRegex(RuntimeError,'already exists'):
            trial.check_prior('pwideencode','256k',1)
        state.write_text('{"phase":"starting"}')
        with self.assertRaisesRegex(RuntimeError,'still running'):
            retry()
        state.write_text('{"phase":"released","results":{},"idle16":true}')
        self.assertEqual(retry(),'segment_pwideencode_256k_r2')
        out=old/'kit_256k/out/p_only'
        out.mkdir(parents=True)
        (out/'result.json').touch()
        with self.assertRaisesRegex(RuntimeError,'requires review'):
            retry()
        state.write_text('{"phase":"released","results":{"256k":{"complete":true}}}')
        with self.assertRaisesRegex(RuntimeError,'replace'):
            retry()
        with self.assertRaisesRegex(RuntimeError,'provenance'):
            trial.tag_for('precord','256k',2)

    def test_layout(self):
        expected={'pencode':'segment_pencode','droute':'affinity_droute','dretain':'retention_dretain',
                  'dgraph':'graph_dgraph','pfix':'fix_pfix','drender':'render_drender','dpair':'trial_dpair'}
        for c,name in expected.items():
            self.assertEqual(trial.tag_for(c,'1m'),name+'_1m')
        build_p(self.root/'pgraph_stage')
        self.assertEqual(trial.checked_stage('segment_pwideencode_256k_r2'),self.root/'pgraph_stage')

    def test_compact_isolation(self):
        from build_render_stage import render_stage
        render_stage(self.root/'render_stage')
        tag=trial.tag_for('pcompactencode','1m')
        self.assertEqual(trial.checked_stage(tag),self.root/'render_stage')
        with patch.object(trial,'inventory',return_value=self.root) as fake, \
             patch.object(trial,'prompt_env',return_value={'PATH':'encoder'}):
            role,control=trial.setup('pencode','1m')
            self.assertEqual(role,'p')
            fake.assert_called_once_with(fix=True,combined=False)
            role,opts=trial.setup('pcompactencode','1m')
            fake.assert_called_with(fix=True,combined=True)
            self.assertEqual(opts,dict(control,HY4_COMPACT_TRIAL='1',HCU_HY4_FLASH_P_MQA='compact'))
            self.assertEqual(role,'p')
            with self.assertRaisesRegex(ValueError,'only on long'):
                trial.setup('pcompactencode','256k')
        log=self.root/'server.log'
        line='(Worker_PCP{}_EP{} pid=1234) INFO Flash P16 IndexPool prefix selector=compact stride=2015232\n'
        log.write_text('Flash P16 IndexPool prefix selector=compact stride=1\n'+line.format(0,0)*2)
        self.assertEqual(ct.compact_workers(log),{0:2015232})
        log.write_text(''.join(line.format(i,i) for i in range(16)))
        self.assertEqual(len(ct.compact_workers(log)),16)
        log.write_text(line.format(7,6))
        with self.assertRaisesRegex(RuntimeError,'unexpected MQA'):
            ct.compact_workers(log)

    def test_n1(self):
        build_p(self.root/'pgraph_stage')
        for key,ref in (('pn1encode','pencode'),('pn1wideencode','pwideencode')):
            with patch.object(trial,'inventory',return_value=self.root) as inv, \
                 patch.object(trial,'prompt_env',return_value={'PATH':'encoder'}):
                role,control=trial.setup(ref,'256k')
                role,selected=trial.setup(key,'256k')
                self.assertEqual(role,'p')
                self.assertEqual(selected,dict(control,HY4_P_N1='1'))
                inv.assert_called_with(fix=True,local=True)
                self.assertEqual(trial.checked_stage(trial.tag_for(ref,'256k')),
                                 trial.checked_stage(trial.tag_for(key,'256k')))

    def test_dpair_isolation(self):
        dest=self.root/'variants/dfly_pair_v1'
        dest.parent.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            variant.build(Path(__file__).resolve().parents[3],dest)
        r,opts=trial.setup('dpair','256k')
        self.assertEqual(r,'d')
        self.assertEqual(opts['HCU_HY4_FLASH_DFLY_PAIR_NORM'],'1')
        self.assertEqual(opts['HY4_D_BUDGET'],'128')
        self.assertEqual(opts['HY4_D_ROUTE'],'1')
        self.assertNotIn('HY4_D_GRAPH_TRIAL',opts)
        self.assertEqual(opts['PYTHONPATH'].split(':')[0],str(dest/variant.SRC))
        (dest/variant.MODULE/'dfly.py').write_text('# altered in temporary copy only')
        with self.assertRaises(RuntimeError):
            trial.setup('dpair','256k')


if __name__=='__main__':
    unittest.main()
