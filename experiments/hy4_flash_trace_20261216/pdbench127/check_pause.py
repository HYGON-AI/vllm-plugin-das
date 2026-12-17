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
