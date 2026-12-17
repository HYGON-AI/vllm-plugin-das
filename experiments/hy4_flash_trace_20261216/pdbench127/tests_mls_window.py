"""No device access. Validate MLS guards and the one-off reservation cutover."""
import ast
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import window_p as win


def tile_fn():
    name='flash_p16_capacity'
    path=Path(__file__).resolve().parents[3]/'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/megamoe_w4a8.py'
    node,=[x for x in ast.parse(path.read_text()).body if getattr(x,'name',None)==name]
    env={'os':os}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
    return env[name]


class TestMLS(unittest.TestCase):
    def test_tile(self):
        capacity=tile_fn()
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(capacity(3072,16,16),3072)
            self.assertEqual(capacity(32,1,8),32)
        flags=dict(HCU_HY4_FLASH_MLS_TILE64='1',DG_W4A8_MLS='1',W4A8_HANG_FIX='0',
                   DG_MEGA_PEER_MEMORY='ipc')
        with patch.dict(os.environ,flags,clear=True):
            for size in (64,1280,3072,4608):
                self.assertEqual(capacity(size,16,16),64)
            for case in ((63,16,16),(3072,8,16),(3072,16,8)):
                with self.assertRaises(ValueError): capacity(*case)
            for key in flags:
                with patch.dict(os.environ,{key:'bad'}),self.assertRaises(ValueError):
                    capacity(3072,16,16)

    def test_clock(self):
        sec=dt.timedelta(seconds=1)
        for window,a,b in (('evening',win.START,win.END),('night',win.REOPEN,win.LIMIT)):
            self.assertTrue(win.check_window(window,a))
            self.assertTrue(win.check_window(window,b-sec))
            self.assertFalse(win.check_window(window,a-sec))
            self.assertFalse(win.check_window(window,b))

    def test_stop(self):
        with TemporaryDirectory() as tmp:
            marker=Path(tmp)/'STOP'
            stamp=win.END.timestamp()
            with patch.multiple(win.ct,N=Path(tmp),STOP=marker),patch.object(win.ct,'now',return_value=win.REOPEN) as clock:
                for msg,t in ((b'manual',stamp),(win.MARK,stamp-1),(win.MARK,stamp+200)):
                    marker.write_bytes(msg)
                    os.utime(marker,(t,t))
                    with self.assertRaises(RuntimeError): win.resume()
                    self.assertEqual(marker.read_bytes(),msg)
                os.utime(marker,(stamp,stamp))
                clock.return_value=win.REOPEN-dt.timedelta(seconds=1)
                with self.assertRaises(RuntimeError): win.resume()
                clock.return_value=win.REOPEN
                win.resume()
                self.assertFalse(marker.exists())
                self.assertEqual((Path(tmp)/'STOP_20261217_2152').read_bytes(),win.MARK)

    def test_retry_only_unstarted(self):
        with TemporaryDirectory() as tmp,patch.multiple(win.ct,N=Path(tmp)),patch.object(win.ct,'say'):
            n=Path(tmp)
            with self.assertRaises(FileNotFoundError): win.night_plan()
            for bucket,trial in [('256k','ptoff'),('1m','ptmap')]:
                root=n/win.rc.tag_for(trial,bucket)
                d=root/'p'
                log=d/'services/p16/server.log'
                log.parent.mkdir(parents=True)
                result=root/('kit_'+bucket)/'out/p_only/result.json'
                result.parent.mkdir(parents=True)
                ok=dict(complete=True,client_exit=1,failures=['C9'])
                (d/'status.json').write_text(json.dumps(dict(phase='released',idle16=True,
                                                          results={bucket:ok})))
                for fname in ('numa_check','prompt_activation'):
                    (d/(fname+'.json')).write_text('{"verified":true}')
                r=dict(role='p',profile='hy4-flash-'+bucket,repeat=2,tiers=[dict(
                    runs=2,num_prompts=80,completed=80,repeat=[{},{}])])
                result.write_text(json.dumps(r))
                log.write_text('KERNEL VMFault')
                with self.assertRaises(RuntimeError): win.night_plan()
                log.write_text('ok')
                self.assertEqual(len(win.night_plan()),3 if trial=='ptoff' else 2)
                r['tiers'][0]['completed']=79
                result.write_text(json.dumps(r))
                with self.assertRaises(RuntimeError): win.night_plan()
                r['tiers'][0]['completed']=80
                result.write_text(json.dumps(r))
            (n/win.rc.tag_for('ptoff','1m')).mkdir()
            with self.assertRaises(RuntimeError): win.night_plan()

    def test_busy(self):
        with patch.object(win.ct,'scan',side_effect=[(False,''),(True,''),(False,''),(True,''),(True,'')]) as scan, \
             patch.object(win.ct,'checkpoint'),patch.object(win.ct,'say'),patch.object(win.ct.time,'sleep'):
            win.ct.wait_free('offline')
            self.assertEqual(scan.call_count,5)

    def test_proof(self):
        with TemporaryDirectory() as tmp,patch.multiple(win.ct,N=Path(tmp),HERE=Path(tmp)):
            d=Path(tmp)/'mls_check_1234567890123456789'
            src=Path(tmp)/'mls16'
            d.mkdir()
            src.mkdir()
            names=('tile64.py','probe.py','verify.py','flash_ref.py')
            for f in names:
                for path in (src,d): (path/f).write_bytes(f.encode())
            pin={f:hashlib.sha256(f.encode()).hexdigest() for f in names}
            (d/'launch.json').write_text(json.dumps(dict(container='test',hashes=pin)))
            (d/'passed.json').write_text(json.dumps(dict(case='tile64',ranks=16,checks=64,
                transport='ipc',capacity=64,worst_relative_l2=.02,performance_measured=True,
                layout={'64':{'local_bytes':126747136}})))
            (d/'exit.txt').write_text('0')
            (d/'console.log').write_text('')
            win.qualified(d.name,'test')
            with self.assertRaises(RuntimeError): win.qualified(d.name,'other')
            (d/'console.log').write_text('HSA_STATUS_ERROR')
            with self.assertRaises(RuntimeError): win.qualified(d.name,'test')
            (d/'console.log').write_text('')
            (d/names[0]).write_bytes(b'changed')
            with self.assertRaises(RuntimeError): win.qualified(d.name,'test')





class TestFourNight(unittest.TestCase):
    def test_new_plan(self):
        with TemporaryDirectory() as tmp, patch.multiple(win.ct,N=Path(tmp)), \
                patch.object(win,'completed') as done, patch.object(win.rc,'checked_stage'), \
                patch.object(win.rc,'setup') as setup:
            log=Path(tmp)/'fix_p4off_256k/p/trace_check/trace_report.json'
            log.parent.mkdir(parents=True)
            ranks=[{'top_us':[['w4a8_mls_decode_4w_kernel<false, true>',10]]} for i in range(16)]
            def save():
                log.write_text(json.dumps({'n':16,'ranks':ranks}))
            def opts(c,b):
                return 'p',{'DG_W4A8_MLS_DECODE':'4','DG_W4A8_MLS_DECODE_BF16':'0',
                            'HY4_FLASH_MAP_SHA256':'digest' if c.endswith('map') else ''}
            setup.side_effect=opts
            save()
            self.assertEqual(win.four_plan(),[('p4map','256k'),('p4off','1m'),('p4map','1m')])
            done.assert_called_once_with('p4off','256k')
            ranks[0]['top_us'][0][0]='w4a8_mls_decode_4w_kernel<true, true>'
            save()
            with self.assertRaises(RuntimeError): win.four_plan()
            ranks.pop(0)
            save()
            with self.assertRaises(RuntimeError): win.four_plan()


if __name__=='__main__':
    unittest.main()
