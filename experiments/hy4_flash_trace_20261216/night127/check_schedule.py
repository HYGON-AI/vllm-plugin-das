"""Offline tests. No Docker, node, network or device operations."""
from contextlib import ExitStack
import datetime as dt
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import handover as h
import night as n


class Check(unittest.TestCase):
    def test_occupancy(self):
        smi = '\n'.join(f'{i} 39.0C 159W auto 900W 0% 0.0% 0.0% 0.0% Normal'
                        for i in range(16))
        pod = '\n'.join(f'- DCU{i} 空闲2分钟 - - - - 无运行任务' for i in range(16))
        pids = 'PIDs for KFD processes:\nEnd of SMI Log'
        self.assertTrue(h.free_cards(smi, pod, pids))
        self.assertFalse(h.free_cards(smi, pod, pids+'\nPID: 55'))
        self.assertFalse(h.free_cards(smi, pod.replace('DCU3','DCU0'), pids))
        self.assertFalse(h.free_cards(smi.replace('0% 0.0%', '1% 0.0%', 1), pod, pids))
        self.assertFalse(h.free_cards(smi.replace('0.0%', '0.1%', 1), pod, pids))
        self.assertFalse(h.free_cards(smi, pod.replace('- DCU1 ', '55 DCU1 '), pids))
        self.assertFalse(h.free_cards(smi, pod[:-2], pids))
        self.assertFalse(h.free_cards(smi, pod, ''))

    def test_time_window_and_busy(self):
        with patch.object(n,'now',return_value=n.START - dt.timedelta(seconds=1)):
            with self.assertRaises(InterruptedError):
                n.checkpoint()
        with patch.object(n,'now',return_value=n.END):
            with self.assertRaises(InterruptedError):
                n.checkpoint()
        with patch.object(n,'now',return_value=n.START), patch.object(n.time,'sleep'), \
             patch.object(n,'scan',side_effect=[(True,''),(False,''),OSError('test'),(True,''),(True,'')]) as scan:
            n.wait_free('test')
            self.assertEqual(scan.call_count,5)

    def test_sequence(self):
        events = []
        with tempfile.TemporaryDirectory() as folder, ExitStack() as es:
            root = Path(folder)
            def override(key, value):
                es.enter_context(patch.object(n,key,value))
            def ready(proc, path, role, args, cid, owner):
                events.append('start-'+role)
                owner.update(name=role)
            def client(cid, name, path, proc, owner, bucket=None):
                events.append('measure-'+(bucket or name))
                return True
            override('N',root)
            override('HERE',root)
            override('now',lambda:n.START)
            override('wait_free',lambda x:events.append('check-'+x))
            override('check_config',lambda:'mock-container')
            override('wait_ready',ready)
            override('bench',client)
            override('stop',lambda owner:events.append('stop-'+owner['name']))
            override('verify_release',lambda tag,cid: events.append('free-'+tag[-1]) or True)
            es.enter_context(patch.object(n.sys,'argv',['night.py','run']))
            es.enter_context(patch.object(n.signal,'signal'))
            es.enter_context(patch.object(n.subprocess,'Popen'))
            n.main()
            self.assertEqual(events, ['check-p','start-p','measure-p','stop-p','free-p',
                                      'check-d','start-d','measure-256k','measure-1m','stop-d','free-d'])
            with self.assertRaises(FileExistsError):
                n.main()

    def test_no_signal_for_mismatch(self):
        with patch.object(h.os,'pidfd_open',return_value=600), patch.object(h.os,'close'), \
                patch.object(h.signal,'pidfd_send_signal') as term, \
                patch.object(h,'docker_id',return_value='cid'), \
                patch.object(h,'alive',return_value=True), patch.object(h,'matches',return_value=False):
            info = dict(host=h.HOST,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                        wrapper=dict(pid=1), service=dict(pid=2,parent=1),container='cid',role='p')
            with self.assertRaises(RuntimeError):
                h.stop(info)
            term.assert_not_called()


if __name__ == '__main__':
    unittest.main()
