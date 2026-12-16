"""No SSH, inference, signal, shell or device calls. Simulate one complete run."""
import datetime as dt
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock, patch

import controller as n
from report_internal import assess
import host_samples as hs
from host_report import report
from handover import free_cards
from trace_gaps import intersect, union


class Checks(TestCase):
    def mock(self, obj, name, value):
        p=patch.object(obj,name,value)
        self.addCleanup(p.stop)
        return p.start()

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        for k in ['N','HERE']:
            self.mock(n,k,self.base)
        self.mock(n,'STOP',self.base/'STOP')
        self.mock(n,'say',Mock())
        self.mock(n,'now',lambda:n.START)
        self.mock(n,'cancel',False)
        self.mock(n,'scan',Mock(side_effect=AssertionError('no devices')))
        self.mock(n.subprocess,'Popen',Mock(side_effect=AssertionError('no subprocesses')))
        self.mock(n,'stop',Mock(side_effect=AssertionError('no signals')))

    def test_window(self):
        self.assertEqual(n.START.astimezone(dt.timezone.utc).isoformat(),'2026-12-16T15:55:00+00:00')
        self.mock(n,'now',lambda:n.START-dt.timedelta(seconds=1))
        self.assertRaises(InterruptedError,n.wait_free,'p')
        self.mock(n,'now',lambda:n.START+dt.timedelta(days=1))
        n.checkpoint()
        n.STOP.touch()
        self.assertRaises(InterruptedError,n.wait_free,'p')

    def test_occupancy(self):
        self.mock(n,'scan',Mock(side_effect=[(True,''),(False,''),ValueError(),(True,''),(True,'')]))
        self.mock(n.time,'sleep',Mock())
        n.wait_free('d')
        self.assertEqual(n.scan.call_count,5)
        self.assertEqual([c.args[0] for c in n.time.sleep.call_args_list],[3,30,30,3])
        n.stop.assert_not_called()
        cards='\n'.join(f'{i} 40C 158W auto 900W 0% 0.0% 0.0% 0.0% Normal' for i in range(16))
        jobs='\n'.join(f'- DCU{i} 空闲 - 无运行任务' for i in range(16))
        end='End of SMI Log'
        self.assertTrue(free_cards(cards,jobs,end))
        self.assertFalse(free_cards(cards.replace(' 0% ',' 1% ',1),jobs,end))
        self.assertFalse(free_cards(cards,jobs,end+'\nPID: 129'))
        self.assertFalse(free_cards(cards,jobs.replace('DCU1 ','DCU0 '),end))
        self.assertFalse(free_cards(cards,jobs.replace('- DCU1 ','1234 DCU1 '),end))

    def test_identity(self):
        proc=Mock()
        proc.poll.return_value=None
        self.mock(n,'matches',Mock(side_effect=[True,False]))
        self.assertRaises(RuntimeError,n.healthy,proc,{'wrapper':{},'service':{}})

    def test_sequential_and_result(self):
        events=[]
        def ready(server,path,name,args,cid,owner):
            self.assertFalse(any(k[0]=='start' for k in events[-1:]))
            events.append(('start',name))
            owner.update(service={},wrapper={},name=name)
            (path/'state.json').write_text((self.base/f'checked_{name}.json').read_text().join(['{"argv":','}']))
        def cmd(cmd,log,proc,owner):
            role=owner['name']
            if log.name=='trace.log':
                events.append(('trace',role))
                return 0
            self.assertEqual(cmd[3],role)
            bucket=cmd[2]
            events.append((role,bucket))
            output=Path(cmd[5])/'out'/(role+'_only')
            output.mkdir(parents=True)
            data=dict(role=role,profile='hy4-flash-'+bucket,submission_grade=False,baseline_metrics=None,
                      checks=[dict(id='C8',status='FAIL')],tiers=[{},{}])
            (output/'result.json').write_text(json.dumps(data))
            return 1
        for side in 'pd':
            (self.base/f'checked_{side}.json').write_text(json.dumps(['vllm','serve','--max-num-batched-tokens','128','--max-num-scheduled-tokens','128']))
        self.mock(n,'wait_free',lambda name:events.append(('check',name)))
        self.mock(n,'check_config',lambda:'container')
        self.mock(n,'wait_ready',ready)
        self.mock(n,'command',cmd)
        self.mock(n,'matches',lambda v:True)
        self.mock(n,'stop',lambda owner:events.append(('stop',owner['name'])))
        self.mock(n,'verify_release',lambda tag,cid:events.append(('free',tag[-1])) or True)
        self.mock(n.signal,'signal',Mock())
        self.mock(n.sys,'argv',['controller.py','run'])
        proc=Mock()
        proc.poll.return_value=None
        proc.wait.return_value=0
        self.mock(n.subprocess,'Popen',Mock(return_value=proc))
        def hold(seconds):
            events.append(('hold','d'))
            (self.base/'base1m/d/NEXT').touch()
        self.mock(n.time,'sleep',hold)
        n.main()
        self.assertEqual(events,[(k,v) for role in 'pd' for bucket in ('256k','1m') for k,v in
            [('check',role),('start',role),(role,bucket),('trace',role)]
            + ([('hold','d')] if role=='d' and bucket=='1m' else []) + [('stop',role),('free',role)]])
        self.assertEqual(json.loads((self.base/'overview.json').read_text())['completed']['base1m_d']['1m']['failures'],['C8'])
        self.assertRaises(FileExistsError,n.main)
        self.assertEqual(n.subprocess.Popen.call_count,4)

    def test_grades(self):
        raw=dict(profile='hy4-flash-256k',declared={'serve.tp':16,'hardware.gpu_count':16},
                 checks=[dict(id='C8',status='FAIL')],submission_grade=False)
        def row(index,delay):
            return dict(concurrency=index,mean_tpot_ms=delay,mean_ttft_ms=delay,verdict='FAIL',
                        repeat=[{},{}],qpm=12,prefix_hit=.9999,single_card_input_tpm=9200000,
                        single_card_uncached_input_tpm=400000,single_card_output_tpm=120000)
        p=assess(dict(raw,role='p',tiers=[row(1,7000),row(2,6999)]))
        assert p['internal_eligible_point']['tier']==2
        assert not p['internal_eligible_point']['meets_both']
        d=assess(dict(raw,role='d',tiers=[row(1,25),row(2,26),row(4,21)]))
        assert d['internal_eligible_point']['tier']==1 and d['kit_baseline'] is None
        assert d['failed_or_skipped']==['C8'] and d['kit_grade'] is False

    def test_schedstat(self):
        cid='b'*64
        self.mock(hs,'PROC',self.base)
        own=dict(container=cid,service=dict(pid=12,start='5'))
        for pid in (12,13,14,15):
            proc=self.base/str(pid)
            proc.mkdir()
            def write(key,value):
                (proc/key).write_text(value)
            write('cgroup','docker/'+(cid if pid!=15 else 'c'*64))
            write('cmdline','VLLM::Worker_DP12_EP12')
            write('stat',str(pid)+' (a b) S '+'0 '*18+'5 '+'0 '*16+'42')
            write('schedstat','101 202 10')
        self.mock(hs.subprocess,'check_output',lambda *a,**k:'PID PPID\n12 8\n13 12\n14 10\n15 12\n')
        self.mock(hs.os,'sched_getaffinity',lambda pid:{42})
        assert hs.workers(own)=={13:('5','VLLM::Worker_DP12_EP12',{42})}
        p=self.base/'sample.csv'
        p.write_text('mono_ns,pid,name,cpu,runtime_ns,rq_wait_ns,slices\n0,13,worker,4,0,0,1\n10000000,13,worker,2,2000000,5000000,2\n')
        row=next(report(p))
        assert row['run_ms']==2 and row['queue_wait_pct']==50 and row['changed_sample_cpu']==1

    def test_intervals(self):
        self.assertEqual(union([(1,3),(4,5),(2,4),(9,10)]),[(1,5),(9,10)])
        self.assertEqual(list(intersect([(1,4),(8,11)],[(0,3),(4,7),(9,10)])),[(1,3),(9,10)])


if __name__=='__main__':
    main()
