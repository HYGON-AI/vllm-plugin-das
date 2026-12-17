from pathlib import Path
import csv
import json
import os
import tempfile
import unittest

from numa.p_local import cpus,select
from numa_evidence import launched,residence


class Check(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.all=set(range(480))
        self.line='HY4_N1 rank={} device={} pci=0000:{:02x}:00.0 node={} cpus=240\n'
        self.nodes={}
        for node,mask in enumerate(('0-119,240-359','120-239,360-479')):
            path=self.root/f'devices/system/node/node{node}'
            path.mkdir(parents=True)
            (path/'cpulist').write_text(mask)
            self.nodes.update({c:node for c in cpus(mask)})
            for i in range(8):
                pci=self.root/f'bus/pci/devices/0000:{8*node+i:02x}:00.0'
                pci.mkdir(parents=True)
                for k,v in {'numa_node':str(node),'local_cpulist':mask,'vendor':'0x1d94','device':'0x6430'}.items():
                    (pci/k).write_text(v)
        self.probe=lambda b:select(b,self.all,self.root)
        self.log=self.root/'server.log'
        self.log.write_text(''.join(self.line.format(i,i,15-i,(15-i)//8) for i in range(16)))

    def test_bdf(self):
        self.assertEqual(self.probe('0000:0C:00.0')[0],1)
        with self.assertRaises(ValueError):
            select('0000:0C:00.0',{3,4,5},self.root)
        for b in ('../abc','0000:01:00x0',''):
            with self.assertRaises(ValueError):
                self.probe(b)
        for cpu in ('5-2','-1','0-8,2',''):
            with self.assertRaises(ValueError):
                cpus(cpu)

    def test_launch(self):
        rec=launched(self.log,self.probe)
        self.assertEqual(rec[0]['node'],1)
        self.assertEqual(rec[15]['node'],0)
        self.log.write_text(self.log.read_text()+self.line.format(0,0,15,1))
        with self.assertRaises(ValueError):
            launched(self.log,self.probe)

    def test_observed(self):
        rec=launched(self.log,self.probe)
        sample=self.root/'run.host.csv'
        aff=sample.with_suffix('.affinity.json')
        workers={str(i+1):dict(title=f'VLLM::Worker_PCP{i}_EP{i}',cpus=rec[i]['cpus'])
                 for i in range(16)}
        aff.write_text(json.dumps(workers))
        with sample.open('w') as h:
            w=csv.writer(h)
            w.writerow(['pid','name','cpu'])
            for pid,v in workers.items():
                w.writerow([pid,v['title'],v['cpus'][0]])
        self.assertEqual(len(residence(sample,self.nodes,rec)),16)
        workers['1']['cpus']=list(self.all)
        aff.write_text(json.dumps(workers))
        with sample.open('a') as h:
            h.write('1,VLLM::Worker_PCP0_EP0,0\n')
        with self.assertRaises(ValueError):
            residence(sample,self.nodes,rec)
        self.assertEqual(residence(sample,self.nodes)[0]['changes'],1)


if __name__=='__main__':
    unittest.main()
