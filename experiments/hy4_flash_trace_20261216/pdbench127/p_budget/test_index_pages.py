"""CPU tests for real IndexPool page layouts. No device kernels are timed."""
import importlib.util
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[4] / 'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash'


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/(name+'.py'))
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


pages = module('indexpool_prefix_plan')
step = module('pcp_index_step')


class TestPages(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[3, 7, -1, 1000], [3, 7, 8, 9],
                                 [3, 11, 8, 9], [3, 11, 8, -1]], dtype=torch.int32)
        self.owner = torch.tensor([0, 0, 1, 1, 2, 3, 3])
        self.upper = torch.tensor([0, 66, 143, 255, 210, 192, 148], dtype=torch.int32)
        self.cols = torch.arange(4, dtype=torch.int32)

    def plan(self):
        return list(pages.plan_pages(self.ids, self.owner, self.upper, 12, self.cols))

    def test_overlapping_prefix_and_mismatched_suffix(self):
        (physical, launches), = self.plan()
        self.assertEqual(physical.tolist(), [3, 7, 8, 9, 11, 8, 9])
        self.assertEqual([(x, y) for x, y, _ in launches], [(0, 4), (4, 7)])
        self.assertEqual(launches[1][2].tolist(), [0, 4, 5, 6])
        # A disagreement on even one jointly live page forbids a merge.
        self.ids[1, 1] = 5
        (physical, launches), = self.plan()
        self.assertEqual(len(launches), 3)
        self.assertEqual([(a,b) for a,b,_ in launches], [(0,2),(2,4),(4,7)])

    def test_budget_and_dead(self):
        with patch.object(pages, 'MAX_PACKED_PAGES', 5):
            a, b = self.plan()
            self.assertEqual(a[0].tolist(), [3, 7, 8, 9])
            self.assertEqual(b[0].tolist(), [3, 11, 8, 9])
            self.assertEqual(b[1][0][2].tolist(), [0,1,2,3])
        with patch.object(pages, 'MAX_PACKED_PAGES', 3), self.assertRaises(ValueError):
            self.plan()
        self.upper.zero_()
        self.ids.fill_(-1)
        self.assertEqual(self.plan(), [])

    def test_bad_live_input(self):
        for tensor, index, bad in ((self.ids,(1,3),12), (self.ids,(0,1),0), (self.ids,(2,3),-1),
                                    (self.upper,3,257), (self.upper,2,-1),
                                    (self.owner,0,1), (self.owner,3,99), (self.owner,1,-1)):
            before = tensor[index].item()
            tensor[index] = bad
            with self.assertRaisesRegex(ValueError, 'invalid owner'):
                self.plan()
            tensor[index] = before

    def test_payload_is_read_again_for_every_layer(self):
        cache = torch.zeros(13, 8768, dtype=torch.uint8)[1:,16:8464]
        query = torch.zeros(7,1,16,128,dtype=torch.float8_e4m3fn)
        weights = torch.ones(7,16)
        state = step.IndexStep(torch.arange(7), object(), 0, lambda x, mapping: x)
        calls = []
        def counted(*args):
            calls.append(1)
            return pages.plan_pages(*args)
        def metadata(lens, n):
            self.assertEqual(n,64)
            return lens.flatten()
        def score(qkv, kv, w, lens, maps, meta, width, *, is_prefill):
            self.assertTrue(is_prefill and kv.is_contiguous())
            self.assertTrue(torch.equal(meta,lens[:,0]))
            self.assertEqual(maps.stride(-1),1)
            raw = kv.view(-1,8448)[maps[0].long()]
            self.assertTrue(torch.equal(raw[:,0].int(),raw[:,8192:].view(torch.float32)[:,0].int()))
            return raw[:,8192:].view(torch.float32).reshape(1,width).repeat(len(lens),1)
        def select(x, bounds, k):
            y = torch.full((len(x),k),-1,dtype=torch.int32)
            for i,n in enumerate(bounds.tolist()):
                y[i,:n]=x[i,:n].int()
            return y
        for layer in range(12):
            cache[:,0] = torch.arange(12)+13*layer
            cache[:,8192:].view(torch.float32).copy_(cache[:,0,None].float())
            _, plan = state.pages(counted,self.ids,self.owner,self.upper,len(cache),256)
            got, n = pages.score_plan((metadata,score),query,cache.view(12,64,132),weights,
                                      self.upper,256,3,select,plan)
            self.assertEqual(n,3)
            for i,limit in enumerate(self.upper.tolist()):
                want = [int(self.ids[self.owner[i], j//64])+13*layer for j in range(limit)]
                self.assertEqual(got[i].tolist(),want+[-1]*(511-limit))
        self.assertEqual(len(calls),1)
        state.pages(counted,self.ids.clone(),self.owner,self.upper,12,256)
        self.assertEqual(len(calls),2)

    def test_random(self):
        rng=random.Random(60418)
        for _ in range(512):
            count,cols = rng.randint(1,16), rng.randint(1,21)
            table = torch.empty(count,cols+3,dtype=torch.int32)[:,1:1+cols]
            owners, lengths = [], []
            for i in range(count):
                size = rng.randint(0,9)
                owners.extend([i]*size)
                q = [rng.randint(0,cols*64) for _ in range(size)]
                if rng.randrange(6)==0:
                    q=[0]*size
                lengths.extend(q)
                table[i]=torch.tensor([rng.randint(1,60) for _ in range(cols)])
                if i:
                    prefix=rng.choice([cols,rng.randint(0,cols)])
                    prev=table[rng.choice([0,i-1]),:prefix]
                    table[i,:prefix]=torch.where((prev>0) & (prev<61),prev,table[i,:prefix])
                table[i,(max(q,default=0)+63)//64:]=rng.choice([-1,0,99])
            if not owners:
                continue
            owner = torch.tensor(owners)
            upper = torch.tensor(lengths,dtype=torch.int32)
            limit = rng.randint(cols,3*cols)
            with patch.object(pages, 'MAX_PACKED_PAGES', limit):
                plan = list(pages.plan_pages(table, owner, upper, 61, torch.arange(cols,dtype=torch.int32)))
            covered = set()
            for packed, launches in plan:
                self.assertLessEqual(len(packed),limit)
                self.assertTrue(((packed>0)&(packed<61)).all())
                for a,b,mapping in launches:
                    self.assertTrue(((mapping>=0)&(mapping<len(packed))).all())
                    actual = packed[mapping.long()]
                    for j in range(a,b):
                        self.assertNotIn(j,covered)
                        covered.add(j)
                        n = (lengths[j]+63)//64
                        self.assertTrue(torch.equal(actual[:n],table[owners[j],:n]))
            self.assertTrue(all(j in covered or not n for j,n in enumerate(lengths)))


if __name__=='__main__':
    unittest.main()
