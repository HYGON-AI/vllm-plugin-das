import unittest
from p_budget.overlap import step_layout


class StepLayoutTest(unittest.TestCase):
    live = dict(name='execute_context_1(4736)_generation_0(0)')
    idle = dict(name='execute_context_0(0)_generation_0(0)')

    def batch(self, positions=1, packed=False):
        sizes = [(656, 'Byte', 42)] if packed else [(512,'BFloat16',42),(64,'BFloat16',42)]
        sizes += [(3,'Long',positions),(128,'BFloat16',12),(3072,'BFloat16',1)]
        return [{'In msg nelems':n*296,'dtype':d} for n,d,count in sizes for _ in range(count)]

    def test_layouts(self):
        for name, slots, empty, pos, packed in [
            ('fix_p4jmap_1m',8,0,1,False), ('fix_p4drmap_256k',8,2,1,False),
            ('fix_p4rmap_1m',5,0,1,False), ('fix_p4dmap_256k',8,3,12,False),
            ('fix_p4wmap_256k',5,1,12,False), ('fix_p4map_1m',5,0,12,False),
            ('fix_p4kmap_1m',5,0,12,True)]:
            n=slots-empty
            shape=step_layout(name,[self.live]*n+[self.idle]*empty,self.batch(pos,packed)*n,n*41)
            self.assertEqual(shape,([self.live]*n,[296]*n))

    def test_malformed(self):
        for n,pos in ((4,1),(9,1),(8,12)):
            with self.assertRaises(ValueError):
                step_layout('fix_p4jmap_256k',[self.live]*n,self.batch(pos)*n,n*41)
        batch=self.batch()*8
        batch[82]={'In msg nelems':296*3,'dtype':'Long'}
        with self.assertRaises(ValueError):
            step_layout('fix_p4jmap_1m',[self.live]*8,batch,328)
