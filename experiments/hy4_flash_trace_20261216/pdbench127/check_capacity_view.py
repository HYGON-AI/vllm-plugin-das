"""No service, GPU or original run directory needed."""
import unittest
from capacity_view import budget, matched, repeated


class TestBudget(unittest.TestCase):
    def test_d(self):
        record = dict(concurrency=20, mean_output_tokens=848, mean_ttft_ms=1500, mean_tpot_ms=14)
        point = dict(tier=20, rps=2., target_fraction={'single_card_output_tpm':2*848*60/16/110000})
        values = budget(record, point)
        self.assertAlmostEqual(values[2], 34.59119497)
        self.assertAlmostEqual(values[5], 578.18181818)
        self.assertLess(values[-1], 0.683)
        self.assertGreater(values[-1], 0.682)

    def test_p(self):
        record = dict(concurrency=8, mean_output_tokens=1, mean_ttft_ms=500)
        point = dict(tier=8, rps=4., target_fraction={'single_card_input_tpm':0.2,
                                                      'single_card_uncached_input_tpm':0.16})
        values = budget(record,point)
        self.assertEqual(values[2],25.)
        self.assertEqual(values[5],320.)
        self.assertIsNone(values[-1])

    def test_pairs(self):
        record = dict(repeat=[dict(qpm=120),dict(qpm=180)])
        point = dict(tier=8,rps=2.5, delay_ms=2200, hit=0.94)
        lines = [dict(tier=f'c8_r{i}', failed=0, residual_ms=1000*i, prefill_ms=200*i)
                 for i in (2,1)]
        ref = repeated(record,point,lines)
        self.assertEqual((ref['lo'],ref['hi'],ref['other'],ref['prefill']), (2,3,1500,300))
        groups = dict(segment_pencode_1m_p={8:dict(ref,rps=3.75,delay=1100),7:ref},
                      segment_psegment_1m_p={8:ref,6:ref})
        [(tag,values)] = matched(groups)
        self.assertEqual(values[:7],[8,2.5,3.75,0.5,2200,1100,-0.5])
        lines[-1]['failed']=1
        with self.assertRaises(ValueError):
            repeated(record,point,lines)


if __name__=='__main__':
    unittest.main()
