"""Trace windows must distinguish host latency, copy events and GPU holes."""
import unittest

from p_budget.mqa_windows import preparation


class PrefixTest(unittest.TestCase):
    def test_intervals(self):
        def launch(start, dur, stream=10, kind=None):
            event = dict(ts=start, dur=dur, tid=stream, cat='kernel', name='other')
            if kind:
                event.update(cat='gpu_memcpy', args=dict(bytes=96,kind=kind))
            return event,dict(dur=1000)
        seq = [launch(0,10),launch(1,500,stream=11,kind='DtoH'),launch(3,4),launch(13,2,kind='DtoH'),
               launch(16,2,kind='HtoD'),launch(20,12),launch(26,3,kind='DtoH')]
        r = preparation(seq,dict(ts=24,tid=10))
        self.assertEqual(r,dict(prefix_ms=.024, prefix_gap_ms=.006, prefix_max_gap_ms=.003,
                                dtoh_count=1, dtoh_bytes=96, dtoh_device_ms=.002, dtoh_api_ms=1))
        r = preparation(seq[:1], dict(ts=100,tid=10))
        self.assertEqual((r['prefix_gap_ms'],r['prefix_max_gap_ms'],r['dtoh_count']),(.09,.09,0))

    def test_missing(self):
        with self.assertRaisesRegex(ValueError,'missing attention'):
            preparation([],dict(ts=1,tid=10))
