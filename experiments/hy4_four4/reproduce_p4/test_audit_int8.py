# SPDX-License-Identifier: Apache-2.0
import unittest
from audit_int8 import extract


def event(cat, name, start, stream, ext, dims=None):
    return dict(cat=cat, name=name, ts=start, dur=10, tid=stream,
                args={'External id': ext, 'Input Dims': dims or []})


class AttributionTest(unittest.TestCase):
    def test_shape_stream_and_unmatched(self):
        op = 'lmslim::hipblaslt_gemm_channelwise'
        events = [
            event('gpu_user_annotation', 'execute_context_9(40800)_generation_0(0)', 1, 101, 1),
            event('cpu_op', op, 0, 1, 2, [[16384, 1024], [10210, 1024]]),
            event('cpu_op', op, 0, 1, 3, [[16384, 3072], [10210, 3072]]),
            event('kernel', 'I8BS_main', 2, 101, 2),
            event('kernel', 'I8BS_main', 3, 101, 2),
            event('kernel', 'I8BS_aux', 3, 350, 3),
            event('kernel', 'I8BS_missing', 4, 101, 4),
            event('kernel', 'I8BS_outside', 11, 101, 2),
        ]
        frame, = extract(events, 0, 40800)
        self.assertEqual(frame['unmatched'], 1)
        self.assertEqual([(x['main'], x['rows'], x['out'], x['k'], x['count'])
                          for x in frame['launches']],
                         [(True, 10210, 16384, 1024, 2), (False, 10210, 16384, 3072, 1)])
        self.assertEqual(list(extract(events, 0, 40832)), [])
        self.assertEqual(next(extract(events + [events[1]], 0, 40800))['unmatched'], 3)
