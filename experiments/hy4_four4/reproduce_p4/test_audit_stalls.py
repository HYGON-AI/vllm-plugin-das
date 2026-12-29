# SPDX-License-Identifier: Apache-2.0
import unittest
from audit_stalls import inspect_trace, union_ms


class TestStalls(unittest.TestCase):
    def test_clip_device_and_pid(self):
        def event(cat, name, start, dur, tid=10, **args):
            return dict(cat=cat, name=name, ts=start, dur=dur, tid=tid, args=args)
        name='execute_context_9(40800)_generation_0(0)'
        trace = dict(baseTimeNanoseconds=0, traceEvents=[
            event('gpu_user_annotation', name, 0, 10000),
            event('gpu_user_annotation', name, 16000, 5000),
            event('cuda_runtime','hipMalloc', 5000, 100, tid=7, bytes=1048576),
            event('cuda_runtime','hipFree', 9500, 3500),
            event('cuda_runtime','hipFree', 12000, 2000),
            event('kernel','ncclDevKernel_Generic', 14000, 3000),
            event('gpu_memcpy','copy', 14500, 1000, tid=20)])
        warnings = [(.0051,7,2,1048576),(.0051,7,0,1048576),(.0051,3,2,1048576)]
        row, = inspect_trace(trace, 2, warnings, 40800)
        self.assertEqual(row['idle_ms'],4)
        self.assertEqual(row['hipFree_ms'],4)
        self.assertEqual(row['collective_ms'],2)
        self.assertEqual(len(row['allocator_warnings']),1)
        self.assertEqual(union_ms([]),0)
        self.assertEqual(list(inspect_trace(trace, 2, warnings, 10000)),[])
