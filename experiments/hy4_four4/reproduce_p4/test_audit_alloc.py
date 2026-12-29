# SPDX-License-Identifier: Apache-2.0
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit_alloc import read_events, report


class AllocationWindows(unittest.TestCase):
    def test_match_only_measured_window(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'server.log'
            p.write_text(''.join(
                f'W1229 10:00:0{s}.100000 121 HIPCachingAllocator.cpp:3935] '
                'memory allocation failed with OOM on device 3 while trying to allocate 503316480 bytes\n'
                for s in (0, 1, 3)))
            data = Path(tmp)/'results.json'
            data.write_text(json.dumps(dict(start_times=[2, 1], ttfts=[0.5, 0.5],
                                            duration=2, date='20261229-100003',
                                            request_throughput=1, completed=2, failed=0)))
            events = list(read_events(p, 2026))
            offset = datetime(2026, 12, 29, 10).timestamp()
            row = report(data, events, offset)
            self.assertEqual(row['warnings'], 1)
            self.assertEqual(row['device_counts'], {3: 1})
            self.assertEqual(row['sizes_mib'], {480: 1})
            self.assertEqual([x['warnings'] for x in row['response_gaps']], [1, 0])
            with self.assertRaises(ValueError):
                report(data, events, offset+10)
