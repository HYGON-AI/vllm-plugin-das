# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace as NS
from unittest import TestCase

import ep8_proof
from ep8_stage_events import LABEL, NAMES, Recorder, instrument
from ep8_stage_report import parse, summarize
from pressure_d5 import geometry
from test_ep8_proof import service_log, trial


class Event:
    pos = 0
    done = True

    def record(self):
        self.t = Event.pos
        Event.pos += 0.125

    def query(self):
        return Event.done

    def elapsed_time(self, other):
        assert other.query()
        return other.t - self.t


def make(rank=2):
    b = NS(num_reqs=2, num_tokens=12, num_tokens_after_padding=12)
    sched = NS(
        scheduled_spec_decode_tokens={0: [1] * 5, 1: [9] * 5},
        total_num_scheduled_tokens=12,
    )

    def finish():
        return r.sample(2), r.speculator.propose(7)

    r = NS(
        dp_rank=rank,
        dp_size=8,
        speculator=NS(propose=lambda a: a - 2),
        step_timing=NS(record_batch=lambda batch, full: None),
        sample=lambda a: a + 3,
        sample_tokens=finish,
    )

    def execute(scheduler_output, **kw):
        r.step_timing.record_batch(b, True)
        return scheduler_output

    rows = []
    rec = Recorder(rank, Event, rows.append, every=1)
    ex = instrument(r, execute, rec)
    return sched, r, rows, ex, rec


class TestStage(TestCase):
    def setUp(self):
        Event.done = True
        Event.pos = 0

    def test_events(self):
        sched, r, data, ex, rec = make()
        with self.assertRaises(RuntimeError):
            instrument(r, ex, rec)
        Event.done = False
        self.assertIs(ex(sched), sched)
        self.assertEqual(r.sample_tokens(), (5, 5))
        self.assertIs(ex(scheduler_output=sched, dummy_run=True), sched)
        self.assertFalse(data)
        self.assertIsNone(rec.active)
        Event.done = True
        rec.drain()
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["rank"], 2)
        self.assertEqual(data[0]["step_ms"], 0.875)
        self.assertEqual(data[0]["ms"], dict.fromkeys(NAMES, 0.125))

    def test_incomplete(self):
        sched, r, data, ex, rec = make()
        ex(sched)
        r.sample(1)
        rec.end()
        ex(sched, is_profile=True)
        r.sample_tokens()
        sched.scheduled_spec_decode_tokens[1] = []
        ex(sched)
        r.sample_tokens()
        self.assertIsNone(rec.pending)
        self.assertFalse(data)

    def test_summary(self):
        rows = []
        for rank in range(8):
            sched, r, data, ex, _rec = make(rank)
            ex(sched)
            r.sample_tokens()
            ex(sched)
            rows.append(dict(data[0], time_ns=10000000000))
        metrics = {"num_requests_running": [2] * 8, "num_requests_waiting": [0] * 8}
        live = [dict(wall=9, **metrics), dict(wall=11, **metrics)]
        lines = ["prefix " + LABEL + json.dumps(row) + "\n" for row in rows]
        extra = [dict(rows[0], step=3, full=False), dict(rows[0], step=4, padded=48)]
        result = summarize([*parse(lines), *extra], live, 16)
        self.assertEqual(result["kept"]["n"], 8)
        self.assertEqual(result["near_balanced"], 10)
        self.assertEqual(result["kept"]["median_ms"]["step"], 0.875)
        for bad in [rows[:-1], rows + rows, rows[1:] + [dict(rows[0], step_ms=7)]]:
            with self.assertRaises(ValueError):
                summarize(bad, live, 16)
        live[0]["num_requests_running"] = [1] * 8
        with self.assertRaises(ValueError):
            summarize(rows, live, 16)

    def test_isolated(self):
        t = trial()
        t["env"]["HY4_EP8_SAMPLE_EVENTS"] = "1"
        m = ep8_proof.read_flags(t, "256k")
        self.assertTrue(m["diagnostic_only"])
        with self.assertRaises(ValueError):
            geometry(t, "256k")
        t["argv"] += [
            "--tokenizer",
            "/tmp/model",
            "--served-model-name",
            "local",
            "--port",
            "31011",
        ]
        self.assertEqual(geometry(t, "256k", True)[2], 16)
        with self.assertRaises(ValueError):
            ep8_proof.check_text(service_log(), m)
        log = (
            service_log()
            + "\n"
            + "\n".join(f"FLASH_D8_TIMER_ENABLED {k}" for k in range(8))
        )
        self.assertEqual(ep8_proof.check_text(log, m)["moe"], 328)
        t["argv"] += ["--profiler-config", "{}"]
        t["env"]["HIP_GRAPH_ACCUMULATE_DISPATCH"] = "0"
        with self.assertRaises(ValueError):
            ep8_proof.read_flags(t, "256k")
