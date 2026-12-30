# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as Box
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from ep8_proof import check_text, read_flags
from ep8_score_guard import CAP, eligible, guarded
from test_ep8_proof import service_log, trial


class Worker:
    def __init__(self, rank=1):
        self.dp_size, self.dp_rank, self.decode_query_len = 8, rank, 6
        self.req_states = Box(
            max_seq_len=np.array([0, CAP - 6, 104528, 0, CAP - 5], dtype=np.int32)
        )

    def gather_batch_req_state(self, idx, dummy):
        return (
            None if dummy else Box(idx_mapping_np=np.asarray(idx, dtype=np.intp))
        ), 6


class Tests(TestCase):
    def test_bounds(self):
        r = Worker()
        for idx in [[], [0], [3, 2], [-1], [4], [2, 4], [5], [1] * 9, [[1]]]:
            state = r.gather_batch_req_state(idx, False)[0]
            self.assertFalse(eligible(state, r.req_states.max_seq_len, 6))
        state = r.gather_batch_req_state([2, 1], False)[0]
        self.assertTrue(eligible(state, r.req_states.max_seq_len, 6))
        for v in (0, 5, 7, True, 6.5, np.int64(6)):
            self.assertFalse(eligible(state, r.req_states.max_seq_len, v))
        self.assertFalse(eligible(None, r.req_states.max_seq_len, 6))
        self.assertFalse(eligible(state, [5, 6, 7], 6))
        state.idx_mapping_np = state.idx_mapping_np.astype(np.float32)
        self.assertFalse(eligible(state, r.req_states.max_seq_len, 6))

    def test_votes(self):
        with patch("builtins.print"):
            for rank in range(8):
                r = Worker(rank)
                eager = []

                def native(*args, eager=eager, **kwargs):
                    eager.append(kwargs["need_eager"])
                    return Box(cg_mode="none" if eager[-1] else "full"), 123

                vote = guarded(r, native, "full")
                for ids, dummy, prior in [
                    ([1, 2], False, False),
                    ([2, 4], False, False),
                    ([], True, False),
                    ([1, 2], False, True),
                    ([2], False, False),
                ]:
                    r.gather_batch_req_state(ids, dummy)
                    self.assertEqual(
                        vote(None, len(ids), 12, 6, 8, rank, need_eager=prior)[1], 123
                    )
                # A missing gather may never reuse the last decision.
                vote(None, 2, 12, 6, 8, rank)
                self.assertEqual(eager, [False, True, False, True, False, True])
                with self.assertRaises(RuntimeError):
                    vote(None, 2, 12, 6, 8, rank, allow_ubatching=True)
                with self.assertRaises(RuntimeError):
                    guarded(r, native, "full")

    def test_proof(self):
        tr = trial()
        tr["env"]["HY4_EP8_SCORE_CAP"] = "131072"
        info = read_flags(tr, "256k")
        log = (
            service_log()
            + "\n"
            + "\n".join(
                f"EP8_SCORE_GUARD {p} 131072\nHY4_H16_FULL {p} 12 32768 2015232"
                for p in range(8)
            )
        )
        self.assertEqual(check_text(log, info)["moe"], 328)
        with self.assertRaises(ValueError):
            check_text(log.replace(" 12 32768 ", " 12 65536 "), info)
        with self.assertRaises(ValueError):
            check_text(log.replace("GUARD 2", "GUARD 0"), info)
        tr["env"]["HY4_EP8_SCORE_CAP"] = "122880"
        with self.assertRaises(ValueError):
            read_flags(tr, "256k")
