# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace as NS

import stage_overlap as trial


class TestOverlap(unittest.TestCase):
    def test_capture_requires_distinct_stream_and_local_result(self):
        main, aux = NS(cuda_stream=2), NS(cuda_stream=3)
        stub = NS(is_current_stream_capturing=lambda: True, current_stream=lambda: main)
        ctx = {
            "torch": NS(cuda=stub),
            "self": NS(),
            "x": NS(shape=(32, 1536)),
            "shared_experts_input": NS(shape=(32, 3072)),
            "shared_experts": NS(_stream=aux, _output_idx=0, _output=[None]),
            "print": lambda *a, **kw: None,
        }
        check = compile("if True:\n" + trial.VERIFY, "capture", "exec")
        with self.assertRaises(RuntimeError):
            exec(check, ctx)  # noqa: S102 - only source literals in stage_overlap
        ctx["shared_experts"]._output = [object()]
        exec(check, ctx)  # noqa: S102 - only source literals in stage_overlap
        self.assertTrue(ctx["self"]._hy4_aux_seen)
        ctx["shared_experts"]._stream = main
        with self.assertRaises(RuntimeError):
            exec(check, ctx)  # noqa: S102 - only source literals in stage_overlap

    def test_factory_exposes_only_local_work_on_aux(self):
        ctx = {
            "self": NS(
                shared_experts=NS(down_proj=NS(reduce_results=False)),
                routed_expert_up_proj=object(),
                experts=NS(_shared_experts=NS(_stream=1)),
            )
        }
        ctx["self"].experts.routed_output_transform = ctx["self"].routed_expert_up_proj
        check = compile("if True:\n" + trial.POST, "factory", "exec")
        exec(check, ctx)  # noqa: S102 - only source literals in stage_overlap
        ctx["self"].shared_experts.down_proj.reduce_results = True
        with self.assertRaises(RuntimeError):
            exec(check, ctx)  # noqa: S102 - only source literals in stage_overlap

    def test_rejects_ambiguous_edit(self):
        with self.assertRaises(ValueError):
            trial.between("aab", "a", "b", "x")
