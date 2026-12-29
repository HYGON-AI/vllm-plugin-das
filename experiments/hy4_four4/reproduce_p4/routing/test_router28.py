# SPDX-License-Identifier: Apache-2.0
"""CPU checks only. Does not import Torch, launch kernels or start a service."""
import contextlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import sys

import stage_router28 as stage


class Tensor:
    def __init__(self, shape, dtype):
        self.shape, self.dtype = shape, dtype
        self.is_cuda, self.ndim = True, len(shape)
        self.device, self.values = NS(index=0), None

    def is_contiguous(self):
        return True

    def view(self, dtype):
        return self

    def copy_(self, other):
        self.values = other.values


def gate(enabled=True, mismatch=False):
    # Exercise the actual wrapper without importing the device-only kernel.
    code = (stage.HERE / "candidate.py").read_text()
    src = code[code.index("_ROUTE28_ENABLE ="):]
    calls = []

    def original(x, bias, weights, indices, scale, **kwargs):
        calls.append("original")
        weights.values, indices.values = "weight", "id"

    class Candidate:
        def __getitem__(self, grid):
            def op(x, bias, weights, indices, scale, resort, **kwargs):
                assert not resort and kwargs == {"num_warps": 1, "enable_fp_fusion": False}
                calls.append("candidate")
                weights.values, indices.values = ("bad" if mismatch else "weight"), "id"
            return op

    cuda = NS(is_current_stream_capturing=lambda: False, current_device=lambda: 0,
              get_device_properties=lambda _: NS(gcnArchName="gfx938", multi_processor_count=64))
    torch = NS(cuda=cuda, compiler=NS(is_compiling=lambda:False), float32="f32", int32="i32",
               equal=lambda a, b:a.values == b.values, empty_like=lambda x:Tensor(x.shape,x.dtype))
    env = dict(os=os, torch=torch, _original_gate28=original, _sigmoid28=Candidate())
    with patch.dict(os.environ, {"HCU_HY4_FLASH_ROUTE28": "1" if enabled else "0"}):
        exec(compile(src, "route28_dispatch", "exec"), env)

    def run(n=10220, precomputed=False):
        w, i = Tensor((n, 16), "f32"), Tensor((n, 16), "i32")
        with patch.dict(sys.modules, {"vllm.distributed": NS(get_pcp_group=lambda: NS(
                world_size=4, rank_in_group=0))}), contextlib.redirect_stdout(io.StringIO()):
            env["flash_sigmoid_gate"](Tensor((n,512),"f32"), Tensor((512,),"f32"),
                                       w,i,3.998,precomputed=precomputed)
        return w.values, i.values

    return run, calls, cuda


class TestRouter(unittest.TestCase):
    def test_parity(self):
        run, calls, _ = gate()
        for i in range(2):
            self.assertEqual(run(), ("weight", "id"))
        self.assertEqual(calls, ["original", "candidate", "candidate"])

    def test_mismatch(self):
        run, calls, _ = gate(mismatch=True)
        for i in range(2):
            self.assertEqual(run(), ("weight", "id"))
        self.assertEqual(calls, ["original", "candidate", "original"])

    def test_fallback(self):
        run, calls, cuda = gate()
        run(1)
        run(precomputed=True)
        cuda.is_current_stream_capturing = lambda: True
        run()
        self.assertEqual(calls, ["original"]*3)
        run, calls, _ = gate(enabled=False)
        run()
        self.assertEqual(calls, ["original"])

    def test_input_pins(self):
        self.assertEqual(stage.sha(stage.HERE / "probe_router28.py"), stage.PROBE)
        self.assertEqual(stage.sha(stage.HERE / "candidate.py"), stage.CANDIDATE)
        with TemporaryDirectory() as root:
            bad = Path(root) / stage.FILE
            bad.parent.mkdir(parents=True)
            bad.write_text("unqualified")
            self.assertRaises(ValueError, stage.render, Path(root))

    def test_report_rejected(self):
        data = dict(arch="gfx938", cu=64, complete=True, source_sha=stage.GATE,
                    candidate_sha=stage.CANDIDATE, probe_sha=stage.PROBE,
                    cases=[dict(layer=l, rows=n, scale=s, median_ms={"base": 1., "reload_w1": .7},
                                checks=[dict(case=c, diff_expert_ids=0, diff_weights=0)
                                        for c in ("projected", "ties", "nonfinite")])
                           for l,n,s in stage.CHECKS])
        stage.validate_report(data)
        data["cases"][0]["checks"][2]["diff_weights"] = 1
        self.assertRaisesRegex(ValueError, "weight mismatch", stage.validate_report, data)


if __name__ == "__main__":
    unittest.main()
