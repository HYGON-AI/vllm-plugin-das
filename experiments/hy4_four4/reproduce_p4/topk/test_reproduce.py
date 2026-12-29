# SPDX-License-Identifier: Apache-2.0
"""CPU-only contract checks for the staged TopK build."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import reproduce_topk as r


def reports():
    build = dict(rc=0, wrapper_sha=r.WRAPPER, header_sha=r.HEADER_SHA,
                 lightop_rev=r.REV, library_sha=r.digest(b"test-only"))
    env = dict(complete=True, arch="gfx938", torch="test")
    a = dict(**env, build=build, control=r.CONTROL, exact=["fast4"],
             cases=[dict(checks=dict(fast4=[dict(diff512=0, diff511=0) for _ in range(3)]))
                    for _ in range(11)])
    b = dict(**env, control_sha=r.CONTROL, kernel_sha=r.SINGLE,
             cases=[dict(checks=dict(m1w4=dict(diff=0, replay0=0, replay1=0)))
                    for _ in range(5)],
             edges={x: dict(m1w4=dict(diff=0)) for x in
                    ("lightop", "permuted", "duplicates", "mixed")})
    return build, a, b


class TestReproduction(unittest.TestCase):
    def test_header(self):
        with patch.object(r.subprocess, "check_output",
                          side_effect=[r.REV.encode(), b"wrong header"]):
            self.assertRaisesRegex(ValueError, "header mismatch", r.git_header, ".")
        with patch.object(r.subprocess, "check_output", return_value=b"other revision"):
            self.assertRaisesRegex(ValueError, "revision", r.git_header, ".")

    def test_parity(self):
        info, a, b = reports()
        r.verify(info, a, b)
        a["cases"][1]["checks"]["fast4"][1]["diff511"] = 1
        self.assertRaisesRegex(ValueError, "ordered Top511", r.verify, info, a, b)
        _, a, b = reports()
        b["cases"][2]["checks"]["m1w4"]["replay1"] = 1
        self.assertRaisesRegex(ValueError, "Replay mismatch", r.verify, info, a, b)
        _, a, b = reports()
        b["edges"]["duplicates"]["m1w4"]["diff"] = 1
        self.assertRaisesRegex(ValueError, "Edge mismatch", r.verify, info, a, b)

    def test_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            src, out = root / "src", root / "work"
            model = src / r.MODEL
            model.mkdir(parents=True)
            (out / "build").mkdir(parents=True)
            triton = model / "top511_single.py"
            triton.write_bytes(b"# dummy")
            runtime = model / "mqa_rank_top511.py"
            runtime.write_text(r.DISPATCH + "    return output\n\n\nimport ctypes\n" + r.REFERENCE_LIB)
            with patch.multiple(r, SINGLE=r.sha(triton), INTEGRATED=r.sha(runtime),
                                CONTROL=r.digest(b"    return output\n")):
                info, a, b = reports()
                (out / "lightop_topk.json").write_text(json.dumps(a))
                (out / "top511.json").write_text(json.dumps(b))
                lib = out / "build/libtopk.so"
                lib.write_bytes(b"modified")
                self.assertRaisesRegex(ValueError, "Library changed", r.stage, src, out, info)
                self.assertFalse((out / "src").exists())
                lib.write_bytes(b"test-only")
                r.stage(src, out, info)
                entry = out / "src" / r.MODEL / runtime.name
                self.assertIn(r.sha(lib), entry.read_text())
                self.assertIn(r.REFERENCE_LIB, runtime.read_text())
                self.assertFalse((model / r.LIBNAME).exists())
                self.assertRaisesRegex(ValueError, "Output exists", r.stage, src, out, info)


if __name__ == "__main__":
    unittest.main()
