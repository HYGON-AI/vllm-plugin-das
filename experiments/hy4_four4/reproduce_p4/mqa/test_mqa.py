# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the MQA rank packet and build guards."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import reproduce_mqa as m


class TestMQA(unittest.TestCase):
    def test_sources(self):
        for name, expected in m.AUX.items():
            self.assertEqual(m.sha(m.HERE / name), expected)
        self.assertRaisesRegex(ValueError, "Wrong gfx938", m.epilogue, b"old header")

    @unittest.skipUnless(shutil.which("g++"), "Needs host C++ compiler")
    def test_rank(self):
        with tempfile.TemporaryDirectory() as work:
            binary = Path(work) / "rank"
            program = b"""
#include <cassert>
#include "mqa_rank_encode.h"
int main() {
    assert(hy4_rank_encode_bits(0)==0x80000000);
    assert(hy4_rank_encode_bits(0x80000000)==0x80000000);
    assert(hy4_rank_encode_bits(1)==0);
    assert(hy4_rank_encode_bits(0x80000001)==0x80000001);
    assert(hy4_rank_encode_bits(0xff800000)==0xff800000);
    assert(hy4_rank_encode_bits(0x7f800000)==0x7f7fffff);
    assert(hy4_rank_encode_bits(0x7fc00001)==0x7f800000);
    assert(hy4_rank_encode_bits(0xffc00001)==0x7f800000);
}
"""
            subprocess.run(["g++", "-x", "c++", "-std=c++17", "-I" + str(m.HERE),
                            "-o", str(binary), "-"], input=program, check=True)
            subprocess.run([str(binary)], check=True)

    def test_qualify(self):
        records = [dict(rows=n, width=w, source_version_exact_provider_match=True,
                        encoded_bits_exact=True, Top511_exact=True,
                        sampled_FP32_MQA_passed=True, changed_graph_replays=2)
                   for n, w in m.CASES]
        edge = dict(rows=9, zero_short_full_clipped_prefixes=True,
                    NaN_inf_signed_zero_subnormal=True, Top511_exact=True)
        m.validate_results(records, edge)
        self.assertRaises(ValueError, m.validate_results, records[:-1], edge)
        self.assertRaises(ValueError, m.validate_results, records, dict(edge, Top511_exact=False))
        records[-1]["encoded_bits_exact"] = False
        self.assertRaises(ValueError, m.validate_results, records, edge)

    def test_changed_build(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            for role in m.LIBS:
                d = work / role
                d.mkdir()
                lib = d / "kernel.so"
                lib.write_bytes(role.encode())
                metadata = dict(revision=m.REVISION, source_set_sha=m.INPUT_SHA,
                                header_sha=m.CANDIDATE_SHA, wrappers=m.AUX,
                                encoded=role == "encoded", library_sha=m.sha(lib))
                (d / "build.json").write_text(json.dumps(metadata))
            m.validate_libraries(work)
            (work / "encoded/kernel.so").write_bytes(b"changed")
            self.assertRaisesRegex(ValueError, "Changed encoded", m.validate_libraries, work)


if __name__ == "__main__":
    unittest.main()
