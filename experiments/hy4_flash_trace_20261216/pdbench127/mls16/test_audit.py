"""Check capacity against the plugin, the saved run and a deliberately bad record."""
import ast
import os
from pathlib import Path
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import json

import audit
import run_once
from flash_ref import TRACE_ROWS

PLUGIN = Path(__file__).resolve().parents[4]/"adapter_extension/src/hcu_vllm_das"


class AuditTests(unittest.TestCase):
    @unittest.skipUnless(PLUGIN.is_dir(), "plugin checkout required")
    def test_plugin(self):
        src = PLUGIN / "dsv41/profile_worker.py"
        node, = [n for n in ast.parse(src.read_bytes()).body
                 if getattr(n, "name", None) == "local_token_bound"]
        env = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(src), "exec"), env)
        for budget in (1, 512, 32768, 40960):
            for n in (1, 8, 16, 32, 64, 128, 256, 1024):
                bound = env["local_token_bound"](budget, n, 16)
                aligned = (bound+3)//4*4
                self.assertEqual(audit.capacity(budget, n), (aligned+63)//64*64)
        self.assertEqual(audit.capacity(40960, 1024), 4608)
        self.assertEqual(audit.capacity(40960, 64), 2688)
        self.assertLess(max(TRACE_ROWS), audit.capacity(40960, 64))
        for v in (0, -1):
            with self.assertRaises(ValueError):
                audit.capacity(40960, v)

    def test_records(self):
        stamp = bytearray(480)
        struct.pack_into("<9If", stamp, 184, 7, 16, 32, 4608, 1536, 1536, 16, 32, 48, 10.)
        audit.validate_record(stamp, 7, 4608)
        for args in ((stamp, 6, 4608), (stamp, 7, 64), (stamp[:-1], 7, 4608)):
            with self.assertRaises(ValueError):
                audit.validate_record(*args)

    @unittest.skipUnless(os.getenv("EVIDENCE"), "saved launch logs required")
    def test_logs(self):
        folder = Path(os.environ["EVIDENCE"])
        result = audit.audit(folder / "ef0832", folder / "prepare/measured/HY4_P_MegaMoE_rank.csv")
        self.assertEqual(result["empty_dumps"], 4)
        self.assertEqual(len(result["rank_records"]), 11)
        self.assertEqual(result["checked_parameter_records"], 22)
        self.assertEqual(result["old_trace"]["max_padded_rows"], 2562)
        self.assertIsNone(result["faulting_rows"])

    def test_single_run(self):
        d = Path("/example/mls_check_123")
        cmd = run_once.command("docker", "container", d, "layout", 64, "ipc")
        self.assertEqual(cmd[:4], ["docker", "exec", "-w", str(d)])
        self.assertIn("--max-restarts=0", cmd)
        self.assertIn("--nproc-per-node=16", cmd)
        self.assertNotIn("-d", cmd)
        self.assertEqual(cmd[-8:], ["--case", "layout", "--capacity", "64", "--transport",
                                   "ipc", "--output", str(d)])

    def test_require_prior(self):
        def check(ok, reason):
            if not ok:
                raise ValueError(reason)
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)/"mls_check_123"
            d.mkdir()
            (d/"launch.json").write_text(json.dumps(dict(hashes={},container="a")))
            summary = dict(case="layout", capacity=64, transport="ipc")
            data = json.dumps(summary)
            (d/"passed.json").write_text(data)
            ct = SimpleNamespace(require=check, DOCKER="docker", N=Path(root), run=Mock(return_value=data))
            run_once.prior(ct, "a", d, "layout", 64, "ipc", {})
            for cid, case, cap, transport in (("a","layout",64,"fabric"),("b","layout",64,"ipc"),
                                              ("a","layout",2688,"ipc"),("a","smoke",64,"ipc")):
                with self.assertRaises(ValueError):
                    run_once.prior(ct, cid, d, case, cap, transport, {})
            ct.run.return_value = json.dumps(dict(summary, case="smoke"))
            with self.assertRaises(ValueError):
                run_once.prior(ct, "a", d, "layout", 64, "ipc", {})


if __name__ == "__main__":
    unittest.main()
