# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import unittest

from stage import stage


class TestStage(unittest.TestCase):
    def test_isolation(self):
        base = Path('hcu_vllm_das/models/hy_v4_flash')
        src = Path(__file__).resolve().parents[1]/'overlays/fit24'
        old = (src/base/'model.py').read_bytes()
        with tempfile.TemporaryDirectory() as t:
            output = Path(t)/'dst'
            stage(src,output)
            self.assertEqual((src/base/'model.py').read_bytes(),old)
            s = (output/base/'model.py').read_text()
            self.assertIn('self._workspace_head = configure_head(self, vllm_config)',s)
            self.assertIn('return self.norm(self.hc_head(hidden))',s)
            self.assertEqual(s.count('return self.norm(head_forward(self.hc_head, hidden))'),1)
            path = output/base/'workspace_head.py'
            compile(path.read_text(),str(path),'exec')
            self.assertRaises(FileExistsError,stage,src,output)
            self.assertRaises(ValueError,stage,output,Path(t)/'bad')
            self.assertRaises(ValueError,stage,src,src/'nested')
