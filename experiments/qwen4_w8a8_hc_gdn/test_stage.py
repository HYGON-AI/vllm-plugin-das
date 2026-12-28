"""Manifest regression tests, independent of the serving environment."""
import hashlib
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

digest = runpy.run_path(str(Path(__file__).with_name("stage.py")))["digest"]


class TestArchiveAlias(unittest.TestCase):
    def test_only_exact_archive_alias_is_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = "src/triton_tmp_dir/minimax31_prefill_triton.py"
            target = "../hcu_vllm_das/parallel/minimax31_prefill_triton.py"
            alias = root / name
            alias.parent.mkdir(parents=True)
            real = alias.parent / target
            real.parent.mkdir(parents=True)
            real.write_bytes(b"module")
            expected = digest(root, "**/*")
            self.assertNotEqual(expected, hashlib.sha256().hexdigest())
            # Exercise the link checks even on Windows without symlink privileges.
            alias.touch()
            with patch.object(Path, "is_symlink", lambda p: p == alias):
                with patch.object(Path, "readlink", return_value=Path(target)):
                    self.assertEqual(expected, digest(root, "**/*"))
                    real.write_bytes(b"modified")
                    self.assertNotEqual(expected, digest(root, "**/*"))
                with patch.object(Path, "readlink", return_value=Path("../untrusted")):
                    with self.assertRaisesRegex(ValueError, "Unexpected symlink"):
                        digest(root, "**/*")
            other = alias.with_name("another.py")
            other.touch()
            with patch.object(Path, "is_symlink", lambda p: p == other):
                with self.assertRaisesRegex(ValueError, "Unexpected symlink"):
                    digest(root, "**/*")


if __name__ == "__main__":
    unittest.main()
