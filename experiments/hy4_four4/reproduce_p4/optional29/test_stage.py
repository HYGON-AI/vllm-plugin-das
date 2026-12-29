# SPDX-License-Identifier: Apache-2.0
"""Run from the producer directory with python3 -B -m optional29.test_stage."""
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .stage import MODEL, stage


def test_stage():
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as temp:
        src = Path(temp) / "src"
        (src / MODEL).mkdir(parents=True)
        for overlay, name in (("overlays/fit24", "model.py"),
                              ("overlays/ep4_host", "engram.py"),
                              ("base/overlay", "compressed_indexer.py")):
            shutil.copy2(root / overlay / MODEL / name, src / MODEL / name)
        for trial, variant in (("head","t34"), ("head-engram","t34"),
                               ("head-indexpool","t34"), ("indexpool","matched"), ("indexpool","combo_matched")):
            dest = Path(temp) / (variant + trial)
            _, env = stage(src, dest, variant, trial)
            assert len(env) == (2 if trial.startswith("head-") else 1)
            for path in dest.rglob("*.py"):
                compile(path.read_text(), str(path), "exec")
            assert dest.with_suffix(".manifest.json").exists()
        assert "HY4_P_ENGRAM_FUSE29" not in (src / MODEL / "engram.py").read_text()
        assert "HY4_P_EXPAND29" not in (src / MODEL / "compressed_indexer.py").read_text()


if __name__ == "__main__":
    test_stage()
