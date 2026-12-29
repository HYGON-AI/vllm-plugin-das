# SPDX-License-Identifier: Apache-2.0
"""Stage an opt-in D-only experiment. Do not patch vLLM or the installed package."""

import hashlib
import shutil
import sys
from pathlib import Path

BASE = Path("hcu_vllm_das/models/hy_v4_flash")
SPEC = "3f5a98f8f5d1e982f6bfa25684a75bfcc4aac58d6254ec0e0718862a6a80d02c"
SUPER = "e7a39ee2961ab9f66a1010c242894036f7ccd1aae557904c27bf0918fee0acf8"
MARKER = "        assert self.reuse is not None\n        descriptor = BatchExecutionDescriptor(CUDAGraphMode.NONE, count, batch)"
TRIAL = """        if dummy_run and not is_profile and not skip_attn_for_dummy_run:
            from .idle_guard import idle_only
            if idle_only(self, dp_sync_state) and not torch.cuda.is_current_stream_capturing():
                if not getattr(self, "_idle_skip_logged", False):
                    self._idle_skip_logged = True
                    print("HY4 discarded local dummy draft skipped DP", self.dp_rank, flush=True)
                return result.fill_(-1)
"""


def stage(source, dest):
    if dest.exists() or source.resolve() in dest.resolve().parents:
        raise ValueError("Use a new path outside the input tree")
    f = source / BASE / "dfly_speculator.py"
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    if digest not in (SPEC, SUPER) or f.read_text().count(MARKER) != 1:
        raise ValueError("Review the DFly runtime contract first")
    trial = (
        TRIAL
        if digest == SPEC
        else TRIAL.replace(
            "idle_only(self, dp_sync_state)",
            "idle_only(self, dp_sync_state, supernode=True)",
        )
    )
    code = f.read_text().replace(MARKER, trial + MARKER)
    compile(code, str(f), "exec")
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (dest / BASE / f.name).write_text(code)
    shutil.copyfile(
        Path(__file__).with_name("idle_guard.py"), dest / BASE / "idle_guard.py"
    )


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
