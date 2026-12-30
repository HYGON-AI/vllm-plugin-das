# SPDX-License-Identifier: Apache-2.0
"""A/B the checked EP8 MLS dispatcher on HY4-Flash, preserving every validation."""

import shutil
from pathlib import Path

from stage_d8_peer import LIB, ROOT, change, checked

# Private bits are provided separately. Require both the matching Python ABI
# and explicit support for initializing the two status words on the HIP stream.
OLD = "2ceafcf080e0d5a5cc1fb3819e62d752518754d33287eb820e8ad4d4baaa37fb"
NEW = "dc5631dfa57e7fc8d850f1b94bb8584f4d2e8f0e340b5084fc56cfc737f31eaa"
PIN = "d2067fa5d715906a323fe42921a9478edefc650d328682493edbe09d8b9201d4"
RUNTIME = "d2a030af7e77140d31d99fdb8f443f47644a23563ae6041d710ee03a2b58d98f"
SMALL = "69c130cb9f56b3006250cc18f2ff21d7782e26a61b073ca0173242534adf0060"
OLD_CHECKS = """            torch._assert_async(checks[0],"D8 invalid logical or physical ID")
            torch._assert_async(checks[1],"D8 nonfinite dispatch")"""
NEW_CHECKS = """            torch._assert_async(checks[0],"D94 invalid expert ID or nonfinite input/weight")
            if n in (6,12,24,36,48) and n not in self._capture_sizes and torch.cuda.is_current_stream_capturing():
                self._capture_sizes.add(n)
                print("EP8_D94_CAPTURE",n,flush=True)"""


def patch(code, src, dst):
    code = change(code, repr(str(src / LIB)), repr(str(dst / LIB)))
    code = change(
        code,
        "        from deepgemm.mega import _C",
        """        from deepgemm.mega import _C
        if getattr(_C, "hy41_combined_checks94", False) is not True:
            raise RuntimeError("MLS does not initialize or combine validation flags")
        import hashlib
        from pathlib import Path
        if hashlib.sha256(Path(_C.__file__).read_bytes()).hexdigest() != """
        + repr(NEW)
        + """:
            raise RuntimeError("Unexpected MLS build")""",
    )
    code = change(
        code,
        "checks=torch.ones(2,dtype=torch.int32,device=x.device)",
        "# Both flags are initialized before peer dispatch on this stream.\n            checks=torch.empty(2,dtype=torch.int32,device=x.device)",
    )
    return change(code, OLD_CHECKS, NEW_CHECKS)


def stage(work):
    src = work / "lm301"
    dst = work / "mls94"
    script = work / "gomls94.sh"
    if any(p.is_symlink() or p.exists() for p in (dst, script)):
        raise FileExistsError("mls94")
    checked(work / "lm301q_candidate.py", PIN)
    checked(src / LIB, OLD)
    peer = work.parent / "peer30/s9libs/d94/dg94"
    for path in (src, peer):
        checked(path / LIB.parent / "_w4a8_mls.py", SMALL)
    newlib = checked(peer / LIB, NEW)
    f = ROOT / "d8mega.py"
    body = patch(checked(src / f, RUNTIME).decode(), src, dst)
    compile(body, str(dst / f), "exec")
    launcher = change((work / "golm301q.sh").read_text(), "$PWD/lm301", "$PWD/mls94")
    shutil.copytree(
        src,
        dst,
        symlinks=True,
        ignore=shutil.ignore_patterns("triton_tmp_dir", "__pycache__", "*.pyc"),
    )
    # Never write through a hard-linked or symbolic library.
    (dst / LIB).unlink()
    (dst / LIB).write_bytes(newlib)
    (dst / LIB).chmod(0o755)
    (dst / f).write_text(body)
    with script.open("x") as fh:
        fh.write(launcher)
    checked(src / LIB, OLD)
    checked(dst / LIB, NEW)
    print("Staged EP8 at", dst)


if __name__ == "__main__":
    stage(Path.cwd())
