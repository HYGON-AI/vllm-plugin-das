# SPDX-License-Identifier: Apache-2.0
"""Prepare an isolated, opt-in IndexPool adapter for the P16 service.

Only two Python files differ from the installed adapter. Keep the provider
selection, numerical kernels, and the installation shared by other runs intact.
"""
import atexit
import hashlib
import importlib.util
import os
from pathlib import Path
import tempfile


# Verify the actual wheel sources before changing any kernel signatures.
_FILES = {
    "_paged_mqa_mask_triton.py": (
        "fe096453eacf1d35d4d53469f14f42947f1136a6e7c158fd9ce07d7630d619e9",
        {"_owned_logits_mask": ("S0", "WIDTH")},
    ),
    "indexer_topk_lightop.py": (
        "b5a58a47256b67254d11e29da7259e61d90085ab2d9bfaaf559dbf509a6021a3",
        {"_topk_live_scores": ("WIDTH", "PITCH", "XROW"),
         "_indexpool_top511_output": ("WIDTH", "XROW")},
    ),
}


def runtime_scalars(source):
    """Change only launch-time scalars. Tile sizes and inner stride stay static."""
    digest, kernels = _FILES[source.name]
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unverified IndexPool adapter version: {source}")
    code = data.decode("utf-8")
    for name, args in kernels.items():
        prefix = "@triton.jit\ndef " + name + "("
        start = code.index(prefix)
        end = code.index("):", start)
        signature = code[start + len(prefix):end]
        for arg in args:
            signature = signature.replace(arg + ": tl.constexpr", arg)
        code = (code[:start] + f"@triton.jit(do_not_specialize={args!r},\n"
                f"            do_not_specialize_on_alignment={args!r})\n"
                f"def {name}(" + signature + code[end:])
    compile(code, str(source), "exec")
    return code


def build_overlay(installed, dest):
    """Link the rest of the wheel, including all bridge and metadata fixes."""
    kernels = installed / "kernels"
    contents = {name: runtime_scalars(kernels / name) for name in _FILES}
    package = dest / "hcu_adapter"
    (package / "kernels").mkdir(parents=True)
    for folder, skip in ((installed, {"kernels"}), (kernels, contents)):
        for path in folder.iterdir():
            if path.name not in skip and path.name != "__pycache__":
                (package / path.relative_to(installed)).symlink_to(path)
    for name, code in contents.items():
        (package / "kernels" / name).write_text(code, encoding="utf-8")


def activate(env, run):
    """Set the child import path only. The service wrapper outlives its workers."""
    spec = importlib.util.find_spec("hcu_adapter")
    if spec is None or not spec.origin:
        raise RuntimeError("Dynamic IndexPool requires a local hcu_adapter installation")
    overlay = tempfile.TemporaryDirectory(prefix="indexpool-", dir=run)
    try:
        build_overlay(Path(spec.origin).resolve().parent, Path(overlay.name))
    except BaseException:
        overlay.cleanup()
        raise
    atexit.register(overlay.cleanup)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (overlay.name, env.get("PYTHONPATH"))))
