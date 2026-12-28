"""Build the measured experiment in an empty directory, without patching a checkout."""
import argparse
import hashlib
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
BASE = "f7d4c0d5f8a71ef06cb56e7d19388d42fad80b8a730b1ad456d3091b1ae41fa6"
MEASURED = "74bd0e260b78c790412572356799f4f353b3d5417b0fdcebc38023cb0aec30ee"
_TRITON_LINK = "src/triton_tmp_dir/minimax31_prefill_triton.py"
_TRITON_TARGET = "../hcu_vllm_das/parallel/minimax31_prefill_triton.py"


def digest(root, pattern):
    manifest = hashlib.sha256()
    for path in sorted(root.glob(pattern), key=lambda p: p.as_posix()):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            # git archive includes this alias. The manifest already hashes
            # the regular module under src/hcu_vllm_das/parallel.
            if name == _TRITON_LINK and path.readlink().as_posix() == _TRITON_TARGET:
                continue
            raise ValueError(f"Unexpected symlink {path}")
        if path.is_file():
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest.update(f"{sha}  {name}\n".encode())
    return manifest.hexdigest()


def edit(path, old, new):
    src = path.read_bytes()
    if src.count(old) != 1:
        raise ValueError(f"Unexpected source layout in {path.name}")
    path.write_bytes(src.replace(old, new))


def stage(source, dest):
    source, dest = source.resolve(), dest.resolve()
    if dest.exists() or source in dest.parents:
        raise ValueError("Use a new directory outside the source tree")
    if digest(source, "**/*") != BASE:
        raise ValueError("Expected clean adapter_extension from git archive of d9410986")
    shutil.copytree(source, dest, symlinks=True)
    pkg = dest / "src/hcu_vllm_das"
    for name in ("lab28_mixed.py", "lab28_bounded.py"):
        shutil.copyfile(HERE / name, pkg / name)
    edit(
        pkg / "mamba_prefill_checkpoint.py",
        b"    original_core = layer_cls._forward_core",
        b"    from .lab28_mixed import wrap_prefill\n"
        b"    original_core = wrap_prefill(module, layer_cls._forward_core, _ACTIVE_GDN)",
    )
    hc = pkg / "qwen4_new_kernels.py"
    edit(hc, b"4 <= rows <= 10240", b"4 <= rows <= 16384")
    edit(hc, b"4..10240 rows", b"4..16384 rows")
    if digest(dest / "src", "hcu_vllm_das/**/*.py") != MEASURED:
        raise ValueError("Python sources differ from the measured wheel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    stage(args.source, args.dest)
