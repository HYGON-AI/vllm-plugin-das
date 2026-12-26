# SPDX-License-Identifier: Apache-2.0
"""Verify HIP packaging on CPU hosts without requiring a DTK installation."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import pytest


PROJECT = Path(__file__).resolve().parents[2] / "adapter_extension"
LIBRARY = "hcu_vllm_das/parallel/glm54_decode/glm54_decode_fp8.so"


@pytest.mark.parametrize("mode", ["no-compiler", "required", "probe-error", "gfx938", "compile-error"])
def test_glm54_wheel(tmp_path, mode):
    project = tmp_path / "plugin"
    shutil.copytree(PROJECT, project, ignore=shutil.ignore_patterns(
        "build", "dist", "*.egg-info", "*.so", "__pycache__",
    ))
    compiler = tmp_path / "hipcc"
    if mode not in ("no-compiler", "required"):
        compiler.write_text(
            f"#!{sys.executable}\n"
            "from pathlib import Path\n"
            "import sys\n"
            "args = sys.argv[1:]\n"
            "assert '--offload-arch=gfx938' in args\n"
            f"if '-fsyntax-only' in args: sys.exit({int(mode == 'probe-error')})\n"
            "assert '-ffp-contract=off' in args and '-fno-fast-math' in args\n"
            "assert Path('src/hcu_vllm_das/csrc/glm54_decode_fp8.hip').is_file()\n"
            "assert 'src/hcu_vllm_das/csrc/glm54_decode_fp8.hip' in args\n"
            f"if {mode == 'compile-error'}: sys.exit('failed HIP build')\n"
            "Path(args[args.index('-o') + 1]).write_bytes(b'gfx938')\n"
        )
        compiler.chmod(0o700)
    result = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-index",
         "--no-cache-dir", "--no-build-isolation", str(project)],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env={**os.environ, "HIPCC": str(compiler), "HCU_BUILD_QWEN4_GFX936": "0",
             "HCU_REQUIRE_GLM54_GFX938": "0" if mode == "no-compiler" else "1"},
    )
    if mode in ("required", "probe-error"):
        assert result.returncode and "gfx938-capable HIP compiler" in result.stderr + result.stdout
        assert not list(tmp_path.glob("*.whl"))
        return
    if mode == "compile-error":
        assert result.returncode and "failed HIP build" in result.stderr + result.stdout
        assert not list(tmp_path.glob("*.whl"))
        return
    assert result.returncode == 0, result.stdout + result.stderr
    wheel, = tmp_path.glob("*.whl")
    with ZipFile(wheel) as archive:
        for name in ("glm54_decode.hip", "glm54_decode_fp8.hip"):
            assert f"hcu_vllm_das/csrc/{name}" in archive.namelist()
        if mode == "no-compiler":
            assert LIBRARY not in archive.namelist()
            assert wheel.name.endswith("-none-any.whl")
        else:
            assert archive.read(LIBRARY) == b"gfx938"
            assert not wheel.name.endswith("-none-any.whl")


def test_decode_library_is_package_local(tmp_path, monkeypatch):
    from hcu_vllm_das.parallel import glm54_decode

    monkeypatch.chdir(tmp_path)
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib/glm54_decode_fp8.so").touch()
    monkeypatch.setenv("GLM54_DECODE_LIB", str(tmp_path / "lib/glm54_decode_fp8.so"))
    package = tmp_path / "package"
    package.mkdir()
    monkeypatch.setattr(glm54_decode, "__file__", str(package / "__init__.py"))
    with pytest.raises(FileNotFoundError, match="gfx938"):
        glm54_decode.library_path()
    installed = package / "glm54_decode_fp8.so"
    installed.touch()
    with pytest.raises(RuntimeError, match="Empty library"):
        glm54_decode.library_path()
    installed.write_bytes(b"not a shared library")
    with pytest.raises(RuntimeError, match="Cannot load"):
        glm54_decode.library_path()


@pytest.mark.parametrize("missing", [None, "first", "second", "first8", "second8", "convert8"])
def test_decode_symbols(tmp_path, monkeypatch, missing):
    from hcu_vllm_das.parallel import glm54_decode

    monkeypatch.setattr(glm54_decode, "__file__", str(tmp_path / "__init__.py"))
    installed = tmp_path / "glm54_decode_fp8.so"
    source = "".join(f"void {name}(void) {{}}\n" for name in
                     ("first", "second", "first8", "second8", "convert8") if name != missing)
    subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", str(installed)],
                   input=source, text=True, check=True)
    if missing:
        with pytest.raises(RuntimeError, match=f"missing symbols {missing}"):
            glm54_decode.library_path()
    else:
        assert glm54_decode.library_path() == installed.resolve()
