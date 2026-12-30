# SPDX-License-Identifier: Apache-2.0
"""Verify HIP packaging on CPU hosts without requiring a DTK installation."""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

KERNELS = ("hs_exact", "hsread", "fence", "words", "hs_dsa10")
PROJECT = Path(__file__).resolve().parents[2] / "adapter_extension"
LIBRARY = "hcu_vllm_das/parallel/glm54_decode/glm54_decode_fp8.so"


@pytest.mark.parametrize("mode", ["no-compiler", "required", "default-missing", "probe-error", "gfx938", "compile-error"])
def test_glm54_wheel(tmp_path, mode):
    project = tmp_path / "plugin"
    shutil.copytree(PROJECT, project, ignore=shutil.ignore_patterns(
        "build", "dist", "*.egg-info", "*.so", "__pycache__",
    ))
    compiler = tmp_path / "hipcc"
    if mode not in ("no-compiler", "required", "default-missing"):
        compiler.write_text(
            f"#!{sys.executable}\n"
            "from pathlib import Path\n"
            "import sys\n"
            "args = sys.argv[1:]\n"
            "assert '--offload-arch=gfx938' in args\n"
            f"if '-fsyntax-only' in args: sys.exit({int(mode == 'probe-error')})\n"
            "assert '-ffp-contract=off' in args and '-fno-fast-math' in args\n"
            "assert Path('src/hcu_vllm_das/csrc/glm54_decode_fp8.hip').is_file()\n"
            "name = Path(args[args.index('-o') + 1]).stem\n"
            "if name.startswith('ep'):\n"
            "    assert 'src/hcu_vllm_das/csrc/glm54_ep_ipc.hip' in args\n"
            "    assert '-DGLM54_EP_ROWS=' + name[2:] in args\n"
            "    assert '-mcode-object-version=5' in args\n"
            "elif name.startswith('lib'):\n"
            "    assert 'src/hcu_vllm_das/csrc/glm54_' + name[3:] + '.hip' in args\n"
            "    if name == 'libhs_exact': assert '-ffp-contract=on' not in args\n"
            "elif name == '_glm54_c4': assert 'src/hcu_vllm_das/csrc/glm54_c4.hip' in args\n"
            "else: assert 'src/hcu_vllm_das/csrc/glm54_decode_fp8.hip' in args\n"
            f"if {mode == 'compile-error'}: sys.exit('failed HIP build')\n"
            "Path(args[args.index('-o') + 1]).write_bytes(b'gfx938')\n"
        )
        compiler.chmod(0o700)
    env = {**os.environ, "HIPCC": str(compiler), "HCU_BUILD_QWEN4_GFX936": "0"}
    env.pop("HCU_REQUIRE_GLM54_GFX938", None)
    if mode in ("no-compiler", "required"):
        env["HCU_REQUIRE_GLM54_GFX938"] = "0" if mode == "no-compiler" else "1"
    result = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-index",
         "--no-cache-dir", "--no-build-isolation", str(project)],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env=env,
    )
    if mode in ("required", "default-missing", "probe-error"):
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
        for name in ("glm54_c4.hip", "glm54_decode.hip", "glm54_decode_fp8.hip", "glm54_ep_ipc.hip",
                     *(f"glm54_{op}.hip" for op in KERNELS)):
            assert f"hcu_vllm_das/csrc/{name}" in archive.namelist()
        for name in ("hcu_vllm_das/parallel/_glm54_c4.so",
                     *(str(Path(LIBRARY).with_name(f"lib{op}.so")) for op in KERNELS),
                     *(str(Path(LIBRARY).with_name(f"ep{w}.so")) for w in (4, 8, 12, 16))):
            if mode == "no-compiler":
                assert name not in archive.namelist()
            else:
                assert archive.read(name) == b"gfx938"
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


@pytest.mark.parametrize("fault", ["ok", "missing", "empty", "broken", "export", "abi", "rows", "bytes"])
def test_ipc_library(tmp_path, monkeypatch, fault):
    from hcu_vllm_das.parallel import glm54_decode

    monkeypatch.setattr(glm54_decode, "__file__", str(tmp_path / "__init__.py"))
    lib = tmp_path / "ep12.so"
    with pytest.raises(ValueError):
        glm54_decode.load_ipc_library(3)
    if fault == "missing":
        with pytest.raises(FileNotFoundError, match="ep12.so"):
            glm54_decode.load_ipc_library(12)
        return
    if fault in ("broken", "empty"):
        lib.write_bytes(b"broken" if fault == "broken" else b"")
    else:
        source = f"""
        int glm54_ipc_abi(void) {{ return {2 if fault == 'abi' else 1}; }}
        int bs64_ipc_rows(void) {{ return {8 if fault == 'rows' else 12}; }}
        int bs64_ipc_bytes(void) {{ return {0 if fault == 'bytes' else 256+8*12*(6144*4+6212)}; }}
        void send_packets(void) {{}}
        void collect_packets(void) {{}}
        """
        if fault != "export":
            source += "void bs64_ipc_sparse_combine(void) {}"
        subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", str(lib)],
                       input=source, text=True, check=True)
    if fault == "ok":
        assert glm54_decode.load_ipc_library(12).bs64_ipc_rows() == 12
    else:
        with pytest.raises(RuntimeError, match="ep12.so"):
            glm54_decode.load_ipc_library(12)


def test_c4_rejects_incomplete_wheels(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from hcu_vllm_das.parallel import glm54_c4_lib as c4

    monkeypatch.setattr(c4, "__file__", str(tmp_path / "glm54_c4_lib.py"))
    c4.packaged_path().touch()
    lib = Mock()
    monkeypatch.setattr(c4.ctypes, "CDLL", lambda _: lib)
    lib.glm54_c4_abi.return_value = 2
    with pytest.raises(RuntimeError, match="ABI"):
        c4.library_path()
    lib.glm54_c4_abi.return_value = 1
    del lib.glm54_select_route
    with pytest.raises(RuntimeError, match="glm54_select_route"):
        c4.library_path()


@pytest.mark.parametrize("fault", ["ok", "missing", "version", "export"])
def test_glm54_graph_kernel_abi(tmp_path, monkeypatch, fault):
    from hcu_vllm_das.parallel import glm54_decode

    monkeypatch.setattr(glm54_decode, "__file__", str(tmp_path / "__init__.py"))
    with pytest.raises(ValueError):
        glm54_decode.load_kernel("../hsread")
    if fault != "missing":
        source = "int glm54_hsread_abi(void) {return %d;} void hs_read_v2(void) {}" % (
            2 if fault == "version" else 1)
        if fault != "export":
            source += "void hs_device(void) {}"
        subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", str(tmp_path / "libhsread.so")],
                       input=source, text=True, check=True)
    if fault == "ok":
        assert glm54_decode.load_kernel("hsread").hs_device
    else:
        with pytest.raises(RuntimeError, match="libhsread.so"):
            glm54_decode.load_kernel("hsread")
