# SPDX-License-Identifier: Apache-2.0
"""GLM54 DP8 Decode only. No changes to PCP or shared IPC weights."""
import ctypes
from pathlib import Path

DECODE_ABI = 1
_SYMBOLS = ("first", "second", "first8", "second8", "convert8")


def _path() -> Path:
    return Path(__file__).resolve().with_name("glm54_decode_fp8.so")


def load_library() -> ctypes.CDLL:
    """Resolve all required exports before the first kernel launch."""
    path = _path()
    hint = ("Install a gfx938 wheel of hcu-vllm-das-plugin or rebuild "
            "adapter_extension with HCU_REQUIRE_GLM54_GFX938=1 and DTK 26.10.")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. {hint}")
    if not path.stat().st_size:
        raise RuntimeError(f"Empty library {path}. {hint}")
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"Cannot load {path}: {exc}. {hint}") from exc
    missing = [name for name in _SYMBOLS if not hasattr(lib, name)]
    if missing:
        raise RuntimeError(f"{path} missing symbols {', '.join(missing)}. {hint}")
    return lib


def library_path() -> Path:
    """Validate the installed library without importing Torch."""
    load_library()
    return _path()
