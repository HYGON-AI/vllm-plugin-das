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


IPC_ABI = 1
IPC_WIDTHS = (4, 8, 12, 16)


def load_ipc_library(width: int) -> ctypes.CDLL:
    """Validate the exact DP8 packet layout before any worker allocates IPC memory."""
    if type(width) is not int or width not in IPC_WIDTHS:
        raise ValueError(f"Unsupported GLM54 IPC width {width}")
    path = Path(__file__).resolve().with_name(f"ep{width}.so")
    hint = "Install the gfx938 hcu-vllm-das-plugin wheel with GLM54 IPC ABI 1."
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. {hint}")
    if not path.stat().st_size:
        raise RuntimeError(f"Empty library {path}. {hint}")
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"Cannot load {path}: {exc}. {hint}") from exc
    expected = {
        "glm54_ipc_abi": IPC_ABI,
        "bs64_ipc_rows": width,
        "bs64_ipc_bytes": 256 + 8 * width * (6144 * 4 + 6212),
    }
    for name in (*expected, "send_packets", "collect_packets", "bs64_ipc_sparse_combine"):
        if not hasattr(lib, name):
            raise RuntimeError(f"{path} missing symbol {name}. {hint}")
    for name, value in expected.items():
        query = getattr(lib, name)
        query.argtypes = []
        query.restype = ctypes.c_int
        actual = query()
        if actual != value:
            raise RuntimeError(f"{path} {name} returned {actual}, expected {value}. {hint}")
    return lib
