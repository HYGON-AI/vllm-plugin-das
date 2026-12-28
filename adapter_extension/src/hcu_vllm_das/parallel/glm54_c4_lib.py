# SPDX-License-Identifier: Apache-2.0
"""Check the packaged GLM-5.4 C4 kernels without importing Torch or initializing a GPU."""
import ctypes
from pathlib import Path

C4_ABI = 1
EXPORTS = ("pack", "pg", "rope", "glm54_join", "gather8", "fill_rope",
           "index_rope", "split_kv", "wire", "store_wire", "glm54_select2048",
           "glm54_order2048", "glm54_select_route")


def packaged_path() -> Path:
    return Path(__file__).resolve().with_name("_glm54_c4.so")


def load_packaged() -> ctypes.CDLL:
    path = packaged_path()
    hint = ("Install the gfx938 hcu-vllm-das-plugin wheel containing GLM54 C4 "
            "or build adapter_extension with a gfx938-capable HIP compiler.")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. {hint}")
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"Cannot load {path}: {exc}. {hint}") from exc
    missing = [name for name in ("glm54_c4_abi", *EXPORTS) if not hasattr(lib, name)]
    if missing:
        raise RuntimeError(f"{path} missing symbols: {missing}. {hint}")
    lib.glm54_c4_abi.argtypes = []
    lib.glm54_c4_abi.restype = ctypes.c_int
    if lib.glm54_c4_abi() != C4_ABI:
        raise RuntimeError(f"Incompatible GLM54 C4 ABI at {path}. {hint}")
    return lib


def library_path() -> Path:
    load_packaged()
    return packaged_path()
