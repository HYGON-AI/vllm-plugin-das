# SPDX-License-Identifier: Apache-2.0
"""GLM54 DP8 Decode only. No changes to PCP or shared IPC weights."""
from pathlib import Path


def library_path() -> Path:
    """Return the installed kernel without initializing Torch or a device."""
    path = Path(__file__).resolve().with_name("glm54_decode_fp8.so")
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Install a gfx938 build of hcu-vllm-das-plugin "
            "or rebuild adapter_extension with a gfx938-capable hipcc."
        )
    return path
