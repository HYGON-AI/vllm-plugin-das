#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Verify the actual release artifact, isolated from checkouts and editable installs.
set -euo pipefail
if [[ $# != 1 || ! -f "$1" || "$1" == *-any.whl ]]; then
    echo "Expected one gfx938 platform wheel" >&2
    exit 1
fi
venv=$(mktemp -d)
trap 'rm -rf "$venv"' EXIT
"${PYTHON:-python3}" -m venv "$venv"
"$venv/bin/python" -I -m pip install --no-index --no-deps "$1"
"$venv/bin/python" -I - <<'PY'
from pathlib import Path
import sys
from hcu_vllm_das.parallel.glm54_decode import DECODE_ABI, library_path, load_ipc_library, load_kernel

from hcu_vllm_das.parallel import glm54_c4_lib

c4 = glm54_c4_lib.library_path()
if not c4.resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit(f"Unexpected GLM54 C4 library location: {c4}")
print(f"Verified GLM54 C4 ABI {glm54_c4_lib.C4_ABI} at {c4}")
path = library_path()
if DECODE_ABI != 1 or not path.resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit(f"Unexpected GLM54 Decode ABI or library location: {path}")
for name in ("hs_exact", "hs_dsa10", "hsread", "words", "fence"):
    lib = load_kernel(name)
    if Path(lib._name).resolve().parent != path.parent:
        raise SystemExit(f"Unexpected GLM54 kernel location: {lib._name}")
    print(f"Verified GLM54 kernel {name} at {lib._name}")
for width in (4, 8, 12, 16):
    lib = load_ipc_library(width)
    if Path(lib._name).resolve().parent != path.parent:
        raise SystemExit(f"Unexpected GLM54 IPC library location: {lib._name}")
    print(f"Verified GLM54 IPC width {width} at {lib._name}")
print(f"Verified GLM54 Decode ABI {DECODE_ABI} at {path}")
PY
