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
from hcu_vllm_das.parallel.glm54_decode import DECODE_ABI, library_path

path = library_path()
if DECODE_ABI != 1 or not path.resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit(f"Unexpected GLM54 Decode ABI or library location: {path}")
print(f"Verified GLM54 Decode ABI {DECODE_ABI} at {path}")
PY
