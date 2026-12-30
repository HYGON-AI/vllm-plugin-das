# SPDX-License-Identifier: Apache-2.0
"""Build the optional gfx936 vision LayerNorm library before packaging."""
import os
import subprocess
import tempfile
from importlib import metadata
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "csrc/vision_norm_quant/vision_norm_quant.hip"
    output = root / "vllm_hcu/ops/_vision_norm_quant_gfx936.so"
    include = metadata.distribution("torch").locate_file("torch/include")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        library = Path(tmp) / output.name
        subprocess.run(
            [
                os.environ.get("HIPCC", "/opt/dtk/bin/hipcc"),
                "-O3", "-ffp-contract=fast", "-DUSE_ROCM", "-std=c++17",
                "--offload-arch=gfx936", "-shared", "-fPIC",
                f"-I{include}", str(source), "-o", str(library),
            ],
            check=True,
        )
        library.replace(output)


if __name__ == "__main__":
    main()
