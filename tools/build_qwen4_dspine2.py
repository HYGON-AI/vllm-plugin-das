# SPDX-License-Identifier: Apache-2.0
"""Build a Plugin wheel with the optional pinned Tencent Qwen4 BF16 draft kernels.

Run from a source checkout. No SGLang installation or network access required.
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REVISION = "63d70e56a381c0e11c648a1a57746f9bbdb273a7"
HASHES = {
    "sglang_dspine/models/qwen4_dspine2.py": "cef327771d6fda31be649b74ebbf5add63bc730fd17321364ead02cbc4ab6e5e",
    "sglang_dspine/qwen4/config.py": "c07bb99014bfc3481960a07069e20a758327455466d3dfbe15456a7c738b2438",
    "sglang_dspine/qwen4/kernels.py": "6667f1c2c7b0e78c7f501c1e5604d938de9dd9ad11312c21baaa5db4106fe499",
    "sglang_dspine/qwen4/tail_and_commit.py": "5a0cdf6726f027730fa6c4be735d0ba2c88ba314556264c13b762cae94ca64d6",
    "License.txt": "4737bd6006cb8586adf13b1888702732953892f980d01186e877abc82ae22611",
}


def stage(source, project):
    files = {}
    for name, digest in HASHES.items():
        data = (source / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Expected Tencent/DSpine {REVISION}, mismatch in {name}")
        files[Path(name).name] = data.decode()
    license_text = files.pop("License.txt")
    model = files.pop("qwen4_dspine2.py").split("    def forward(\n", 1)[0]
    # Only forward_draft_step is used. Avoid importing the SGLang server.
    model = model.replace(
        "from sglang.srt.layers.logits_processor import LogitsProcessorOutput", ""
    )
    model = model.replace("from sglang_dspine.qwen4.", "from .")
    model = model.replace(
        "int(props.shared_memory_per_multiprocessor)",
        'int(getattr(props, "shared_memory_per_multiprocessor", 0))',
    )
    files["model.py"] = (
        "# Adapted for HCU. Removed SGLang forward, adjusted imports and LDS probe.\n"
        + model
    )
    dst = project / "src/hcu_vllm_das/dspine2/dspine_local"
    dst.mkdir()
    (dst / "__init__.py").touch()
    for name, text in files.items():
        compile(text, name, "exec")
        (dst / name).write_text(text, encoding="utf-8")
    with (project / "NOTICE").open("a", encoding="utf-8") as f:
        f.write(f"\nThis build includes Tencent/DSpine {REVISION}.\n{license_text}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help=f"Tencent/DSpine checkout at {REVISION}"
    )
    parser.add_argument("--wheel-dir", type=Path, default=Path("dist"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "adapter_extension"
        shutil.copytree(
            Path(__file__).resolve().parents[1] / "adapter_extension",
            project,
            ignore=shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__"),
        )
        stage(args.source, project)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--no-index",
                "--no-cache-dir",
                "--wheel-dir",
                str(args.wheel_dir),
                str(project),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
