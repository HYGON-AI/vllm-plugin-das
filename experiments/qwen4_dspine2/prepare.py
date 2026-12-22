"""Build a local inference-only draft backend from pinned Tencent sources."""

import argparse
import ast
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

# Tencent/DSpine 63d70e56a381c0e11c648a1a57746f9bbdb273a7 (LF checkout).
SOURCES = {
    "models/qwen4_dspine2.py": "cef327771d6fda31be649b74ebbf5add63bc730fd17321364ead02cbc4ab6e5e",
    "qwen4/config.py": "c07bb99014bfc3481960a07069e20a758327455466d3dfbe15456a7c738b2438",
    "qwen4/kernels.py": "6667f1c2c7b0e78c7f501c1e5604d938de9dd9ad11312c21baaa5db4106fe499",
    "qwen4/tail_and_commit.py": "5a0cdf6726f027730fa6c4be735d0ba2c88ba314556264c13b762cae94ca64d6",
    "../License.txt": "4737bd6006cb8586adf13b1888702732953892f980d01186e877abc82ae22611",
}
CHECKPOINT = {
    "config.json": "20ee29f7b4b9ad9bc1f4d9d4643b51a2b4ad4860f2eaadc834c08838c4233742",
    "model.safetensors": "4ff56fbd6f3076f0ba9ff1545118d53203c0a74bd312d20f7cb6a0aa4e1abe9c",
}


def draft_path():
    root = Path(os.environ["DSPINE2_MODEL"]).resolve(strict=True)
    for name, expected in CHECKPOINT.items():
        with (root / name).open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected draft checkpoint file: {name}")
    return root


def generate(repo, dst):
    if dst.exists():
        raise FileExistsError(f"Choose a clean directory before regenerating {dst}")
    source = {}
    for name, expected in SOURCES.items():
        data = (repo / "sglang_dspine" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected Tencent source: {name}")
        source[name] = data
    # Keep forward_draft_step. Drop the SGLang server entry point.
    model = source["models/qwen4_dspine2.py"].decode().split("    def forward(\n", 1)[0]
    model = model.replace(
        "from sglang.srt.layers.logits_processor import LogitsProcessorOutput", ""
    )
    model = model.replace("from sglang_dspine.qwen4.", "from .")
    model = model.replace(
        "int(props.shared_memory_per_multiprocessor)",
        'int(getattr(props, "shared_memory_per_multiprocessor", 0))',
    )
    ast.parse(model)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp) / dst.name
        stage.mkdir()
        (stage / "__init__.py").touch()
        for name, data in source.items():
            if not name.startswith("models/"):
                (stage / Path(name).name).write_bytes(data)
        (stage / "model.py").write_bytes(model.encode())
        stage.rename(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    generate(parser.parse_args().repo, Path(__file__).resolve().parent / "dspine_local")
