# SPDX-License-Identifier: Apache-2.0
"""Isolated gfx938 AITER routing trial against the pinned D baseline."""

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path("hcu_vllm_das/models/hy_v4_flash")
HASHES = {
    "core_moe.py": "64a0e268b24942f3ae062cf3c2b21a45319c382922cc814da44a08ae307e615b",
    "fused_routing.py": "64aa85222d5b197ca6504a8f99c00294114951ffdac6e4a4d326864a84afdbb1",
    "sigmoid_gate.py": "ac36c258023b036cb0a4f18a186c95b24b808e8ed395156a937f8f71efa9c504",
}


def admitted(props, cfg):
    p = cfg.parallel_config
    return (
        props.gcnArchName.split(":")[0] == "gfx938"
        and props.multi_processor_count == 64
        and (p.tensor_parallel_size, p.data_parallel_size) in ((4, 1), (2, 2))
        and p.prefill_context_parallel_size
        == p.decode_context_parallel_size
        == p.pipeline_parallel_size
        == 1
        and not (p.enable_expert_parallel or p.enable_eplb or p.enable_elastic_ep)
        and cfg.kernel_config.moe_backend == "aiter"
        and cfg.model_config.hf_text_config.model_type == "hy_v4_flash"
        and cfg.speculative_config is not None
        and cfg.speculative_config.method == "dfly"
        and cfg.kv_transfer_config is None
    )


def stage(src, dst):
    import inspect

    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Require fresh external tree")
    for filename, expected in HASHES.items():
        path = src / ROOT / filename
        if (
            path.resolve() != path
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"Requalify gate for {filename}")
    rel = ROOT / "fused_routing.py"
    body = (src / rel).read_text()
    old = 'if props.gcnArchName.split(":")[0] != "gfx936":'
    if body.count(old) != 1:
        raise ValueError("Unknown gate")
    body = body.replace(old, old[:-1] + " and not _d4_gfx938(props, cfg):")
    body += "\n\n" + inspect.getsource(admitted).replace(
        "def admitted(", "def _d4_gfx938("
    )
    compile(body, str(rel), "exec")
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    (dst / rel).write_text(body)


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
