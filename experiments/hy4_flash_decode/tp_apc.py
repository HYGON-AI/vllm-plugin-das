# SPDX-License-Identifier: Apache-2.0
"""Create a fresh 0.33 TP-only text DFly + APC trial using native V2 decoder graphs."""

import hashlib
import shutil
import sys
from pathlib import Path

REL = Path("hcu_vllm_das/models/hy_v4_flash/quantization.py")
PIN = "eaa81cc87651bf2062270d1d63fb89e09d3161f1abf2bb8f6e82747c9cfb5e4a"
ADMISSION = """
    text_trial = (
        (cfg.additional_config or {}).get("hy4_flash_text_apc_trial") is True
        and mm is not None and mm.language_model_only is True
        and not mm.get_limit_per_prompt("image")
        and not mm.get_limit_per_prompt("video")
        and parallel.tensor_parallel_size in (2, 4, 8)
        and all(getattr(parallel, key) == 1 for key in (
            "pipeline_parallel_size", "data_parallel_size",
            "decode_context_parallel_size", "prefill_context_parallel_size"))
        and not parallel.enable_expert_parallel and not parallel.enable_dbo
        and not parallel.enable_eplb and cfg.lora_config is None
        and cfg.kv_transfer_config is None and cfg.speculative_config is not None
        and cfg.speculative_config.rejection_sample_method == "standard"
        and cfg.speculative_config.num_speculative_tokens in (2, 3, 5)
        and cfg.scheduler_config.max_num_seqs * (1 + cfg.speculative_config.num_speculative_tokens) <= cfg.scheduler_config.max_num_batched_tokens
        and cfg.scheduler_config.max_num_seqs * (1 + cfg.speculative_config.num_speculative_tokens) <= cfg.scheduler_config.max_num_scheduled_tokens
    )
"""


def stage(src, dest):
    if dest.exists() or src.resolve() in dest.resolve().parents:
        raise ValueError("Use a new independent directory")
    f = src / REL
    if hashlib.sha256(f.read_bytes()).hexdigest() != PIN:
        raise ValueError("Check the producer revision")
    code = f.read_text()
    marker = "    if (mm is None or mm.language_model_only\n"
    end = '            or mm.get_limit_per_prompt("video") != 0):'
    if code.count(marker) != 1 or code.count(end) != 1:
        raise ValueError("Check the native decoder graph dispatch")
    code = code.replace(
        marker, ADMISSION + marker.replace("if (", "if not text_trial and (")
    )
    compile(code, str(f), "exec")
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (dest / REL).write_text(code)


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
