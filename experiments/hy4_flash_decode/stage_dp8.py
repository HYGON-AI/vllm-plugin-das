# SPDX-License-Identifier: Apache-2.0
"""Explicit standalone DP8 decode with two Engram heads per device."""

import hashlib
import shutil
import sys
from pathlib import Path

REL = Path("hcu_vllm_das/models/hy_v4_flash/engram_ep8.py")
PIN = "123ab3983e949703ddc42c1af894d5db83c9aaa2ea4ac69a818a670ce9f3d746"
VL_PIN = "7fb091cb6e0933a5da4f7b16213328a59778510fd12f6c6177da5e3ebb456f23"
DECODE = """        if (vllm_config.additional_config or {}).get("hy4_decode_ep8_trial") is True:
            from .engram_ep8 import ep8_options
            # This worker is a standalone decoder, never a PCP producer.
            if os.getenv("HY4_P_N1", "0") != "0" or ep8_options(vllm_config) not in (64, 128):
                raise ValueError("Unexpected NUMA binding or EP8 decoder geometry")
            standalone = True
"""
ADMIT = """    if opts.get("hy4_decode_ep8_trial") is True:
        from .ep_dfly_graph import enabled
        if not (ep == EP and p.data_parallel_size == p.data_parallel_size_local == EP
                and p.tensor_parallel_size == p.pipeline_parallel_size == 1
                and p.prefill_context_parallel_size == p.decode_context_parallel_size == 1
                and p.enable_expert_parallel and enabled(config)
                and config.load_config.load_format in ("auto", "safetensors")
                and config.kv_transfer_config is None):
            raise ValueError("Expected standalone TP1 DP8 EP8 Graph decode")
        # All DP workers exchange the same extent, including idle workers.
        # There is no PCP division in this configuration.
        capacity = config.scheduler_config.max_num_batched_tokens
        sizes = config.compilation_config.cudagraph_capture_sizes or ()
        if capacity not in (64, 128) or max(sizes, default=0) > capacity:
            raise ValueError("Check EP8 decoder table exchange capacity")
        return capacity
"""


def stage(src, dest):
    if dest.exists() or src.resolve() in dest.resolve().parents:
        raise ValueError("Use a new isolated path")
    f = src / REL
    if hashlib.sha256(f.read_bytes()).hexdigest() != PIN:
        raise RuntimeError("Review supernode Engram implementation")
    marker = "    p = config.parallel_config\n"
    if f.read_text().count(marker) != 1:
        raise RuntimeError("Unexpected Engram owner")
    s = f.read_text().replace(marker, marker + ADMIT)
    compile(s, str(f), "exec")
    vl = f.with_name("vl_model.py")
    anchor = (
        "        if not standalone:\n            from .p_local import bind as bind_main"
    )
    if (
        hashlib.sha256(vl.read_bytes()).hexdigest() != VL_PIN
        or vl.read_text().count(anchor) != 1
    ):
        raise RuntimeError("Review PCP-only NUMA guard")
    body = vl.read_text().replace(anchor, DECODE + anchor)
    compile(body, str(vl), "exec")
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (dest / REL).write_text(s)
    (dest / REL.with_name(vl.name)).write_text(body)


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
