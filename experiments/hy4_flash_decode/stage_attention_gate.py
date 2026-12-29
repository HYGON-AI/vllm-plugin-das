# SPDX-License-Identifier: Apache-2.0
"""Try running the TP4 local gate in parallel with IndexPool and MLA."""

import argparse
import hashlib
import shutil
from pathlib import Path

from stage_ihc import ROOT, check
from stage_pool_write import PINS
from stage_score_bank import once

ATTN = "attention.py"
PIN = "ddab50a6afba4fe32a91f96f5b6cddf09062716d30331ed3130df0e9a947de07"
LEAF = """    owner._indexer_and_attn(
        hidden_states, q_c, positions, q, kv_c_normed, k_pe, out
    )
"""
RUN = """    rows = hidden_states.shape[0]
    use_aux = (hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
               and 1 <= rows <= 64 and hidden_states.shape[1] == 3072
               and get_tensor_model_parallel_world_size() == 4
               and out.shape == gate.shape and gate.shape[1] in (2048,4096)
               and torch.cuda.is_current_stream_capturing())
    if use_aux:
        main = torch.cuda.current_stream(hidden_states.device)
        aux = _d_gate_streams.get(hidden_states.device)
        if aux is None:
            raise RuntimeError("Expected a gate stream before graph capture")
        aux.wait_stream(main)
    try:
        if use_aux:
            with torch.cuda.stream(aux):
                gate.copy_(owner.linear_gate(hidden_states)[0])
        owner._indexer_and_attn(
            hidden_states, q_c, positions, q, kv_c_normed, k_pe, out
        )
    finally:
        # Both inputs and gate are allocated on main. Always join before
        # main may consume the gate or recycle either underlying storage.
        if use_aux:
            main.wait_stream(aux)
    if not use_aux:
        gate.copy_(owner.linear_gate(hidden_states)[0])
    elif (rows, gate.shape[1]) not in _d_seen:
        _d_seen.add((rows, gate.shape[1]))
        from vllm.logger import init_logger
        init_logger(__name__).info("HY4 local gate overlap captured rows=%d cols=%d", rows, gate.shape[1])
"""
INIT = """        current = torch.device("cuda",torch.cuda.current_device())
        if current not in _d_gate_streams:
            _d_gate_streams[current] = torch.cuda.Stream(device=current)
"""


def rewrite(text):
    sig = "    out: torch.Tensor,\n    layer_name: str,"
    if text.count(sig) != 2:
        raise ValueError("Check attention schema")
    text = text.replace(
        sig, "    out: torch.Tensor,\n    gate: torch.Tensor,\n    layer_name: str,"
    )
    text = once(
        text,
        "def _flash_indexer_and_attn_impl(",
        "_d_gate_streams = {}\n_d_seen = set()\n\ndef _flash_indexer_and_attn_impl(",
    )
    point = "        self._bind_attention_compile_boundary(vllm_config)"
    text = once(text, point, INIT + point)
    text = once(text, LEAF, RUN)
    call = "        torch.ops.vllm.hcu_hyv4_flash_indexer_and_attn("
    text = once(text, call, "        gate = torch.empty_like(out)\n" + call)
    text = once(text, "kv_c, k_pe, out,\n", "kv_c, k_pe, out, gate,\n")
    text = once(text, 'mutates_args=["out"]', 'mutates_args=["out", "gate"]')
    text = once(
        text, "torch.sigmoid(self.linear_gate(hidden_states)[0])", "torch.sigmoid(gate)"
    )
    return once(text, "projections/norms/gates", "output projections/norms")


def stage(src, dst):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Expected a fresh sibling")
    check(src / ROOT, {**PINS, ATTN: PIN})
    path = ROOT / ATTN
    body = rewrite((src / path).read_text())
    compile(body, ATTN, "exec")
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    (dst / path).write_text(body)
    print(path, hashlib.sha256((dst / path).read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    a = p.parse_args()
    stage(a.src, a.dst)
