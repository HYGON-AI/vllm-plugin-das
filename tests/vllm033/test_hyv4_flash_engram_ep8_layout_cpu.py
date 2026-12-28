# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual FlashEmbedding class geometry without importing vLLM.

The class and head_range function are compiled directly from production AST.
Only the vLLM loader and rank helpers are replaced with CPU stubs.
"""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import torch
from torch import nn


SOURCE = (Path(__file__).resolve().parents[2] / "adapter_extension/src/"
          "hcu_vllm_das/models/hy_v4_flash/engram.py")
tree = ast.parse(SOURCE.read_text())
selected = [node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name in ("head_range", "FlashEmbedding")]
assert len(selected) == 2
namespace = dict(np=np, torch=torch, nn=nn,
                 get_tensor_model_parallel_world_size=lambda: 1,
                 get_tensor_model_parallel_rank=lambda: 0,
                 is_uva_available=lambda: False,
                 set_weight_attrs=lambda parameter, attrs: None,
                 logger=NS(info=lambda *args: None))
exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"),
     namespace)
FlashEmbedding = namespace["FlashEmbedding"]


def test_ep8_options_20480_budget():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] /
                           "adapter_extension/src"))
    source = SOURCE.with_name("engram_ep8.py")
    tree = ast.parse(source.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == "ep8_options")
    local = dict(KEY="hyv4_flash_engram_ep8", EP=8,
                 __package__="hcu_vllm_das.models.hy_v4_flash")
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"),
         local)
    cfg = NS(additional_config={"hyv4_flash_engram_ep8": True},
             parallel_config=NS(enable_expert_parallel=True,
                 tensor_parallel_size=1, pipeline_parallel_size=1,
                 decode_context_parallel_size=1,
                 prefill_context_parallel_size=8, data_parallel_size=1),
             load_config=NS(load_format="safetensors"),
             scheduler_config=NS(max_num_batched_tokens=20480,
                                 max_num_seqs=16),
             compilation_config=NS(cudagraph_capture_sizes=[1, 2, 64]))
    assert local["ep8_options"](cfg) == 2592
    cfg.additional_config["hyv4_flash_engram_cpu_offload"] = True
    try:
        local["ep8_options"](cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("EP8 accepted CPU Engram storage")


def test_ep8_and_legacy_ep16_bounds():
    sizes = [17 + (i * 11) % 31 for i in range(16)]
    for rank in range(8):
        first, stop = 2 * rank, 2 * rank + 2
        layer = FlashEmbedding(sizes, 96, None, False, ep_head=(first, stop))
        assert (layer.vocab_start, layer.vocab_end) == (
            sum(sizes[:first]), sum(sizes[:stop]))
        assert layer.embedding.weight.shape == (0,)
        assert (layer.head_start, layer.head_end) == (0, 16)
    for head in range(16):
        layer = FlashEmbedding(sizes, 96, None, False, ep_head=head)
        assert (layer.vocab_start, layer.vocab_end) == (
            sum(sizes[:head]), sum(sizes[:head + 1]))


def test_ep8_invalid_storage_and_span():
    sizes = [7] * 16
    for heads, dim, dtype, offload in (
        ((1, 3), 96, None, False), ((0, 3), 96, None, False),
        ((14, 17), 96, None, False), ((0, 2), 95, None, False),
        ((0, 2), 96, torch.bfloat16, False),
        ((0, 2), 96, None, True),
    ):
        try:
            FlashEmbedding(sizes, dim, dtype, offload, ep_head=heads)
        except ValueError:
            pass
        else:
            raise AssertionError((heads, dim, dtype, offload))


if __name__ == "__main__":
    test_ep8_and_legacy_ep16_bounds()
    test_ep8_invalid_storage_and_span()
    test_ep8_options_20480_budget()
    print("ENGRAM_EP8_LAYOUT_CPU_PASS")
