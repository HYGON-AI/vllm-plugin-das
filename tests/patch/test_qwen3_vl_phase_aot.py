# SPDX-License-Identifier: Apache-2.0
"""Restore a cached phase projection before the first forward in a new worker."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


def _roundtrip(path, mode):
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx._graph_pickler import GraphPickler, Options
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    from vllm_hcu.gemm_tuning import launcher

    name = "qwen3_vl_phase_linear_v3"
    # Importing the generic launcher alone must leave phase dispatch disabled.
    assert not hasattr(torch.ops.vllm_hcu, name)
    if mode == "save":
        from vllm_hcu.model_executor.layers import qwen3_vl_phase  # noqa: F401

        graph = torch.fx.Graph()
        x, w = graph.placeholder("x"), graph.placeholder("weight")
        op = getattr(torch.ops.vllm_hcu, name).default
        bias = graph.placeholder("bias")
        graph.output(
            (graph.call_function(op, (x, w)), graph.call_function(op, (x, w, bias)))
        )
        module = torch.fx.GraphModule({}, graph)
        path.write_bytes(GraphPickler.dumps(module, Options(ops_filter=None)))
        return

    # Simulate only worker admission and device-specific table preparation.
    sys.modules["vllm"] = NS(envs=NS(VLLM_BATCH_INVARIANT=False))
    launcher.activate_worker = lambda *args, **kwargs: lambda: None
    config = NS(
        model_config=NS(
            hf_config=NS(model_type="qwen3_vl"),
            hf_text_config=NS(
                hidden_size=4096, intermediate_size=12288, num_hidden_layers=36
            ),
            dtype=torch.bfloat16,
            quantization=None,
        ),
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
        speculative_config=None,
        scheduler_config=NS(max_num_seqs=256),
        cache_config=NS(block_size=128),
        lora_config=None,
    )
    cleanup = launcher.prepare_qwen3_vl(config, 0)
    try:
        # No warmup, eager projection, or compilation fallback on the read side.
        module = GraphPickler.loads(
            path.read_bytes(), FakeTensorMode(shape_env=ShapeEnv())
        )
        module.recompile()
        with FakeTensorMode():
            outputs = module(
                torch.empty(257, 4096), torch.empty(4096, 4096), torch.empty(4096)
            )
            assert all(y.shape == (257, 4096) for y in outputs)
        # Exercise the O projection on both sides of the former row threshold.
        x = torch.zeros(257, 4096)
        x[:, 0] = 1
        w = torch.ones(4096, 4096)
        for m in (256, 257):
            w.add_(1)
            bias = torch.arange(4096, dtype=x.dtype)
            plain, biased = module(x[:m], w, bias)
            expected = w[:, 0].expand(m, -1)
            torch.testing.assert_close(plain, expected)
            torch.testing.assert_close(biased, expected + bias)
    finally:
        cleanup()


@pytest.mark.isolated_process
def test_phase_fx_cache_loads_before_first_forward(tmp_path):
    env = {**os.environ, "VLLM_USE_NN": "0", "VLLM_PLUGINS": "__disabled__"}
    env.pop("ROCBLAS_TENSILE_LIBPATH", None)
    env.pop("VLLM_HCU_GEMM_PROFILE", None)
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    for mode in ("save", "load", "load"):
        result = subprocess.run(
            [sys.executable, __file__, str(tmp_path / "graph.pkl"), mode],
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    _roundtrip(Path(sys.argv[1]), sys.argv[2])
