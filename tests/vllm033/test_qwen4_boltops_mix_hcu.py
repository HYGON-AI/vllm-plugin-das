# SPDX-License-Identifier: Apache-2.0
"""Graph replay contract for the opt-in gfx936 Qwen4 TP1 path."""

import os

import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="requires gfx936"),
]


@pytest.fixture(scope="module")
def tp1(tmp_path_factory):
    from vllm.plugins import load_general_plugins

    load_general_plugins()

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        get_tensor_model_parallel_world_size,
        init_distributed_environment,
        initialize_model_parallel,
    )

    if torch.distributed.is_initialized():
        assert get_tensor_model_parallel_world_size() == 1
        yield
        return

    torch.cuda.set_device(0)
    store = tmp_path_factory.mktemp("hc_tp1") / "dist"
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(1, 0, store.as_uri(), 0, backend="nccl")
        try:
            initialize_model_parallel(1, 1)
            assert get_tensor_model_parallel_world_size() == 1
            yield
        finally:
            cleanup_dist_env_and_memory()


@pytest.fixture(scope="module")
def bolt_mix_ops(tp1):
    from boltops.generic.triton.hc_combine import hc_combine_and_mix
    from hcu_vllm_das import qwen4_new_kernels as provider

    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx936"
    # The custom ops are registered once and retain the first callable.
    calls = []

    def tracked_combine(*args, **kwargs):
        if calls is not None:
            calls.append((kwargs["use_combine"], torch.cuda.is_current_stream_capturing()))
        return hc_combine_and_mix(*args, **kwargs)

    ops = provider._build_hc_tp1_ops(tracked_combine, None)
    yield ops, calls
    calls = None


@pytest.mark.parametrize("rows,inject", [(24, True), (2176, False)])
@torch.inference_mode()
def test_bolt_mix_replay(rows, inject, bolt_mix_ops):
    from boltops.generic.triton.hc_combine import hc_combine_and_mix

    (with_inj, no_inj, _, _), calls = bolt_mix_ops
    calls.clear()
    op = with_inj if inject else no_inj
    stream = torch.cuda.Stream()

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    with torch.cuda.stream(stream):
        x, block = rand(rows, 8192), rand(rows, 2048)
        prev = rand(rows, 272)[:, 256:260]
        norm = rand(8192)
        down, up = rand(272 if inject else 256, 8192) / 90, rand(8192, 256) / 16
        inputs = (x, block, prev, norm, down, up, 1e-6)
        for _ in range(3):
            op(*inputs)
        assert calls == [(inject, False)] * 3
        calls.clear()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = op(*inputs)
        assert calls == [(inject, True)]
        for _ in range(2):
            x.normal_()
            prev.normal_()
            block.normal_()
            graph.replay()
            expected = hc_combine_and_mix(block, x, prev, norm, down, up, use_combine=inject)
            assert len(actual) == (3 if inject else 2)
            for output, reference in zip(actual, expected):
                assert output.isfinite().all()
                torch.testing.assert_close(output, reference, rtol=0, atol=0)
