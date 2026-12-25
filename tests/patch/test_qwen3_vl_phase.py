# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for the opt-in phase split, config and worker admission."""

import os
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.gemm_tuning import launcher
from vllm_hcu.model_executor.layers import qwen3_vl_phase as phase
from vllm_hcu.patch.config import HcuFeatureConfig, get_hcu_config
from vllm_hcu.patch.platform.core_fix.patch_vllm_config import apply_qwen3_vl_master


@pytest.mark.parametrize("dims", [(1,), (16,), (236,), (2, 128), (257,), (2, 256)])
@pytest.mark.parametrize("text", [True, False])
def test_phase_routes_by_flattened_rows(monkeypatch, dims, text):
    monkeypatch.setattr(phase, "TEXT_SHAPES", {(16, 8)} if text else set())
    weight = torch.ones(16, 8, dtype=torch.bfloat16)
    x = torch.ones(*dims, 16, dtype=weight.dtype)[..., ::2]
    calls = []
    packed_mm = phase._packed_mm

    def record(x, kn, bias):
        calls.append(kn.shape)
        assert kn.is_contiguous()
        return packed_mm(x, kn, bias)

    monkeypatch.setattr(phase, "_packed_mm", record)
    result = phase.project(x, weight)
    native = text and x.numel() // 8 <= 256
    assert calls == ([] if native else [(8, 16)])
    assert result.shape == (*dims, 16) and result.is_contiguous()
    torch.testing.assert_close(result, torch.full_like(result, 8))


def test_compiled_dynamic_projection(monkeypatch):
    monkeypatch.setattr(phase, "TEXT_SHAPES", {(16, 8)})
    weight = torch.randn(16, 8)
    graphs = []

    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    @torch.compile(backend=capture, dynamic=True, fullgraph=True)
    def run(x):
        return phase.project(x, weight)

    # Start with M distinct from K and N to avoid duck shaping in Dynamo.
    for m in (32, 257, 256, 16, 257):
        weight.data.add_(1)
        x = torch.randn(m, 8)
        torch.testing.assert_close(run(x), torch.nn.functional.linear(x, weight))
    assert len(graphs) == 1


def test_phase_explicit_opt_in(monkeypatch):
    assert not get_hcu_config(None).qwen3_vl_phase_gemm
    with pytest.raises(TypeError):
        HcuFeatureConfig(qwen3_vl_phase_gemm="true")
    policy = HcuFeatureConfig(qwen3_vl_phase_gemm=True)
    config = NS(additional_config={"hcu": policy.to_dict()})
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert apply_qwen3_vl_master(get_hcu_config(config)).qwen3_vl_phase_gemm
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not apply_qwen3_vl_master(get_hcu_config(config)).qwen3_vl_phase_gemm


def test_phase_admission(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", NS(envs=NS(VLLM_BATCH_INVARIANT=False)))
    monkeypatch.setenv("VLLM_USE_NN", "0")
    monkeypatch.delenv(launcher.LIBPATH, raising=False)
    monkeypatch.delenv(launcher.PROFILE, raising=False)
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
    monkeypatch.setattr(launcher, "activate_worker", lambda device, **kwargs: None)
    for obj, key, value in (
        (config.model_config.hf_config, "model_type", "llama"),
        (config.model_config, "dtype", torch.float16),
        (config.parallel_config, "tensor_parallel_size", 2),
        (config.scheduler_config, "max_num_seqs", 257),
        (config, "speculative_config", object()),
        (config.cache_config, "block_size", 64),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            with pytest.raises(ValueError, match="Qwen3-VL-8B"):
                launcher.prepare_qwen3_vl(config, 0)
    with pytest.raises(RuntimeError, match="gfx946"):
        launcher.prepare_qwen3_vl(config, 0)
    monkeypatch.setenv(launcher.LIBPATH, "explicit")
    with pytest.raises(ValueError, match="bundled"):
        launcher.prepare_qwen3_vl(config, 0)
    assert os.environ[launcher.LIBPATH] == "explicit"


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("inference", [False, True])
def test_state_dict_reload_keeps_phase_boundary_consistent(
    monkeypatch, assign, inference
):
    monkeypatch.setattr(phase, "TEXT_SHAPES", {(16, 8)})
    with torch.inference_mode(inference), torch.no_grad():
        layer = torch.nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
        x = torch.ones(257, 8, dtype=layer.weight.dtype)
        for value in (2, 3):
            layer.load_state_dict(
                {"weight": torch.full_like(layer.weight, value)}, assign=assign
            )
            for m in (256, 257):
                torch.testing.assert_close(
                    phase.project(x[:m], layer.weight), layer(x[:m])
                )


@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("text", [True, False])
def test_direct_weight_edits_cross_phase_boundary(monkeypatch, inference, text):
    monkeypatch.setattr(phase, "TEXT_SHAPES", {(16, 8)} if text else set())
    with torch.inference_mode(inference), torch.no_grad():
        w = torch.ones(16, 8, dtype=torch.bfloat16)
        x = torch.zeros(257, 8, dtype=w.dtype)
        x[:, 0] = 1

        def check():
            for m in (256, 257):
                y = phase.project(x[:m], w)
                expected = w[:, 0].expand(m, -1)
                torch.testing.assert_close(y, expected, rtol=0, atol=0)

        check()
        w.copy_(torch.full_like(w, 2))
        check()
        w.fill_(3)
        check()
        w.data.copy_(torch.full_like(w, 4))
        check()
        w.data[7, 0] = -5
        check()


@pytest.mark.hcu
@pytest.mark.parametrize("shape", sorted(phase.PROJECTION_SHAPES))
@torch.inference_mode()
def test_direct_writes_visible_in_captured_projections(shape):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires gfx946")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx946" or props.multi_processor_count != 96:
        pytest.skip("requires one 96-CU gfx946")

    stream = torch.cuda.Stream(device=0)
    with torch.cuda.stream(stream):
        n, k = shape
        weight = torch.ones(n, k, dtype=torch.bfloat16, device="cuda:0")
        assert phase.eligible(weight)
        x = torch.zeros(257, k, dtype=weight.dtype, device=weight.device)
        x[:, 0] = 1

        bias = None
        if shape in phase.VISION_SHAPES:
            x[:, 1] = 2**-9
            bias = weight.new_zeros(n)

        def run():
            return [phase.project(x[:m], weight, bias) for m in (256, 257)]

        for _ in range(3):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = run()
        for value in (2, 3):
            weight.data.copy_(torch.full_like(weight, value))
            weight.data[7, 0] = -value
            if bias is not None:
                # Cancel the leading term, leaving only the small residual.
                bias.copy_(weight[:, 0].neg())
            graph.replay()
            for y in outputs + run():
                if bias is None:
                    expected = torch.full_like(y, value)
                    expected[:, 7] = -value
                else:
                    expected = torch.full_like(y, value * 2**-9)
                torch.testing.assert_close(y, expected, rtol=0, atol=0)


@pytest.mark.parametrize("updated", [(0,), (0, 1)])
@torch.inference_mode()
def test_phase_reads_current_layer_from_shared_prefetch_slot(monkeypatch, updated):
    monkeypatch.setattr(phase, "TEXT_SHAPES", {(16, 8)})
    weights = [torch.full((16, 8), v, dtype=torch.bfloat16) for v in (1, 3)]
    slot = torch.empty_like(weights[0])
    x = torch.zeros(257, 8, dtype=slot.dtype)
    x[:, 0] = 1

    def run_layers():
        for weight in weights:
            # Both layers reuse this one storage address on successive calls.
            slot.copy_(weight)
            for m in (1, 256, 257):
                actual = phase.project(x[:m], slot)
                expected = weight[:, 0].expand(m, -1)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    run_layers()
    for i in updated:
        weights[i].add_(1)
    run_layers()
