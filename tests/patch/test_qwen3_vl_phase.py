# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the opt-in phase split, config and worker admission."""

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
    # Distinct values expose which representation was read, even at the boundary.
    monkeypatch.setattr(phase, "TEXT_SHAPES", {(16, 8)} if text else set())
    weight = torch.ones(16, 8, dtype=torch.bfloat16)
    packed = torch.full((8, 16), 2, dtype=weight.dtype)
    x = torch.ones(*dims, 16, dtype=weight.dtype)[..., ::2]
    result = phase.project(x, weight, packed)
    native = text and x.numel() // 8 <= 256
    assert result.shape == (*dims, 16) and result.is_contiguous()
    torch.testing.assert_close(result, torch.full_like(result, 8 if native else 16))


def test_compiled_dynamic_projection(monkeypatch):
    monkeypatch.setattr(phase, "TEXT_SHAPES", {(16, 8)})
    weight = torch.randn(16, 8)
    packed = weight.t().contiguous()
    graphs = []

    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    @torch.compile(backend=capture, dynamic=True, fullgraph=True)
    def run(x):
        return phase.project(x, weight, packed)

    # Start with M distinct from K and N to avoid duck shaping in Dynamo.
    for m in (32, 257, 256, 16):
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


def test_checkpoint_repack_reuses_existing_storage():
    layer = torch.nn.Linear(8, 16, dtype=torch.bfloat16)
    with torch.inference_mode():
        packed = torch.zeros(8, 16, dtype=layer.weight.dtype)
        layer.register_buffer("_qwen3_vl_kn", packed, persistent=False)
    phase.pack_projection(layer)
    assert layer._qwen3_vl_kn is packed
    torch.testing.assert_close(packed, layer.weight.T)
    assert "_qwen3_vl_kn" not in layer.state_dict()
    layer.weight = torch.nn.Parameter(torch.ones(16, 7, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="Incompatible Qwen3-VL"):
        phase.refresh_projections(layer)


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("inference", [False, True])
def test_state_dict_reload_keeps_phase_boundary_consistent(
    monkeypatch, assign, inference
):
    monkeypatch.setattr(phase, "TEXT_SHAPES", {(16, 8)})
    with torch.inference_mode(inference), torch.no_grad():
        model = torch.nn.ModuleList(
            torch.nn.Linear(8, n, bias=False, dtype=torch.bfloat16) for n in (16, 12)
        )
        for layer in model:
            layer.weight.fill_(1)
            layer.register_buffer(
                "_qwen3_vl_kn", layer.weight.T.contiguous(), persistent=False
            )
            before = len(layer._load_state_dict_post_hooks)
            phase.pack_projection(layer)
            phase.pack_projection(layer)
            assert len(layer._load_state_dict_post_hooks) == before + 1
        packed = [layer._qwen3_vl_kn for layer in model]
        x = torch.zeros(257, 8, dtype=torch.bfloat16)
        x[:, 0] = 1
        for value in (2, 3):
            state = {
                k: torch.full_like(w, value) for k, w in model.state_dict().items()
            }
            assert set(state) == {"0.weight", "1.weight"}
            model.load_state_dict(state, assign=assign)
            for layer, buf in zip(model, packed):
                assert layer._qwen3_vl_kn is buf
                for m in (256, 257):
                    result = phase.project(x[:m], layer.weight, buf)
                    torch.testing.assert_close(
                        result, torch.full_like(result, value), rtol=0, atol=0
                    )


@pytest.mark.parametrize("inference", [False, True])
def test_direct_copy_requires_refresh_before_resuming(monkeypatch, inference):
    monkeypatch.setattr(phase, "TEXT_SHAPES", {(16, 8)})
    with torch.inference_mode(inference), torch.no_grad():
        layer = torch.nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
        layer.weight.fill_(1)
        packed = layer.weight.T.contiguous()
        layer.register_buffer("_qwen3_vl_kn", packed, persistent=False)
        phase.pack_projection(layer)
        ptr = packed.data_ptr()
        x = torch.zeros(257, 8, dtype=layer.weight.dtype)
        x[:, 0] = 1
        # Raw writes bypass load_state_dict and both Worker update callbacks.
        layer.weight.copy_(torch.full_like(layer.weight, 2))
        phase.refresh_projections(layer)
        assert layer._qwen3_vl_kn.data_ptr() == ptr
        for m in (256, 257):
            y = phase.project(x[:m], layer.weight, packed)
            torch.testing.assert_close(y, torch.full_like(y, 2), rtol=0, atol=0)
