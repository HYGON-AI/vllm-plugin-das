# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for legacy Qwen3-VL plugin seams."""

from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.models import qwen3_vl_fp8_linear as fp8
from vllm_hcu.models import qwen3_vl_scheduler as scheduler


def test_phase_scheduler_preserves_core_quota_and_other_methods(monkeypatch):
    def initialize(instance, method):
        instance.vllm_config = SimpleNamespace(
            speculative_config=SimpleNamespace(method=method),
        )
        instance.num_spec_tokens = 3
        instance.scheduler_config = SimpleNamespace(max_num_seqs=2)
        instance.waiting = []
        instance.running = []
        instance.dynamic_sd_lookup = [0, 3, 2]

    monkeypatch.setattr(scheduler.AsyncScheduler, "__init__", initialize)
    monkeypatch.setattr(scheduler.AsyncScheduler, "schedule", lambda instance: instance.dynamic_sd_lookup)
    monkeypatch.setenv("HCU_NGRAM_MIN_MEAN_GENERATED", "20")
    ngram = scheduler.PhaseGatedNgramScheduler("ngram_gpu")
    ngram.running = [SimpleNamespace(is_prefill_chunk=True, num_output_tokens=100)]
    assert ngram.schedule() == [0, 0, 0]
    ngram.running[0].is_prefill_chunk = False
    ngram.running[0].num_output_tokens = 19
    assert ngram.schedule() == [0, 0, 0]
    ngram.running[0].num_output_tokens = 20
    assert ngram.schedule() == [0, 3, 2]
    ngram.waiting.append(object())
    assert ngram.schedule() == [0, 0, 0]
    monkeypatch.setenv("HCU_NGRAM_MIN_MEAN_GENERATED", "unused")
    assert scheduler.PhaseGatedNgramScheduler("eagle").schedule() == [0, 3, 2]


@pytest.mark.parametrize("have_out", (False, True))
def test_fp8_tiled_output_and_concat_use_identical_scales(monkeypatch, have_out):
    a = torch.arange(10.0).reshape(5, 2)
    b = torch.arange(6.0).reshape(2, 3)
    scale_a, scale_b = torch.tensor([0.5]), torch.tensor([0.25])
    seen = []

    def matmul(value, weight, *, scale_a, scale_b, out_dtype, bias=None):
        assert (scale_a.item(), scale_b.item()) == (0.5, 0.25)
        seen.append(value.shape[0])
        return ((value @ weight) * scale_a * scale_b).to(out_dtype)

    def out_kernel(value, weight, *, scale_a, scale_b, out_dtype, out):
        out.copy_(matmul(value, weight, scale_a=scale_a, scale_b=scale_b, out_dtype=out_dtype))

    monkeypatch.setattr(torch, "_scaled_mm", matmul)
    monkeypatch.setattr(fp8, "_TILE_ROWS", 2)
    monkeypatch.setattr(fp8, "_scaled_mm_out", lambda: out_kernel if have_out else None)
    monkeypatch.setenv("HCU_VLLM_QWEN3_VL_FP8_DIRECT_TILES", "1")
    actual = fp8._wide_fp8_mm(a, b, scale_a, scale_b, None, torch.float32)
    torch.testing.assert_close(actual, (a @ b) * scale_a * scale_b)
    assert seen == [2, 2, 1]
    assert fp8._compile_policy() == ("tiled-direct" if have_out else "tiled-concatenate")


def test_fp8_failed_registration_does_not_publish_compile_factor(monkeypatch):
    registry = {}
    monkeypatch.setattr(fp8.envs, "environment_variables", registry)

    def reject(*args, **kwargs):
        raise ValueError("simulated registration failure")

    monkeypatch.setattr(fp8, "register_linear_kernel", reject)
    with pytest.raises(ValueError, match="registration failure"):
        fp8.register_qwen3_vl_fp8_kernel()
    assert not registry
    calls = []
    monkeypatch.setattr(fp8, "register_linear_kernel", lambda *args, **kwargs: calls.append(args))
    fp8.register_qwen3_vl_fp8_kernel()
    fp8.register_qwen3_vl_fp8_kernel()
    assert len(calls) == 1
    assert registry[fp8._COMPILE_FACTOR] is fp8._compile_policy


def test_qwen_worker_registers_fp8_before_parent_only_for_opted_in_qwen3_vl(monkeypatch):
    from vllm_hcu.models import qwen3_vl_worker as worker

    calls = []
    monkeypatch.setenv("HCU_VLLM_QWEN3_VL_WIDE_FP8_TILES", "1")
    monkeypatch.setattr(fp8, "register_qwen3_vl_fp8_kernel", lambda: calls.append("linear"))
    monkeypatch.setattr(worker.HcuGPUWorker, "__init__", lambda *args: calls.append("parent"))

    hf_config = SimpleNamespace(model_type="qwen3_vl")
    config = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config))
    worker.Qwen3VLWorker(config)
    hf_config.model_type = "qwen3"
    worker.Qwen3VLWorker(config)
    hf_config.model_type = "qwen3_vl"
    monkeypatch.delenv("HCU_VLLM_QWEN3_VL_WIDE_FP8_TILES")
    worker.Qwen3VLWorker(config)
    assert calls == ["linear", "parent", "parent", "parent"]
