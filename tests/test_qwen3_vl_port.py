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


@pytest.mark.parametrize("unsupported", (
    None, "nested", "binary", "native_lookahead", "padding", "scales", "rejection", "core",
    "gfx946", "gfx946_bad_page",
))
def test_legacy_ngram_opens_only_the_qualified_q1_contract(monkeypatch, unsupported):
    from vllm_hcu.models import qwen3_vl_ngram_v2 as ngram

    for key, value in {
        "VLLM_HCU_QWEN3_VL_NGRAM_V2": "1",
        "VLLM_KV_CACHE_LAYOUT": "HND",
        "VLLM_HCU_USE_FLASH_ATTN_VARLEN": "1",
        "VLLM_HCU_E4M3_SEGMENTED_PREFILL": "1",
        "HCU_VLLM_QWEN3_VL_NATIVE_LOOKAHEAD": "1",
        "HCU_VLLM_QWEN3_VL_PADDED_DECODE": "0",
        "PA_PARTITION_SIZE": "512",
        "PA_REFACTORING_DISABLE": "0",
        "HCU_VLLM_QWEN3_VL_E4M3_64BIT_PA_BINARY": ngram._QUALIFIED_BINARY,
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(ngram, "__version__", ngram._QUALIFIED_CORE)
    model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3_vl"), dtype=torch.bfloat16,
        max_model_len=8192, get_num_attention_heads=lambda _: 32,
        get_num_kv_heads=lambda _: 8, get_head_size=lambda: 128,
    )
    cfg = SimpleNamespace(
        model_config=model,
        parallel_config=SimpleNamespace(
            worker_cls=ngram._WORKER_PATH, tensor_parallel_size=1,
            pipeline_parallel_size=1, data_parallel_size=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=256, scheduler_cls=ngram._SCHEDULER_PATH),
        cache_config=SimpleNamespace(cache_dtype="fp8_e4m3", calculate_kv_scales=False),
        speculative_config=SimpleNamespace(
            method="ngram_gpu", num_speculative_tokens=1,
            prompt_lookup_min=2, prompt_lookup_max=5,
            rejection_sample_method="standard", enable_adaptive_verification=False,
            target_model_config=model,
        ),
        attention_config=SimpleNamespace(backend=SimpleNamespace(name="FLASH_ATTN")),
    )
    if unsupported == "nested":
        cfg.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3_vl_text"),
            dtype=model.dtype, max_model_len=model.max_model_len,
        )
    elif unsupported == "binary":
        monkeypatch.setenv("HCU_VLLM_QWEN3_VL_E4M3_64BIT_PA_BINARY", "0" * 64)
    elif unsupported == "native_lookahead":
        monkeypatch.delenv("HCU_VLLM_QWEN3_VL_NATIVE_LOOKAHEAD")
    elif unsupported == "padding":
        monkeypatch.setenv("HCU_VLLM_QWEN3_VL_PADDED_DECODE", "1")
    elif unsupported == "scales":
        cfg.cache_config.calculate_kv_scales = True
    elif unsupported == "rejection":
        cfg.speculative_config.rejection_sample_method = "synthetic"
    elif unsupported == "core":
        monkeypatch.setattr(ngram, "__version__", "other")
    elif unsupported in ("gfx946", "gfx946_bad_page"):
        monkeypatch.setenv("HCU_VLLM_QWEN3_VL_GFX946", "1")
        monkeypatch.setenv("HCU_VLLM_QWEN3_VL_PADDED_DECODE", "1")
        monkeypatch.delenv("HCU_VLLM_QWEN3_VL_E4M3_64BIT_PA_BINARY")
        monkeypatch.setattr(ngram, "__version__", "0.28.1+das.b95ba2d.dtk2704")
        cfg.cache_config.block_size = 128 if unsupported == "gfx946" else 64
        cfg.speculative_config.num_speculative_tokens = 3
    assert ngram.requested(cfg) is (unsupported in (None, "nested", "gfx946"))
