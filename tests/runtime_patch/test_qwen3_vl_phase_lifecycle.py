# SPDX-License-Identifier: Apache-2.0
"""Regression tests for live phase projections and per-worker DTK tables."""

import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.v1.worker.gpu_worker import Worker

from vllm_hcu.gemm_tuning import launcher
from vllm_hcu.model_executor.layers import qwen3_vl_phase as phase
from vllm_hcu.v1 import worker as worker_module
from vllm_hcu.v1.worker import HcuGPUWorker


def _worker():
    worker = object.__new__(HcuGPUWorker)
    worker.vllm_config = NS(
        additional_config={"hcu": {"qwen3_vl_phase_gemm": True}},
        model_config=NS(
            hf_config=NS(model_type="qwen3_vl"),
            hf_text_config=NS(
                hidden_size=4096, intermediate_size=12288, num_hidden_layers=36
            ),
            dtype=torch.bfloat16,
            quantization=None,
        ),
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
        scheduler_config=NS(max_num_seqs=256),
        cache_config=NS(block_size=128),
        speculative_config=None,
        lora_config=None,
    )
    worker._weight_update_is_draft = False
    worker.device_config = NS(device_type="cuda")
    worker.parallel_config = NS(distributed_executor_backend="ray")
    worker.model_config = worker.vllm_config.model_config
    worker.cache_config = worker.vllm_config.cache_config
    worker.model_config.seed = 0
    worker.rank = worker.local_rank = 0
    worker.distributed_init_method = "test"
    worker.use_v2_model_runner = False
    return worker


@pytest.mark.parametrize("entry", ["reload_weights", "finish_weight_update"])
@pytest.mark.parametrize("replace", [True, False])
def test_phase_update_uses_live_weight(monkeypatch, entry, replace):
    monkeypatch.setattr(phase, "TEXT_SHAPES", {(16, 8)})
    worker = _worker()
    model = torch.nn.ModuleList(
        torch.nn.Linear(8, n, bias=False, dtype=torch.bfloat16) for n in (16, 12)
    )
    worker.model_runner = NS(model=model)

    @torch.no_grad()
    def update(self):
        for layer in model:
            if replace:
                layer.weight = torch.nn.Parameter(torch.full_like(layer.weight, 2))
            else:
                layer.weight.fill_(2)

    monkeypatch.setattr(Worker, entry, update)
    getattr(worker, entry)()
    for layer in model:
        for m in (1, 256, 257):
            x = torch.ones(m, 8, dtype=torch.bfloat16)
            torch.testing.assert_close(phase.project(x, layer.weight), layer(x))


@pytest.fixture
def tables(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "0")
    monkeypatch.setenv("VLLM_USE_NN", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.delenv(launcher.LIBPATH, raising=False)
    monkeypatch.delenv(launcher.PROFILE, raising=False)
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "compatible_files", lambda root: True)
    monkeypatch.setattr(launcher, "compile_profile", lambda *args: {})
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: NS(gcnArchName="gfx946", multi_processor_count=96),
    )
    monkeypatch.setattr(Worker, "shutdown", lambda self: None)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda _: None)
    monkeypatch.setattr(
        worker_module,
        "current_platform",
        NS(check_if_supports_dtype=lambda _: None, dist_backend="test"),
    )


@pytest.mark.usefixtures("tables")
def test_worker_shutdown_allows_next_engine_in_process(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(worker_module, "MemorySnapshot", lambda **kwargs: NS())
    monkeypatch.setattr(worker_module, "request_memory", lambda *args: 0)
    for name in (
        "init_worker_distributed_environment",
        "set_random_seed",
        "_init_hcu_workspace_manager",
        "_create_model_runner",
        "report_usage_stats",
    ):
        monkeypatch.setattr(worker_module, name, lambda *args, **kwargs: None)
    for _ in range(2):
        worker = _worker()
        worker.init_device()
        path = Path(os.environ[launcher.LIBPATH])
        assert path.is_dir()
        worker.shutdown()
        assert os.getenv(launcher.LIBPATH) is None
        assert not path.exists()


@pytest.mark.usefixtures("tables")
def test_shutdown_preserves_external_override(monkeypatch):
    worker = _worker()
    worker._phase_cleanup = launcher.prepare_qwen3_vl(
        worker.vllm_config, 0, owner=worker
    )
    path = Path(os.environ[launcher.LIBPATH])
    monkeypatch.setenv(launcher.LIBPATH, "external")

    def fail(self):
        raise RuntimeError("shutdown error")

    monkeypatch.setattr(Worker, "shutdown", fail)
    with pytest.raises(RuntimeError, match="shutdown error"):
        worker.shutdown()
    assert os.environ[launcher.LIBPATH] == "external"
    assert not path.exists()


@pytest.mark.usefixtures("tables")
def test_phase_init_failure_releases_tables(monkeypatch):
    worker = _worker()
    paths = []

    def fail(*args):
        paths.append(Path(os.environ[launcher.LIBPATH]))
        raise RuntimeError("distributed init failed")

    monkeypatch.setattr(worker_module, "init_worker_distributed_environment", fail)
    with pytest.raises(RuntimeError, match="distributed init failed"):
        worker.init_device()
    assert os.getenv(launcher.LIBPATH) is None
    assert len(paths) == 1 and not paths[0].exists()


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize(
    "stage",
    [
        "load_model",
        "determine_available_memory",
        "initialize_from_config",
        "compile_or_warm_up_model",
    ],
)
def test_phase_late_startup_failure_releases_tables(monkeypatch, stage):
    worker = _worker()
    worker._phase_cleanup = launcher.prepare_qwen3_vl(
        worker.vllm_config, 0, owner=worker
    )
    path = Path(os.environ[launcher.LIBPATH])

    args = (object(),) if stage == "initialize_from_config" else ()
    error = torch.OutOfMemoryError(stage)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(Worker, stage, fail)
    with pytest.raises(torch.OutOfMemoryError) as caught:
        getattr(worker, stage)(*args)
    assert caught.value is error
    assert worker._phase_cleanup is None
    assert os.getenv(launcher.LIBPATH) is None
    assert not path.exists()

    # Keep the failed worker alive. A retry must not depend on its finalizer.
    retry = _worker()
    retry._phase_cleanup = launcher.prepare_qwen3_vl(retry.vllm_config, 0, owner=retry)
    try:
        worker.shutdown()
        assert Path(os.environ[launcher.LIBPATH]).is_dir()
        config = object()
        monkeypatch.setattr(Worker, "determine_available_memory", lambda self: 1234)
        seen = []
        monkeypatch.setattr(
            Worker, "initialize_from_config", lambda self, cfg: seen.append(cfg)
        )
        assert retry.determine_available_memory() == 1234
        retry.initialize_from_config(config)
        assert seen == [config]
        assert Path(os.environ[launcher.LIBPATH]).is_dir()
    finally:
        retry.shutdown()
    assert os.getenv(launcher.LIBPATH) is None


@pytest.mark.parametrize("shape", sorted(phase.VISION_SHAPES))
@torch.inference_mode()
def test_phase_vision_bias_before_bf16_rounding(monkeypatch, shape):
    from vllm_hcu.model_executor.layers import linear

    monkeypatch.setattr(linear.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(linear.henvs, "VLLM_USE_NN", False)
    monkeypatch.setattr(
        phase, "eligible", lambda w: tuple(w.shape) in phase.VISION_SHAPES
    )
    method = object.__new__(linear.UnquantizedLinearMethod)
    method._phase_gemm = True
    n, k = shape
    layer = NS(weight=torch.ones(n, k, dtype=torch.bfloat16))
    x = torch.zeros(2, 3, 2 * k, dtype=torch.bfloat16)[..., ::2]
    x[..., 0] = 1
    x[..., 1] = 2**-9
    bias = torch.full((n,), -1, dtype=x.dtype)
    # The dot product rounds to 1 in BF16, losing the entire residual.
    expected = torch.full((2, 3, n), 2**-9, dtype=x.dtype)
    actual = method.apply(layer, x, bias)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
