# SPDX-License-Identifier: Apache-2.0
"""Step5 DSA caches must track reloads without changing captured addresses."""

from __future__ import annotations

import ast
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_hcu.runtime_compat.step5_dsa_reload import refresh_step5_dsa_caches


@pytest.fixture
def attention(monkeypatch):
    from vllm_hcu.model_executor.layers import step4_dsa as dsa
    from vllm_hcu.models.step5_text import Step5Attention

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(dsa, "_MERGED_PROJ", True)

    def make():
        # Avoid creating the attention backend or a TP group. Build the real
        # indexer on CPU with identical layer names for target and draft.
        owner = object.__new__(Step5Attention)
        torch.nn.Module.__init__(owner)
        owner.attn = SimpleNamespace(layer_name="test.step5.dsa")
        owner.indexer = dsa.Step4Indexer(
            owner,
            geometry=dsa.Step4DSAGeometry(),
            state=SimpleNamespace(num_kv_groups=0, register_layer=lambda slot: None),
            dsa_slot=0,
            num_kv_groups=1,
            hidden_size=8,
            tp_rank=0,
            tp_size=4,
            rms_norm_eps=1e-6,
            rope_theta=1e4,
            rope_scaling=None,
            max_position=16,
            params_dtype=torch.bfloat16,
            num_attention_heads=64,
        )
        _write(owner, 1)
        return owner

    return make


@torch.inference_mode()
def _write(model, value):
    for param in model.parameters():
        param.data.fill_(value)


@torch.inference_mode()
def _capture(model):
    indexer = model.indexer
    casts = indexer._cast_params(torch.bfloat16)
    merged = indexer._merged_projection(torch.bfloat16)
    return (*casts, merged) if merged is not None else casts


def _check(model, captured, value):
    # Inspect the original views before another eager call could repair them.
    for view in captured:
        assert torch.all(view == value)
    assert [t.data_ptr() for t in _capture(model)] == [t.data_ptr() for t in captured]


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("rebind", [False, True])
def test_refresh_captured_projection_and_norm(monkeypatch, attention, merged, rebind):
    from vllm_hcu.model_executor.layers import step4_dsa as dsa

    monkeypatch.setattr(dsa, "_MERGED_PROJ", merged)
    model = attention()
    refresh_step5_dsa_caches(model)
    assert not hasattr(model.indexer, "_merged_w")
    assert not hasattr(model.indexer, "_param_cache")
    captured = _capture(model)
    assert len(captured) == (5 if merged else 4)
    for value in (2, 3):
        if rebind:
            for param in model.parameters():
                param.data = torch.full_like(param, value)
        else:
            _write(model, value)
        refresh_step5_dsa_caches(model)
        _check(model, captured, value)


@pytest.mark.parametrize("draft", [False, True])
def test_transfer_refreshes_only_selected_model(monkeypatch, attention, draft):
    from vllm.v1.worker.gpu_worker import Worker
    from vllm_hcu.v1.worker import HcuGPUWorker

    target, proposal = attention(), attention()
    selected = proposal if draft else target
    captured = [_capture(target), _capture(proposal)]

    def finish(worker):
        # Dirty both sources to catch an accidental process-global refresh.
        _write(selected, 2)
        other = target if draft else proposal
        other.sparse_indexer_w.weight.data.fill_(2)

    monkeypatch.setattr(Worker, "finish_weight_update", finish)
    worker = object.__new__(HcuGPUWorker)
    worker.model_runner = SimpleNamespace(
        model=target, get_draft_model=lambda: proposal
    )
    worker._weight_update_is_draft = draft
    worker.finish_weight_update()
    for model, views in zip((target, proposal), captured):
        _check(model, views, 2 if model is selected else 1)


def test_unrelated_model_and_foreign_owner_are_ignored(attention):
    owner = attention()
    captured = _capture(owner)
    _write(owner, 2)
    fake = torch.nn.Module()
    fake.indexer = owner.indexer
    foreign = attention()
    foreign.indexer = owner.indexer
    refresh_step5_dsa_caches(fake)
    refresh_step5_dsa_caches(foreign)
    # Q/K/Z are parameter aliases and already reflect the update. The cached
    # norm and rounded W copies are owned exclusively by the original model.
    assert all(torch.all(t == 1) for t in captured[:4])
    assert torch.all(captured[4][-1] == 1)


@pytest.mark.parametrize("runner_kind", ["v1", "v2"])
def test_runner_reload_updates_before_return(monkeypatch, attention, runner_kind):
    model = attention()
    captured = _capture(model)
    if runner_kind == "v1":
        # The retained V1 runner imports optional GPU dependencies. Load just
        # the real kernel-format reload method for this CPU contract.
        path = Path(__file__).parents[2] / "vllm_hcu/v1/hcu_model_runner.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "GPUModelRunner"
        )
        tree.body = [
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "reload_weights"
        ]
        scope = dict(time=time, logger=Mock())
        exec(compile(tree, str(path), "exec"), scope)
        runner = SimpleNamespace(
            get_model=lambda: model, model_config=SimpleNamespace(quantization=None)
        )
        weights = [
            (name, torch.full_like(t, 2)) for name, t in model.named_parameters()
        ]
        with torch.inference_mode():
            scope["reload_weights"](
                runner, weights_iterator=iter(weights), is_checkpoint_format=False
            )
    else:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        from vllm_hcu.v1.hcu_model_runner_v2 import HcuGPUModelRunnerV2

        monkeypatch.setattr(
            GPUModelRunner, "reload_weights", lambda self: _write(model, 2)
        )
        runner = object.__new__(HcuGPUModelRunnerV2)
        runner.model = model
        runner.reload_weights()
    _check(model, captured, 2)
