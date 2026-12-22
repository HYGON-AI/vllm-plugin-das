# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import sys
from types import ModuleType

import pytest
import torch
from hcu_vllm_das import qwen3_vl_tie_embeddings as guard


_SWITCH = "VLLM_HCU_VISION_POS_EMBED_REUSE"
_MASTER = "VLLM_HCU_USE_CUSTOM_OPS"
A, B = (1, 2, 4), (2, 2, 4)


@pytest.fixture
def vision(monkeypatch):
    monkeypatch.delenv(_MASTER, raising=False)
    monkeypatch.setenv(_SWITCH, "1")

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pos_embed = torch.nn.Embedding(3, 4)
            self.calls = []

        def fast_pos_embed_interpolate(self, grid_thw):
            self.calls.append(grid_thw)
            weight = self.pos_embed.weight
            return torch.cat(
                [
                    (weight[0] * t + weight[1] * h + weight[2] * w).expand(t * h * w, -1)
                    for t, h, w in grid_thw
                ]
            )

    class Backbone:
        def __init__(self, *, vllm_config, prefix=""):
            pass

    module = ModuleType(guard.DENSE_MODULE)
    module.Qwen3LLMForCausalLM = Backbone
    module.Qwen3_VisionTransformer = Vision
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(guard, "_publication", {})
    monkeypatch.setattr(guard, "_finder", None)
    monkeypatch.delitem(sys.modules, guard.MOE_MODULE, raising=False)
    monkeypatch.setitem(sys.modules, guard.DENSE_MODULE, module)
    return module, Vision().eval()


@pytest.mark.parametrize("master, child", [(None, None), ("1", "0"), ("0", "1")])
def test_disabled_keeps_original(monkeypatch, vision, master, child):
    module, model = vision
    if master is not None:
        monkeypatch.setenv(_MASTER, master)
    if child is None:
        monkeypatch.delenv(_SWITCH)
    else:
        monkeypatch.setenv(_SWITCH, child)
    original = type(model).fast_pos_embed_interpolate
    guard.install()
    assert type(model).fast_pos_embed_interpolate is original


@pytest.mark.parametrize("kind", ["keyword_only", "invalid", "cycle"])
def test_unknown_signature_keeps_original(vision, kind):
    module, model = vision

    def changed(self, *, grid_thw):
        return grid_thw

    if kind == "invalid":
        changed.__signature__ = object()
    elif kind == "cycle":
        changed.__wrapped__ = changed
    module.Qwen3_VisionTransformer.fast_pos_embed_interpolate = changed
    guard.install()
    guard.check_health()
    assert type(model).fast_pos_embed_interpolate is changed


@torch.inference_mode()
def test_reuse_is_ordered_and_local_to_one_call(vision):
    module, model = vision
    original = model.fast_pos_embed_interpolate
    guard.install()
    wrapper = type(model).fast_pos_embed_interpolate
    guard.install()
    guard.check_health()
    assert type(model).fast_pos_embed_interpolate is wrapper
    for grids in ([A, list(B), A, B], [B] * 4, [A, A, (1, 4, 2), (1, 4, 2)]):
        expected = original(grids)
        actual = model.fast_pos_embed_interpolate(grid_thw=grids)
        assert model.calls[-1] == list(dict.fromkeys(map(tuple, grids)))
        assert torch.equal(actual, expected)
        assert actual.is_contiguous()
        model.pos_embed.weight.add_(1)


@pytest.mark.parametrize(
    "case",
    [
        "short", "unique", "sparse", "tensor", "scalar", "training",
        "grad", "compile", "capture", "other_device", "master_off", "feature_off",
    ],
)
def test_bypass(monkeypatch, vision, case):
    module, model = vision
    guard.install()
    grids = [A] * 4
    if case == "short":
        grids = [A, A]
    elif case == "unique":
        grids = [A, B, (1, 4, 2), (1, 4, 4)]
    elif case == "sparse":
        grids = [A, A, A, (16, 2, 4)]
    elif case == "tensor":
        grids = torch.tensor(grids)
    elif case == "scalar":
        grids = [(torch.tensor(1), 2, 4), A, A, A]
    elif case == "training":
        model.train()
    elif case == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif case in ("master_off", "feature_off"):
        monkeypatch.setenv(_MASTER if case == "master_off" else _SWITCH, "0")

    if case in ("capture", "other_device", "unique", "sparse", "scalar", "tensor"):
        # Simulate a CUDA weight without requiring an accelerator in CI.
        monkeypatch.setattr(torch.nn.Parameter, "is_cuda", True)
        monkeypatch.setattr(torch.nn.Parameter, "device", torch.device("cuda:1"))

        def current_device():
            assert case in ("capture", "other_device")
            return 1 if case == "capture" else 0

        def capturing():
            assert case == "capture", "unexpected stream query"
            return True

        monkeypatch.setattr(torch.cuda, "current_device", current_device)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capturing)

    with torch.set_grad_enabled(case == "grad"):
        result = model.fast_pos_embed_interpolate(grids)
    assert model.calls[-1] is grids
    if case == "grad":
        result.sum().backward()
        assert model.pos_embed.weight.grad is not None
    if case in ("master_off", "feature_off"):
        monkeypatch.setenv(_MASTER, "1")
        monkeypatch.setenv(_SWITCH, "1")
        with torch.inference_mode():
            assert torch.equal(model.fast_pos_embed_interpolate(grids), result)
        assert model.calls[-1] == [A]
