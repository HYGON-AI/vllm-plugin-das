# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the bounded HY4 H16 paged scorer."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch


@pytest.fixture
def api():
    path = (Path(__file__).parents[2] / "adapter_extension/src/hcu_vllm_das"
            / "models/hy_v4_flash/paged_mqa_deepgemm.py")
    spec = importlib.util.spec_from_file_location("_hy4_mqa.paged_mqa_deepgemm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("mode,rows,width,expected", [
    ("FULL", 6, 16896, False),
    ("FULL", 8, 16896, False),
    ("FULL", 12, 16896, True),
    ("FULL", 768, 16896, True),
    ("FULL", 769, 16896, False),
    ("FULL", 384, 2048, True),
    ("FULL", 8192, 2048, False),
    ("NONE", 8192, 2048, True),
    ("PIECEWISE", 8192, 2048, True),
    ("NONE", 8192, 4096, False),
    ("NONE", 256, 16896, True),
    ("NONE", 6, 16896, False),
    ("NONE", 12, 16896, True),
    ("NONE", 8192, 2112, True),
    ("PIECEWISE", 12, 2112, False),
    ("PIECEWISE", 18, 2112, True),
    ("PIECEWISE", 96, 2176, True),
    ("PIECEWISE", 768, 2304, True),
    ("PIECEWISE", 768, 2305, False),
    ("NONE", 8192, 2113, False),
])
@pytest.mark.parametrize("page_stride", [1385472, 503808])
def test_dispatch(api, mode, rows, width, expected, page_stride):
    device = NS(type="cuda")
    cache = NS(ndim=3, shape=(9136, 64, 132), dtype=torch.uint8, device=device,
               stride=lambda: (page_stride, 132, 1), storage_offset=lambda: 41984)
    table = NS(ndim=2, shape=(128, 264), dtype=torch.int32, device=device)

    def allowed(scorer=object(), limit=8192):
        return api.use_deepgemm_scorer(
            scorer, getattr(api.CUDAGraphMode, mode), cache, table, rows, width, limit
        )

    assert allowed() is expected
    assert not allowed(None)
    assert not allowed(limit=rows - 1)
    table.shape = (128, width // 64 - 1)
    assert not allowed()
    table.shape = (128, 264)
    cache.stride = lambda: (8448, 132, 1)
    assert not allowed()


@pytest.mark.parametrize("legacy", [False, True])
def test_optional_provider_and_overrides(api, monkeypatch, legacy):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    config = NS(cache_config=NS(cache_dtype="fp8_ds_mla"),
                parallel_config=NS(tensor_parallel_size=4),
                attention_config=NS(hisparse_config={}))
    props = NS(gcnArchName="gfx936:sramecc+", multi_processor_count=80)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    ops = {}
    for name in ("hcu_adapter.infra", "hcu_adapter._base", "deepgemm", "deepgemm.version"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    owner = "hcu_adapter.infra.hcu_config"
    if legacy:
        monkeypatch.setitem(sys.modules, "hcu_adapter.infra", None)
        owner = "hcu_adapter.hcu_config"
    monkeypatch.setitem(sys.modules, owner, NS(load=lambda: {"ops": ops}))
    sentinel = type("Missing", (), {"__call__": lambda self: None})
    sys.modules["hcu_adapter._base"].Missing = sentinel
    version = sys.modules["deepgemm.version"]
    version.version = "2.1.0"
    dg = sys.modules["deepgemm"]

    def resolve():
        return api.resolve_deepgemm_scorer(config, 16, 4, 511)

    assert resolve() is None
    dg.paged_mqa_logits = sentinel()
    assert resolve() is None
    dg.paged_mqa_logits = ModuleType("deepgemm.paged_mqa_logits")
    calls = []
    dg.fp8_fp4_paged_mqa_logits = lambda *args: calls.append(args) or "prefix"
    scorer = resolve()
    lens = torch.tensor([7, 5], dtype=torch.int32)
    assert scorer("q", "kv", "w", lens, "table", 64, clean_logits=False) == "prefix"
    args, = calls
    assert args[:3] == (("q", None), "kv", "w")
    assert args[3].shape == (2, 1) and args[3].data_ptr() == lens.data_ptr()
    assert args[4:] == ("table", None, 64)
    with pytest.raises(ValueError, match="causal prefix"):
        scorer("q", "kv", "w", lens, "table", 64, clean_logits=True)
    assert len(calls) == 1
    dg.fp8_fp4_paged_mqa_logits = sentinel()
    assert resolve() is None
    dg.paged_mqa_logits = lambda: None
    assert resolve() is dg.paged_mqa_logits
    for value in ("0", "false", "NO", " off "):
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", value)
        assert resolve() is None
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert resolve() is dg.paged_mqa_logits
    for backend in ("emu", "triton", "aiter"):
        ops["vllm_paged_mqa_logits"] = backend
        assert resolve() is None
    ops.clear()
    version.version = "2.0.0"
    assert resolve() is None
    version.version = "2.1.0"
    props.gcnArchName = "gfx938"
    assert resolve() is None
    props.gcnArchName = "gfx936"
    config.attention_config.hisparse_config = None
    assert resolve() is None


def test_padding_and_prefix_contract(api, monkeypatch):
    bounds = torch.tensor([0, 3], dtype=torch.int32)
    lengths = bounds.clamp_min(1)[:, None]
    table = torch.tensor([[-1, -1], [7, 9]], dtype=torch.int32)
    q = torch.empty(2, 1, 16, 128)
    weights = torch.empty(2, 16)
    cache = torch.empty(10, 64, 132, dtype=torch.uint8)

    def score(query, kv, w, lens, pages, width, clean_logits):
        assert not clean_logits
        assert lens.tolist() == [1, 3]
        assert pages.tolist() == [[0], [7]]
        assert query.shape == q.shape and w.shape == weights.shape
        assert kv.shape == (10, 64, 1, 132)
        return torch.full((2, width), float("nan"))

    def select(logits, upper, budget):
        assert upper is bounds and budget == 511
        return logits.shape

    name = "_hy4_mqa.indexpool_ops"
    monkeypatch.setitem(sys.modules, name, NS(select_groups=select))
    args = q, cache, weights, lengths, table, 64, bounds
    assert api.select_deepgemm_groups(score, *args) == (2, 64)
    assert table.tolist() == [[-1, -1], [7, 9]]

    def fail(*args, **kwargs):
        raise RuntimeError("launch failure")

    with pytest.raises(RuntimeError, match="launch failure"):
        api.select_deepgemm_groups(fail, *args)
