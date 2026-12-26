# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture(scope="module")
def paged():
    path = Path(__file__).resolve().parents[2] / "vllm_hcu/model_executor/layers/step5_paged_kv.py"
    spec = importlib.util.spec_from_file_location(
        "vllm_hcu.model_executor.layers.step5_paged_kv_tested", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("padding", [0, 32])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_paged_write_and_flat_read_preserve_heads_blocks_and_padding(paged, heads, padding, dtype):
    blocks, page, dim = 5, 8, 4
    stride = heads * page * 2 * dim + padding
    raw = torch.zeros((blocks * stride,), dtype=torch.bfloat16).to(dtype)
    cache = torch.as_strided(raw, (blocks, heads, page, 2 * dim),
                             (stride, page * 2 * dim, 2 * dim, 1))
    slots = torch.tensor([2 * page + 3, page + 2, -1])
    keys = torch.arange(3 * heads * dim).reshape(3, heads, dim).to(torch.bfloat16) / 4
    values = -keys
    k, v = paged.write_paged_kv_and_get_flat(cache, keys, values, slots)
    expected_k = cache[..., :dim].transpose(1, 2).contiguous().view(blocks * page, heads, dim)
    expected_v = cache[..., dim:].transpose(1, 2).contiguous().view(blocks * page, heads, dim)
    assert torch.equal(k.view(torch.uint8), expected_k.view(torch.uint8))
    assert torch.equal(v.view(torch.uint8), expected_v.view(torch.uint8))
    for row, slot in enumerate(slots[:2].tolist()):
        assert torch.equal(k[slot].view(torch.uint8), keys[row].to(dtype).view(torch.uint8))
        assert torch.equal(v[slot].view(torch.uint8), values[row].to(dtype).view(torch.uint8))
    assert (cache[0].float() == 0).all()
    for block in range(blocks):
        assert (raw[block * stride + heads * page * 2 * dim:(block + 1) * stride].float() == 0).all()


@pytest.mark.parametrize("master,child,optimized", [
    ("0", "1", False), ("false", "1", False), ("1", "0", False), ("1", "1", True),
])
def test_group_major_copy_obeys_custom_op_master(
    paged, monkeypatch, master, child, optimized,
):
    # CPU storage with the CUDA dispatch predicate enabled. No HIP or Triton
    # provider is needed to exercise both paths of the actual bridge.
    class SimulatedDeviceTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setenv("HCU_STEP5_EP8_SPARSE_GROUP_MAJOR", child)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=1))
    logger = ModuleType("vllm.logger")
    logger.init_logger = Mock()
    monkeypatch.setitem(sys.modules, logger.__name__, logger)
    provider = ModuleType(f"{paged.__package__}.ep8_sparse_group_major")
    provider.copy = Mock(return_value=object())
    monkeypatch.setitem(sys.modules, provider.__name__, provider if optimized else None)
    cache = torch.zeros((2, 4, 8, 384), dtype=torch.uint8).as_subclass(SimulatedDeviceTensor)
    md = SimpleNamespace(num_prefills=1, num_decodes=0, seq_lens_cpu=torch.tensor([8]),
                         block_table_np=[[1]])
    key = torch.ones((1, 4, 192), dtype=torch.bfloat16)
    result = paged.write_paged_kv_and_get_flat(cache, key, -key, torch.tensor([11]), metadata=md)
    if optimized:
        provider.copy.assert_called_once()
        assert result is provider.copy.return_value
    else:
        k, v = result
        assert torch.equal(k[11].float(), key[0].float())
        assert torch.equal(v[11].float(), -key[0].float())


def test_only_referenced_physical_pages_are_materialized(paged):
    cache = torch.zeros((7, 4, 8, 8), dtype=torch.bfloat16)
    cache[5].fill_(3)
    cache[2].fill_(4)
    md = SimpleNamespace(seq_lens_cpu=torch.tensor([11]), block_table_np=[[5, 2, 6]],
                         num_decodes=0, num_prefills=1)
    k, v = paged.write_paged_kv_and_get_flat(cache, torch.zeros((0, 4, 4)),
                                           torch.zeros((0, 4, 4)), torch.empty(0, dtype=torch.long), metadata=md)
    assert md._step5_flat_read_blocks[1].tolist() == [2, 5]
    assert (k[5 * 8:(5 + 1) * 8] == 3).all()
    assert (v[2 * 8:(2 + 1) * 8] == 4).all()


@pytest.mark.parametrize("dbo_threshold", [0, 8192])
def test_interleaved_microbatch_metadata_reads_its_own_pages(paged, monkeypatch, dbo_threshold):
    monkeypatch.setenv("HCU_DBO_MIN_TOKENS", str(dbo_threshold))
    cache = torch.zeros((7, 4, 8, 8), dtype=torch.bfloat16)
    empty = torch.empty((0, 4, 4))
    slots = torch.empty(0, dtype=torch.long)
    batches = [
        SimpleNamespace(seq_lens_cpu=torch.tensor([9]), block_table_np=[[5, 2]],
                        num_decodes=0, num_prefills=1),
        SimpleNamespace(seq_lens_cpu=torch.tensor([9]), block_table_np=[[1, 4]],
                        num_decodes=0, num_prefills=1),
    ]
    # Alternate microbatches across layers, as the eager HCU DBO runner does.
    for layer in range(2):
        for batch, pages in zip(batches, [[2, 5], [1, 4]]):
            cache.fill_(layer + 1)
            cache[pages] = layer + 8
            k, v = paged.write_paged_kv_and_get_flat(cache, empty, empty, slots, metadata=batch)
            assert batch._step5_flat_read_blocks[1].tolist() == pages
            for page in pages:
                expected = cache[page].transpose(0, 1)
                assert torch.equal(k[page * 8:(page + 1) * 8], expected[..., :4])
                assert torch.equal(v[page * 8:(page + 1) * 8], expected[..., 4:])


def test_quantization_scales_and_saturation_are_preserved(paged):
    cache = torch.zeros((3, 4, 8, 8), dtype=torch.uint8)
    keys = torch.full((1, 4, 4), 500, dtype=torch.bfloat16)
    values = torch.full_like(keys, -500)
    k, v = paged.write_paged_kv_and_get_flat(cache, keys, values, torch.tensor([17]), 0.5, 2.0)
    assert (k[17].float() == 448).all()
    assert torch.equal(v[17].view(torch.uint8), torch.full((4, 4), -250).to(torch.float8_e4m3fn).view(torch.uint8))


@pytest.mark.parametrize("heads", [1, 4])
def test_gpu_fp8_paged_storage_matches_reference(paged, heads):
    if not torch.cuda.is_available():
        pytest.skip("GPU is required")
    blocks, page, dim = 5, 64, 192
    stride = heads * page * 2 * dim + 256
    storage = torch.zeros((128 + blocks * stride,), device="cuda", dtype=torch.uint8)
    cache = torch.as_strided(storage, (blocks, heads, page, 2 * dim),
                             (stride, page * 2 * dim, 2 * dim, 1), 128)
    key = torch.randn((7, heads, dim), device="cuda", dtype=torch.bfloat16) * 2
    value = torch.randn_like(key)
    slots = torch.tensor([3, 127, 128, 257, -1, 20, 203], device="cuda")
    k, v = paged.write_paged_kv_and_get_flat(cache, key, value, slots)
    for row, slot in enumerate(slots.cpu().tolist()):
        if slot < 0:
            continue
        assert torch.equal(k[slot].view(torch.uint8), key[row].to(torch.float8_e4m3fn).view(torch.uint8))
        assert torch.equal(v[slot].view(torch.uint8), value[row].to(torch.float8_e4m3fn).view(torch.uint8))
    logical = cache.view(torch.float8_e4m3fn)
    expected = logical[..., :dim].transpose(1, 2).contiguous().view(blocks * page, heads, dim)
    assert torch.equal(k.view(torch.uint8), expected.view(torch.uint8))


def test_paged_workspace_follows_runner_and_surviving_views(paged):
    import gc
    import weakref

    def read(cache):
        md = SimpleNamespace(seq_lens_cpu=torch.tensor([1]), block_table_np=[[0]])
        x = torch.ones((1, 4, 192))
        return paged.write_paged_kv_and_get_flat(cache, x, x, torch.tensor([0]), metadata=md)

    def bind(n):
        runner = SimpleNamespace(kv_caches=[torch.zeros((n, 4, 64, 384), dtype=torch.uint8)])
        paged.bind_workspace(runner)
        return runner

    other = bind(64)
    live, _ = read(other.kv_caches[0])
    for blocks in (64, 64, 128, 256):
        runner = bind(blocks)
        cache = runner.kv_caches[0]
        k, v = read(cache)
        assert k.data_ptr() != live.data_ptr()
        assert read(cache)[0].data_ptr() == k.data_ptr()
        ref = weakref.ref(k._base)
        paged.release_workspace(runner)
        assert k[0, 0, 0].float() == 1
        assert read(other.kv_caches[0])[0].data_ptr() == live.data_ptr()
        del k, v, runner
        gc.collect()
        assert ref() is None
    paged.release_workspace(other)


def test_rebinding_or_dropping_runner_does_not_pin_scratch(paged):
    import gc
    import weakref

    caches = [torch.zeros((4, 2, 8, 8)) for _ in range(2)]
    runner = SimpleNamespace(kv_caches=caches)
    paged.bind_workspace(runner)
    x = torch.ones((1, 2, 4))

    def read(cache):
        return paged.write_paged_kv_and_get_flat(cache, x, x, torch.tensor([0]))[0]

    k = read(caches[0])
    ref = weakref.ref(k._base)
    assert read(caches[1]).data_ptr() == k.data_ptr()
    del k
    assert ref() is not None
    paged.bind_workspace(runner)
    gc.collect()
    assert ref() is None
    ref = weakref.ref(read(caches[1])._base)
    assert ref() is not None
    del runner
    gc.collect()
    assert ref() is None
