"""Independent page-byte and score checks for the long-prefill AITER path."""

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def load_module():
    path = (Path(__file__).parents[2] / 'adapter_extension/src/hcu_vllm_das'
            / 'models/hy_v4_flash/long_prefill_mqa_aiter.py')
    spec = importlib.util.spec_from_file_location('flash_prefill_mqa_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('mode,rows,width,requests,pitch,expected', [
    ('NONE', 2048, 4096, 1, 8448, True),
    ('NONE', 8192, 16448, 8, 1385472, True),
    ('FULL', 8192, 16384, 4, 1385472, False),
    ('PIECEWISE', 8192, 16384, 4, 1385472, True),
    ('NONE', 8192, 16384, 8, 2015232, True),
    ('PIECEWISE', 8192, 16960, 8, 2015232, True),
    ('NONE', 2047, 16384, 4, 1385472, False),
    ('NONE', 8193, 16384, 4, 1385472, False),
    ('NONE', 8192, 4095, 4, 1385472, False),
    ('NONE', 8192, 16961, 4, 1385472, False),
    ('NONE', 8192, 16384, 9, 1385472, False),
    ('NONE', 8192, 16384, 4, 8448 + 16, False),
])
def test_admission(monkeypatch, mode, rows, width, requests, pitch, expected):
    module = load_module()
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    device = SimpleNamespace(type='cuda')
    cache = SimpleNamespace(device=device, dtype=torch.uint8, ndim=3,
                            shape=(1024, 64, 132), stride=lambda: (pitch, 132, 1),
                            storage_offset=lambda: 4096)
    table = SimpleNamespace(device=device, dtype=torch.int32, ndim=2,
                            shape=(requests, 266))
    assert module.use_aiter_prefill_scorer(
        object(), getattr(module.CUDAGraphMode, mode), cache, table, rows, width) is expected
    assert not module.use_aiter_prefill_scorer(
        None, getattr(module.CUDAGraphMode, mode), cache, table, rows, width)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    assert not module.use_aiter_prefill_scorer(
        object(), getattr(module.CUDAGraphMode, mode), cache, table, rows, width)


@pytest.fixture
def native():
    if not torch.cuda.is_available():
        pytest.skip('requires a live HCU')
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.gcnArchName.split(':')[0], props.multi_processor_count) != ('gfx936', 80):
        pytest.skip('qualified on gfx936 / 80 CU')
    module = load_module()
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=4, data_parallel_size=1,
            pipeline_parallel_size=1, prefill_context_parallel_size=1,
            decode_context_parallel_size=1, enable_expert_parallel=False),
        cache_config=SimpleNamespace(cache_dtype='fp8_ds_mla'),
        attention_config=SimpleNamespace(hisparse_config=None))
    scorer = module.resolve_aiter_prefill_scorer(config, 16, 4)
    assert callable(scorer)
    return module, scorer


@pytest.mark.parametrize('pitch,requests,width,offset,rows,padded_columns', [
    (8448, 1, 4096, 0, 2048, 0), (8448, 4, 16384, 0, 2048, 0),
    (1385472, 1, 4096, 16, 2048, 0), (1385472, 4, 4096, 16, 2048, 0),
    (1385472, 8, 16384, 16, 2048, 0),
    (1385472, 1, 15360, 16, 8192, 0),
    (1385472, 4, 16384, 16, 2048, 4),
    (2015232, 1, 15360, 0, 8192, 0),
    (2015232, 8, 16384, 16, 2048, 4),
    (2015232, 8, 16960, 16, 2048, 4),
])
def test_page_compaction_and_changed_scores(
        native, pitch, requests, width, offset, rows, padded_columns):
    module, score = native
    torch.manual_seed(1204)
    columns = width // 64
    pages = requests * columns
    storage = torch.empty((pages * pitch + offset,), device='cuda', dtype=torch.uint8)
    cache = storage.as_strided((pages, 64, 132), (pitch, 132, 1), offset)
    raw = cache.as_strided((pages, 8448), (pitch, 1))
    keys = (torch.randn(pages, 64, 128, device='cuda') * .25).to(torch.float8_e4m3fn)
    scales = torch.pow(2.0, torch.randint(-2, 3, (pages, 64), device='cuda').float())
    raw[:, :8192].copy_(keys.view(torch.uint8).reshape(pages, 8192))
    raw[:, 8192:].copy_(scales.view(torch.uint8).reshape(pages, 256))
    request_table = torch.randperm(pages, device='cuda').reshape(requests, columns).int()
    if padded_columns:
        request_table[:, -padded_columns:] = -1
    owners = torch.arange(rows, device='cuda') % requests
    q = (torch.randn(rows, 1, 32, 128, device='cuda') * .25).to(torch.float8_e4m3fn)
    q.view(torch.uint8)[:, :, 16:].zero_()
    weights = torch.randn(rows, 32, device='cuda') * .05
    weights[:, 16:].zero_()
    lengths = (width - 257 + torch.arange(rows, device='cuda') % 258).int()
    if padded_columns:
        lengths = lengths.clamp_max(width - 64 * padded_columns)

    for iteration in range(2):
        if iteration:
            weights.neg_()
            live_columns = columns - padded_columns
            request_table[:, :live_columns].copy_(request_table[:, :live_columns].roll(1, 1))
            keys.view(torch.uint8).copy_((-keys.float()).to(keys.dtype).view(torch.uint8))
            raw[:, :8192].copy_(keys.view(torch.uint8).reshape(pages, 8192))
        packed, mapped = module.compact_prefill_pages(cache, request_table, width)
        assert packed.is_contiguous()
        original_rows, compact_rows = request_table[owners], mapped[owners].contiguous()
        actual = score(q, packed, weights, lengths, compact_rows, width, clean_logits=True)
        for row in (0, rows // 2, rows - 1):
            ids = original_rows[row].long()
            k = keys[ids].float().reshape(width, 128)
            scale = scales[ids].reshape(width)
            expected = ((q[row, 0].float() @ k.T) * scale[None]).relu()
            expected = (expected * weights[row, :, None]).sum(0)
            length = int(lengths[row])
            a, b = actual[row, :length], expected[:length]
            assert bool(torch.isfinite(a).all() & torch.isfinite(b).all())
            nrmse = float((a - b).square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12))
            assert math.isfinite(nrmse) and nrmse < 1e-5
            assert bool(torch.isneginf(actual[row, length:]).all())
        # The original pitched cache remains engine-owned and byte-identical.
        torch.testing.assert_close(raw[:, :8192], keys.view(torch.uint8).reshape(pages, 8192), rtol=0, atol=0)


@pytest.mark.parametrize('mode', ['NONE', 'PIECEWISE'])
def test_capture_retains_original_scorer(native, mode):
    module, scorer = native
    # The values need not be populated: capture must reject native scoring
    # based on stream state without reading cache contents or device lengths.
    cache = torch.empty((64, 64, 132), device='cuda', dtype=torch.uint8)
    table = torch.empty((1, 64), device='cuda', dtype=torch.int32)
    marker = torch.zeros(1, device='cuda')
    graph = torch.cuda.CUDAGraph()
    selected = []
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        selected.append(module.use_aiter_prefill_scorer(
            scorer, getattr(module.CUDAGraphMode, mode), cache, table, 2048, 4096))
        marker.add_(1)
    assert selected == [False]
    marker.zero_()
    graph.replay()
    graph.replay()
    torch.testing.assert_close(marker, torch.full_like(marker, 2))
