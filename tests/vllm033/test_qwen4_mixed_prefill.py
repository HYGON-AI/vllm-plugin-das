# SPDX-License-Identifier: Apache-2.0
"""Exercise Plugin admission using the installed Core CPU metadata path."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(params=[("fp8_e4m3", "gfx938"), ("fp8_e5m2", "gfx936")])
def qsa_layer(monkeypatch, request):
    monkeypatch.setenv("VLLM_HCU_QSA_PAD_G12", "1")
    cache_dtype, arch = request.param
    from hcu_vllm_das.attention import qwen4_qsa as provider
    from vllm.models.qwen4_exp.common import qsa_cache
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    # Run Core's real builder and CPU mapping, even when Triton imports.
    monkeypatch.setattr(
        qsa_cache, "build_qsa_metadata", qsa_cache._build_qsa_metadata_torch
    )
    attention = provider.qsa.Qwen4ExpQSAAttention
    implementation = provider.qsa.Qwen4ExpQSAFlashAttentionImpl
    for owner, name in (
        (attention, "get_kv_cache_spec"),
        (provider.QSAIndexer, "_fused_prepare"),
        (provider.QSAIndexer, "_select"),
        (implementation, "forward_qsa"),
        (implementation, "do_kv_cache_update"),
        (CudaGraphManager, "capture"),
        (GPUModelRunner, "gather_batch_req_state"),
    ):
        monkeypatch.setattr(owner, name, getattr(owner, name))

    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype, block_size=2144),
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_config=SimpleNamespace(),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3,
            parallel_drafting=False,
            enable_adaptive_verification=False,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096, max_num_seqs=8),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        num_speculative_tokens=3,
        use_v2_model_runner=True,
    )
    state = SimpleNamespace()
    used = []

    def reader(query, k, v, indices, table, requests, *, out, **options):
        used.append((query, k, v, indices, table, requests, out, options))
        out.copy_(query)

    def initialize(layer, *, vllm_config, **kwargs):
        torch.nn.Module.__init__(layer)
        cache_args = {
            "head_size": 128,
            "dtype": torch.bfloat16,
            "compress_ratio": 4,
            "cache_config": vllm_config.cache_config,
            "vllm_config": vllm_config,
        }
        layer.indexer = SimpleNamespace(
            raw_key_cache=qsa_cache.QSAKeyStateCache(prefix="target.raw", **cache_args),
            compressed_key_cache=qsa_cache.QSACompressedKeyCache(
                prefix="target.compressed", **cache_args
            ),
            _metadata=lambda: (state.side, None),
        )
        layer.impl = SimpleNamespace(
            head_size=256,
            alibi_slopes=None,
            sinks=None,
            sliding_window=(-1, -1),
        )
        layer._k_scale = torch.tensor(0.375)
        layer._v_scale = torch.tensor(1.25)

    monkeypatch.setattr(attention, "__init__", initialize)
    monkeypatch.setattr(provider, "_load_vendor_qsa", lambda: (None, reader))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(gcnArchName=arch),
    )
    provider.install()
    layer = attention(vllm_config=config, config=None, layer_id=3)
    assert layer.is_draft_layer is False
    return layer, config, state, used, implementation.forward_qsa


def make_group(layer, config):
    from vllm.v1.worker.utils import AttentionGroup

    raw = layer.indexer.raw_key_cache
    spec = raw.get_kv_cache_spec(config)
    group = AttentionGroup(raw.get_attn_backend(), [raw.prefix], spec, 0)
    group.create_metadata_builders(config, torch.device("cpu"))
    return group


def make_common(lengths, phases, contexts):
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridAttnMetadata

    n = sum(lengths)
    nreq = len(lengths)
    start = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    seqs = torch.tensor(contexts, dtype=torch.int32)
    hybrid = MambaHybridAttnMetadata(
        is_prefilling=torch.tensor(phases, dtype=torch.bool)
    )
    return CommonAttentionMetadata(
        query_start_loc=start.clone(),
        query_start_loc_cpu=start,
        seq_lens=seqs.clone(),
        seq_lens_cpu_upper_bound=seqs,
        num_reqs=nreq,
        num_actual_tokens=n,
        max_query_len=max(lengths),
        max_seq_len=max(contexts),
        block_table_tensor=torch.arange(1, nreq + 1, dtype=torch.int32)[:, None],
        slot_mapping=torch.arange(n, dtype=torch.int64),
        # Supply Core's usual per-token mapping cache without its Triton producer.
        _token_to_req_indices_cache=torch.repeat_interleave(
            torch.arange(nreq, dtype=torch.int32), torch.tensor(lengths)
        ),
        **hybrid.get_extra_common_attn_kwargs(0, nreq),
    )


def call_reader(qsa_layer, common, side):
    layer, _, state, _, forward = qsa_layer
    state.side = side
    n = common.num_actual_tokens
    query = (
        torch.arange(n + 4, dtype=torch.bfloat16)[:, None, None]
        .expand(-1, 8, 256)
        .contiguous()
    )
    output = torch.full_like(query, float("nan"))
    layer.topk_indices_buffer = torch.empty(n, 2051, dtype=torch.int32)
    layer.topk_indices_buffer[:, :].fill_(-1)
    layer.topk_indices_buffer[:, 0] = common.query_start_loc_cpu[-1]
    owner = torch.empty(2, 1, 2144, 512, dtype=torch.uint8)
    main_table = common.block_table_tensor.clone()
    main = SimpleNamespace(
        num_actual_tokens=n,
        max_seq_len=common.max_seq_len,
        max_query_len=common.max_query_len,
        block_table=main_table,
    )
    result = forward(
        layer.impl, layer, query, None, None, owner, main, output, side.token_to_req
    )
    assert result is output
    assert torch.equal(output[:n], query[:n])
    assert torch.equal(output[n:], torch.zeros_like(output[n:]))
    return query, output, owner, main_table


def test_real_builder_drives_q8_prefix_and_q12_long_prefill_suffix(qsa_layer):
    from vllm.models.qwen4_exp.common.qsa_cache import QSAStateBackend

    layer, config, _, used, _ = qsa_layer
    # Core's uniform partition starts at row 4. Row 4 is still generation,
    # and the first actual long-prompt row is at offset 5.
    common = make_common(
        [4, 1, 512, 1024], [False, False, True, True], [4093, 4102, 2144, 4096]
    )
    group = make_group(layer, config)
    assert layer.indexer.compressed_key_cache.get_attn_backend() is QSAStateBackend
    assert layer.indexer.raw_key_cache.cache_config is config.cache_config
    assert (
        group.backend.supported_kv_cache_layouts()
        == QSAStateBackend.supported_kv_cache_layouts()
    )
    side = group.build_metadata(common)
    assert (side.num_decode_tokens, side.num_prefill_tokens) == (4, 1537)
    query, output, owner, table = call_reader(qsa_layer, common, side)
    assert [(tuple(q.shape), req.numel()) for q, _, _, _, _, req, _, _ in used] == [
        ((5, 8, 256), 5),
        ((1536, 12, 256), 1536),
    ]
    assert side._hcu_mixed_prefill_start == 5
    assert used[0][0].data_ptr() == query.data_ptr()
    assert used[0][6].data_ptr() == output.data_ptr()
    assert torch.count_nonzero(used[1][0][:, 8:]) == 0

    all_indices = layer.topk_indices_buffer
    for i, (start, stop) in enumerate(((0, 5), (5, common.num_actual_tokens))):
        _q, k, v, index, block_table, requests, _out, options = used[i]
        assert block_table is table
        assert k.untyped_storage().data_ptr() == owner.untyped_storage().data_ptr()
        assert v.untyped_storage().data_ptr() == owner.untyped_storage().data_ptr()
        assert k.storage_offset() == 0 and v.storage_offset() == 256
        assert index.data_ptr() == all_indices[start:stop].data_ptr()
        assert index.stride() == all_indices.stride()
        assert requests.data_ptr() == side.token_to_req[start:stop].data_ptr()
        assert torch.equal(requests, side.token_to_req[start:stop])
        assert options["k_scale"] is layer._k_scale
        assert options["v_scale"] is layer._v_scale
        assert options["kv_cache_dtype"] == config.cache_config.cache_dtype


def test_capture_and_drafting_do_not_reuse_an_ordinary_offset(qsa_layer):
    from hcu_vllm_das.attention import qwen4_graph_dispatch

    layer, config, _, used, _ = qsa_layer
    group = make_group(layer, config)
    common = make_common([4, 512], [False, True], [4096, 2144])
    ordinary = group.build_metadata(common)
    capture = group.build_metadata_for_cudagraph_capture(common)
    drafting = group.build_metadata_for_drafting(common, 0)
    assert getattr(ordinary, "_hcu_mixed_prefill_start", None) == 4
    assert getattr(capture, "_hcu_mixed_prefill_start", None) is None
    assert getattr(drafting, "_hcu_mixed_prefill_start", None) is None
    assert ordinary is not capture and ordinary is not drafting
    next_step = group.build_metadata(common.replace(is_prefilling=None))
    assert getattr(next_step, "_hcu_mixed_prefill_start", None) is None

    token = qwen4_graph_dispatch._TARGET_FULL.set(True)
    try:
        call_reader(qsa_layer, common, ordinary)
        assert [call[0].shape[1] for call in used] == [8]
    finally:
        qwen4_graph_dispatch._TARGET_FULL.reset(token)
    used.clear()
    layer.is_draft_layer = True
    call_reader(qsa_layer, common, ordinary)
    assert [call[0].shape[1] for call in used] == [8]


@pytest.mark.parametrize(
    ("lengths", "phases", "contexts", "heads"),
    [
        ([4, 511], [False, True], [4096, 2144], 8),
        ([4, 512], [False, True], [4096, 2047], 8),
        ([4, 512], [False, False], [4096, 2144], 8),
        ([4, 512, 512], [False, True, False], [4096, 2144, 2144], 8),
        ([512, 512], [True, True], [2144, 2144], 12),
    ],
)
def test_uncertain_or_pure_batches_keep_existing_reader(
    qsa_layer, lengths, phases, contexts, heads
):
    layer, config, _, used, _ = qsa_layer
    group = make_group(layer, config)
    common = make_common(lengths, phases, contexts)
    side = group.build_metadata(common)
    assert getattr(side, "_hcu_mixed_prefill_start", None) is None
    call_reader(qsa_layer, common, side)
    assert [call[0].shape[1] for call in used] == [heads]


@pytest.mark.parametrize("alternate", ["adaptive", "pcp", "dcp"])
def test_offsets_are_disabled_when_layout_can_differ(qsa_layer, alternate):
    layer, config, _, used, _ = qsa_layer
    if alternate == "adaptive":
        config.speculative_config.enable_adaptive_verification = True
    elif alternate == "pcp":
        config.parallel_config.prefill_context_parallel_size = 2
    else:
        config.parallel_config.decode_context_parallel_size = 2
    group = make_group(layer, config)
    common = make_common([1, 512], [False, True], [4096, 2144])
    side = group.build_metadata(common)
    assert getattr(side, "_hcu_mixed_prefill_start", None) is None
    call_reader(qsa_layer, common, side)
    assert [call[0].shape[1] for call in used] == [8]


@pytest.mark.parametrize("lengths", [[4, 1, 512], [4, 1, 512, 1024], [512, 1024]])
def test_hisparse_mixed_reads_short_rows_before_borrowing_pages(qsa_layer, lengths):
    from unittest.mock import Mock
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    layer, config, state, used, forward = qsa_layer
    if config.cache_config.cache_dtype != "fp8_e5m2":
        pytest.skip("Qwen4 HiSparse uses E5M2")
    config.additional_config = {"hcu_qwen4_hisparse": {"device_buffer_size": 8256}}
    nr = len(lengths)
    first = 2 if lengths[0] == 4 else 0
    bounds = [4120 - 128 * i for i in range(nr)]
    common = make_common(lengths, [n >= 512 for n in lengths], bounds)
    group = make_group(layer, config)
    side = group.build_metadata(common)
    assert side._hcu_hisparse_split == (first, tuple(common.query_start_loc_cpu.tolist()[first:]))
    state.side = side
    host = object.__new__(QsaHostCache)
    host.max_rows = 12
    host.page = host.resident_size = 2144
    host.tags = torch.empty(3, 1)
    host.report_once = Mock()
    host.reader = SimpleNamespace(
        k=object(), v=object(), table=object(), requests=torch.zeros(12, dtype=torch.int32)
    )
    physical = torch.full((5, 2051), 42, dtype=torch.int32)
    host.resolve = Mock(return_value=physical)
    staged = torch.empty(2, 2144, 2, 256, dtype=torch.uint8)
    remap = torch.tensor([[0, 1]], dtype=torch.int32)

    def stage(metadata, first_request, end_request=None, *, seq_bound, query_rows):
        assert query_rows == lengths[first_request]
        assert seq_bound == bounds[first_request]
        assert len(used) == int(first > 0) + first_request - first
        assert (end_request or nr) == first_request + 1
        return staged, staged, remap

    host.prefill = stage
    layer.impl._hcu_hisparse = host
    n = common.num_actual_tokens
    layer.topk_indices_buffer = torch.zeros((n, 2051), dtype=torch.int32)
    main = SimpleNamespace(
        num_actual_tokens=n, max_seq_len=4120, max_query_len=max(lengths),
        block_table=torch.arange(2 * nr, dtype=torch.int32).view(nr, 2),
    )
    query = torch.arange(n + 1)[:, None, None].expand(-1, 16, 256)
    out = torch.empty_like(query)
    descriptor = torch.empty(6, 2, 1, 512, dtype=torch.uint8)
    result = forward(layer.impl, layer, query, None, None, descriptor, main,
                     out, side.token_to_req)
    assert result is out and torch.equal(out[:n], query[:n]) and not out[n].any()
    assert len(used) == nr - first + bool(first)
    if first:
        assert used[0][3] is physical and used[0][4] is host.reader.table
        assert host.resolve.call_args.args[2].tolist() == [0, 0, 0, 0, 1]
    else:
        host.resolve.assert_not_called()
    for call, length in zip(used[int(first > 0):], lengths[first:], strict=True):
        assert call[1] is staged and call[4] is remap
        assert call[5].shape == (length,) and not call[5].any()
    host.tags = torch.empty(2 * nr)
    assert host.split_prefill(layer, main, n) is None
    host.tags = torch.empty(1)
    assert host.split_prefill(layer, main, n) is None
    assert not hasattr(group.build_metadata_for_cudagraph_capture(common), "_hcu_hisparse_split")


@pytest.mark.parametrize("query,context", [(511, 8192), (512, 8192), (1024, 1024), (1024, 2048)])
def test_hisparse_staging_is_independent_of_g12(qsa_layer, query, context):
    from unittest.mock import Mock

    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    layer, config, state, used, forward = qsa_layer
    if config.cache_config.cache_dtype != "fp8_e5m2":
        pytest.skip("Qwen4 HiSparse uses E5M2")
    config.additional_config = {"hcu_qwen4_hisparse": {"device_buffer_size": 8256}}
    common = make_common([4, query], [False, True], [196608, context])
    side = state.side = make_group(layer, config).build_metadata(common)
    expected = 4 if query >= 512 and context >= 2048 else None
    assert getattr(side, "_hcu_mixed_prefill_start", None) == expected
    n = 4 + query
    host = layer.impl._hcu_hisparse = object.__new__(QsaHostCache)
    host.max_rows, host.rows_per_request = 128, 4
    host.page, host.resident_size = 2176, 4352
    host.tags = torch.empty(32, 2)
    host.report_once = Mock()
    host.reader = SimpleNamespace(
        k=object(), v=object(), table=object(), requests=torch.zeros(4, dtype=torch.int32)
    )
    host.resolve = Mock(return_value=torch.zeros((4, 2051), dtype=torch.int32))
    main = SimpleNamespace(num_actual_tokens=n, max_seq_len=196608, max_query_len=query,
                           block_table=torch.empty(2, 91, dtype=torch.int32))
    assert host.split_prefill(layer, main, n) == (1, (4, n), (context,))
    staged = torch.empty(4, 2176, 2, 256, dtype=torch.uint8)
    host.prefill = Mock(return_value=(staged, staged, torch.arange(4)[None]))
    layer.topk_indices_buffer = torch.zeros((n, 2051), dtype=torch.int32)
    q = torch.arange(n)[:, None, None].expand(-1, 16, 256)
    out = torch.empty_like(q)
    descriptor = torch.empty(6, 2, 1, 512, dtype=torch.uint8)
    forward(layer.impl, layer, q, None, None, descriptor, main, out, side.token_to_req)
    host.prefill.assert_called_once_with(main, 1, seq_bound=context, query_rows=query)
    assert len(used) == 2 and used[0][1] is host.reader.k and used[1][1] is staged
    assert not used[1][5].any() and torch.equal(q, out)


def run_hisparse_mixed_batch(qsa_layer, monkeypatch, queries, contexts, pages):
    from unittest.mock import Mock

    from hcu_vllm_das.attention import qwen4_stage
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    layer, config, state, used, forward = qsa_layer
    if config.cache_config.cache_dtype != "fp8_e5m2":
        pytest.skip("Qwen4 HiSparse uses E5M2")
    config.additional_config = {"hcu_qwen4_hisparse": {"device_buffer_size": 8256}}
    common = make_common(queries, [False] + [True] * (len(queries) - 1), contexts)
    state.side = make_group(layer, config).build_metadata(common)
    common.seq_lens_cpu_upper_bound.fill_(max(contexts))
    host = layer.impl._hcu_hisparse = object.__new__(QsaHostCache)
    host.max_rows, host.rows_per_request = 128, 4
    host.page, host.resident_size, host.columns = 2176, 4352, 2
    host.tags = torch.full((pages // 2, 2), -1)
    host.remap = host.col = torch.arange(pages)
    host.version = torch.arange(200)
    host.alias = object()
    host.stage = torch.empty(pages * host.page, 1024, device="meta", dtype=torch.uint8)
    host.mapped_views = Mock(return_value=(object(), object()))
    host.report_once = Mock()
    host.reader = SimpleNamespace(
        k=object(), v=object(), table=object(), requests=torch.zeros(4, dtype=torch.int32)
    )
    host.resolve = Mock(return_value=torch.zeros((4, 2051), dtype=torch.int32))
    copy = Mock()
    monkeypatch.setattr(qwen4_stage, "stage_rows", copy)
    n = common.num_actual_tokens
    width = (max(contexts) + host.page - 1) // host.page
    table = torch.arange(len(queries) * width, dtype=torch.int32).view(len(queries), width)
    main = SimpleNamespace(num_actual_tokens=n, max_seq_len=max(contexts), max_query_len=max(queries),
                           block_table=table, seq_lens=common.seq_lens)
    layer.topk_indices_buffer = torch.zeros((n, 2051), dtype=torch.int32)
    q = torch.arange(n)[:, None, None].expand(-1, 16, 256)
    out = torch.empty_like(q)
    descriptor = torch.empty(6, 2, 1, 512, dtype=torch.uint8)
    forward(layer.impl, layer, q, None, None, descriptor, main, out, state.side.token_to_req)
    assert torch.equal(out, q)
    return host, used, copy, table


@pytest.mark.parametrize(
    "decode_length,staged_pages",
    [(32640, 30), (32641, 31), (32768, 31), (34816, 31), (34817, 15)],
)
def test_hisparse_does_not_pair_maxima_from_different_requests(
    qsa_layer, monkeypatch, decode_length, staged_pages,
):
    # The decode owns max_seq_len. Only the three five-page prompts have
    # 16 query rows. At 17 columns the batch no longer fits the 64-page pool.
    host, used, copy, _ = run_hisparse_mixed_batch(
        qsa_layer, monkeypatch, [4, 16, 16, 16], [decode_length, 10240, 10240, 10240], 64,
    )
    host.mapped_views.assert_not_called()
    if decode_length <= 34816:
        copy.assert_called_once()
        assert copy.call_args.args[2].shape[0] == 4
    else:
        assert [call[0].shape[0] for call in used] == [4, 16, 16, 16]
        assert used[0][1] is host.reader.k
        assert copy.call_count == 3
    assert sum(call.args[3].sum().item() for call in copy.call_args_list) == staged_pages


@pytest.mark.parametrize("tail_first,pages", [(True, 64), (False, 64), (True, 192)])
def test_hisparse_prefix_tail_skips_staging_only_for_that_request(
    qsa_layer, monkeypatch, tail_first, pages,
):
    # One decode, one prefix hit plus eight new tokens and a regular prompt.
    queries, contexts = ([8, 511], [130568, 8192]) if tail_first else ([511, 8], [8192, 130568])
    host, used, copy, table = run_hisparse_mixed_batch(
        qsa_layer, monkeypatch, [4, *queries], [131072, *contexts], pages,
    )
    tail = 1 if tail_first else 2
    assert [x[0].shape[0] for x in used] == [4, *queries]
    assert used[0][1] is host.reader.k
    assert used[tail][1] is host.mapped_views.return_value[0]
    assert torch.equal(used[tail][4], table[tail:tail + 1])
    assert not used[tail][5].any()
    copy.assert_called_once()
    assert torch.equal(copy.call_args.args[2], table[3 - tail, :4][None])


def test_hisparse_short_then_long_prefill_keeps_distinct_boundaries(qsa_layer):
    layer, config, _, _, _ = qsa_layer
    config.additional_config = {"hcu_qwen4_hisparse": {"device_buffer_size": 8256}}
    common = make_common([4, 511, 512], [False, True, True], [196608, 8192, 2048])
    group = make_group(layer, config)
    side = group.build_metadata(common)
    assert side._hcu_mixed_prefill_start == 515
    assert side._hcu_hisparse_split == (1, (4, 515, 1027))
    assert side._hcu_prefill_bounds == (8192, 2048)
    for invalid in (
        common.replace(is_prefilling=None),
        common.replace(seq_lens_cpu_upper_bound=torch.tensor([196608, 8192, 511], dtype=torch.int32)),
    ):
        assert not hasattr(group.build_metadata(invalid), "_hcu_hisparse_split")


def test_hisparse_short_prefill_ignores_long_decode_bound(qsa_layer):
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    layer, config, state, _, _ = qsa_layer
    config.additional_config = {"hcu_qwen4_hisparse": {"device_buffer_size": 8256}}
    config.scheduler_config.max_num_batched_tokens = 16384
    common = make_common([4, 8192], [False, True], [196608, 16384])
    side = make_group(layer, config).build_metadata(common)
    state.side = side
    common.seq_lens_cpu_upper_bound.fill_(196608)  # MRV2 buffer reuse
    host = object.__new__(QsaHostCache)
    host.max_rows = 128
    host.page = 2176
    host.tags = torch.empty(32, 2)
    main = SimpleNamespace(max_seq_len=196608, block_table=torch.empty(2, 91))
    assert host.split_prefill(layer, main, 8196) == (1, (4, 8196), (16384,))
    main.block_table = torch.empty(2, 7)
    assert host.split_prefill(layer, main, 8196) is None
    main.block_table = torch.empty(2, 91)
    host.tags = torch.empty(7)
    assert host.split_prefill(layer, main, 8196) is None
    host.overflow = SimpleNamespace(table=torch.empty(1, 8))
    assert host.split_prefill(layer, main, 8196) == (1, (4, 8196), (16384,))
    main.block_table = torch.empty(2, 7)
    assert host.split_prefill(layer, main, 8196) is None
