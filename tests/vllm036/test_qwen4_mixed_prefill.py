# SPDX-License-Identifier: Apache-2.0
"""Exercise Plugin admission using the installed Core CPU metadata path."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def resident_config():
    return {"hcu_qwen4_hisparse": {
        "device_buffer_size": 8256, "resident_size": 2176, "offload_layers": [3],
    }}


@pytest.fixture(params=[("fp8_e4m3", "gfx938"), ("fp8_e5m2", "gfx936")])
def qsa_layer(monkeypatch, request):
    cache_dtype, arch = request.param
    from hcu_vllm_das.attention import qwen4_qsa as provider
    from vllm.models.qwen4_exp.common import qsa_indexer as qsa_cache
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    # Run Core's real builder and CPU mapping, even when Triton imports.
    monkeypatch.setattr(
        qsa_cache, "build_qsa_metadata", qsa_cache._build_qsa_metadata_torch
    )
    attention = provider.qsa.Qwen4ExpQSAAttention
    implementation = provider.qsa.Qwen4ExpQSAImpl
    for owner, name in (
        (attention, "get_kv_cache_config"),
        (provider.QSAIndexer, "_select"),
        (implementation, "forward"),
        (implementation, "do_kv_cache_update"),
        (CudaGraphManager, "capture"),
        (GPUModelRunner, "gather_batch_req_state"),
    ):
        monkeypatch.setattr(owner, name, getattr(owner, name))

    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype, block_size=2176, enable_prefix_caching=True,
            enable_mamba_shared_prefix_checkpoint=False, prefix_match_unit=None,
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_config=SimpleNamespace(),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3,
            max_num_new_slots_for_drafting=0,
            parallel_drafting=False,
            enable_adaptive_verification=False,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096, max_num_seqs=8),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            tensor_parallel_size=1, data_parallel_size=1, pipeline_parallel_size=1,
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
        layer.num_kv_heads = 2
        layer.head_dim = 256
        cache_args = {
            "head_size": 128,
            "dtype": torch.bfloat16,
            "compress_ratio": 4,
            "cache_config": vllm_config.cache_config,
            "vllm_config": vllm_config,
        }
        layer.indexer = SimpleNamespace(
            token_topk=2048, compress_ratio=4,
            raw_key_cache=qsa_cache.QSARawKeyCache(prefix="target.raw", **cache_args),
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
    return layer, config, state, used, implementation.forward


def make_group(layer, config):
    from vllm.v1.worker.utils import AttentionGroup

    raw = layer.indexer.raw_key_cache
    spec = raw.get_kv_cache_config(config).spec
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


def call_reader(qsa_layer, common, side, *, kv_heads=1):
    from vllm.v1.kv_cache_interface import AttentionSpec

    layer, config, state, _, forward = qsa_layer
    state.side = side
    n = common.num_actual_tokens
    query = (
        torch.arange(n + 4, dtype=torch.bfloat16)[:, None, None]
        .expand(-1, 8 * kv_heads, 256)
        .contiguous()
    )
    output = torch.full_like(query, float("nan"))
    layer.topk_indices_buffer = torch.empty(n, 2051, dtype=torch.int32)
    layer.topk_indices_buffer[:, :].fill_(-1)
    layer.topk_indices_buffer[:, 0] = common.query_start_loc_cpu[-1]
    page = config.cache_config.block_size
    host = getattr(layer.impl, "_hcu_hisparse", None)
    stored = 1 if host is not None and host.resident_size else page
    owner = torch.empty(2, kv_heads, stored, 512, dtype=torch.uint8)
    main_table = common.block_table_tensor.clone()
    # Core 0.36 keeps lengths in the indexer, not the main QSA metadata.
    spec = AttentionSpec(
        block_size=page, num_kv_heads=kv_heads, head_size=256, dtype=torch.uint8,
    )
    builder = layer.attn_backend.get_builder_cls()(spec, ["target"], config, torch.device("cpu"))
    main = builder.build(0, common.replace(block_table_tensor=main_table))
    result = forward(
        layer.impl, layer, query, owner, main, output, token_to_req=side.token_to_req
    )
    assert result is output
    assert torch.equal(output[:n], query[:n])
    assert torch.equal(output[n:], torch.zeros_like(output[n:]))
    return query, output, owner, main_table


def test_real_builder_drives_q8_prefix_and_q12_long_prefill_suffix(qsa_layer):
    from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerBackend

    layer, config, _, used, _ = qsa_layer
    # Core's uniform partition starts at row 4. Row 4 is still generation,
    # and the first actual long-prompt row is at offset 5.
    common = make_common(
        [4, 1, 512, 1024], [False, False, True, True], [4093, 4102, 2144, 4096]
    )
    group = make_group(layer, config)
    assert layer.indexer.compressed_key_cache.get_attn_backend() is QSAIndexerBackend
    assert layer.indexer.raw_key_cache.cache_config is config.cache_config
    assert (
        group.backend.supported_kv_cache_layouts()
        == QSAIndexerBackend.supported_kv_cache_layouts()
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


def test_draft_pure_prefill_keeps_unpadded_heads(qsa_layer):
    layer, config, _, used, _ = qsa_layer
    common = make_common([512], [True], [2176])
    side = make_group(layer, config).build_metadata(common)
    call_reader(qsa_layer, common, side, kv_heads=2)
    layer.is_draft_layer = True
    call_reader(qsa_layer, common, side, kv_heads=2)
    assert [call[0].shape[1] for call in used] == [24, 16]


@pytest.mark.parametrize("qsa_layer", [("fp8_e5m2", "gfx936")], indirect=True)
@pytest.mark.parametrize("resident", [False, True])
def test_disabled_hisparse_rejects_explicit_config_and_bound_cache(
    qsa_layer, monkeypatch, resident,
):
    from hcu_vllm_das.attention import qwen4_qsa as provider

    layer, config, _, used, _ = qsa_layer
    options = {"device_buffer_size": 8256}
    if resident:
        options.update(resident_size=2176, offload_layers=[3])
    config.additional_config = {"hcu_qwen4_hisparse": options}
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    with pytest.raises(ValueError, match="HiSparse.*VLLM_HCU_USE_CUSTOM_OPS"):
        type(layer)(vllm_config=config, config=None, layer_id=3)

    # A resident descriptor is not a full KV allocation. Never reinterpret it
    # as ordinary device KV after a process-wide policy change.
    host = Mock(max_rows=8, rows_per_request=4, resident_size=2176 if resident else 0)
    layer.impl._hcu_hisparse = host
    with pytest.raises(ValueError, match="HiSparse.*VLLM_HCU_USE_CUSTOM_OPS"):
        provider.qsa.Qwen4ExpQSAImpl.do_kv_cache_update(
            layer.impl, layer, None, None, None, torch.tensor([0]),
        )
    common = make_common([512], [True], [2176])
    side = make_group(layer, config).build_metadata(common)
    with pytest.raises(ValueError, match="HiSparse.*VLLM_HCU_USE_CUSTOM_OPS"):
        call_reader(qsa_layer, common, side, kv_heads=2)
    assert not used and not host.mock_calls


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("qsa_layer", [("fp8_e5m2", "gfx936")], indirect=True)
def test_resident_long_prompts_use_main_pages_and_rebase_rows(
    qsa_layer, monkeypatch, decode,
):
    from hcu_vllm_das.attention import qwen4_host_cache, qwen4_stage

    layer, config, state, used, forward = qsa_layer
    page = config.cache_config.block_size
    config.additional_config = resident_config()
    prefix = [4] if decode else []
    common = make_common(prefix + [512, 512], [False] * len(prefix) + [True, True],
                         prefix + [2 * page, page])
    config.scheduler_config.max_num_seqs = common.num_reqs
    config.compilation_config.static_forward_context.clear()
    text_config = SimpleNamespace(layer_types=["linear_attention"] * 3 + ["indexed_attention"])
    # Keep geometry, layer admission and Core spec replacement real. Only
    # the device allocator, pinned memory and Triton copy are CPU stand-ins.
    host = object.__new__(qwen4_host_cache.QsaHostCache)
    allocate = Mock(return_value=host)
    monkeypatch.setattr(qwen4_host_cache, "QsaHostCache", allocate)
    layer = type(layer)(vllm_config=config, config=text_config, layer_id=3)
    allocate.assert_called_once_with(common.num_reqs, 8256, 4, torch.device("cuda", 0),
                                     resident_size=page)
    assert layer.impl._hcu_hisparse is host
    host.resident_size = host.page = page
    assert layer.get_kv_cache_config(config).spec.tokens_per_state == page
    side = make_group(layer, config).build_metadata(common)
    # Reusing the runner's CPU buffers must not change the captured bounds.
    common.seq_lens_cpu_upper_bound.zero_()
    pages = torch.tensor([[1, 0], [4, 3], [2, 0]], dtype=torch.int32)[-common.num_reqs:]
    common = common.replace(block_table_tensor=pages)

    host.max_rows, host.rows_per_request = common.num_reqs * 4, 4
    host.report_once = lambda: None
    host.columns = 1
    host.alias = torch.empty((5 * page + 1, 1024), dtype=torch.uint8)
    host.stage = torch.empty((common.num_reqs * page, 1024), dtype=torch.uint8)
    host.tags = torch.full((common.num_reqs, 1), -1, dtype=torch.int64)
    host.version = torch.arange(6, dtype=torch.int64)
    host.col = torch.arange(common.num_reqs)
    host.remap = torch.arange(common.num_reqs, dtype=torch.int32)
    staged = []

    def record_stage(src, dst, ids, changed, *args):
        staged.append(ids[changed].tolist())

    monkeypatch.setattr(qwen4_stage, "stage_rows", record_stage)
    call_reader((layer, config, state, used, forward), common, side, kv_heads=2)
    assert staged == [[4, 3], [2]]
    if decode:
        q, k, _, _, table, ids, *_ = used.pop(0)
        assert q.shape[:2] == (4, 16) and ids.tolist() == [0] * 4
        assert k.data_ptr() == host.alias.data_ptr()
        assert torch.equal(table, pages)
    assert len(used) == 2
    for q, k, _, _, table, ids, *_ in used:
        assert q.shape[:2] == (512, 24) and ids.tolist() == [0] * 512
        assert k.data_ptr() == host.stage.data_ptr() and table.shape[0] == 1
    # Fitting batches and unverified or oversized layouts never split.
    main = SimpleNamespace(block_table=pages, num_actual_tokens=common.num_actual_tokens)
    assert not host.prefill_slices(main, side, sum(prefix) + 1)
    host.tags = torch.empty(1)
    assert not host.prefill_slices(main, side, sum(prefix))
    host.tags = torch.empty(2 * common.num_reqs)
    assert not host.prefill_slices(main, side, sum(prefix))


def test_capture_and_drafting_do_not_reuse_an_ordinary_offset(qsa_layer):
    from hcu_vllm_das.attention import qwen4_graph_dispatch

    layer, config, _, used, _ = qsa_layer
    if config.cache_config.cache_dtype == "fp8_e5m2":
        config.additional_config = resident_config()
    group = make_group(layer, config)
    common = make_common([4, 512], [False, True], [4096, 2144])
    ordinary = group.build_metadata(common)
    capture = group.build_metadata_for_cudagraph_capture(common)
    drafting = group.build_metadata(common, fast_build=True)
    assert getattr(ordinary, "_hcu_mixed_prefill_start", None) == 4
    assert getattr(capture, "_hcu_mixed_prefill_start", None) is None
    assert getattr(drafting, "_hcu_mixed_prefill_start", None) is None
    if config.cache_config.cache_dtype == "fp8_e5m2":
        assert ordinary._hcu_prefill_split == (1, (4, 516), (2144,))
    assert not hasattr(capture, "_hcu_prefill_split")
    assert not hasattr(drafting, "_hcu_prefill_split")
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
    if config.cache_config.cache_dtype == "fp8_e5m2":
        config.additional_config = resident_config()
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
    assert not hasattr(side, "_hcu_prefill_split")
    call_reader(qsa_layer, common, side)
    assert [call[0].shape[1] for call in used] == [8]
