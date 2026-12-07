# SPDX-License-Identifier: Apache-2.0
"""Exercise Plugin admission using the installed Core CPU metadata path."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(params=[("fp8_e4m3", "gfx938"), ("fp8_e5m2", "gfx936")])
def qsa_layer(monkeypatch, request):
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


def test_first_mtp_prefill_can_use_its_own_long_suffix(qsa_layer, monkeypatch):
    from hcu_vllm_das.attention import qwen4_qsa as provider

    layer, config, _, used, _ = qsa_layer
    layer.is_draft_layer = True
    common = make_common([4, 1, 512], [False, False, True], [4096, 4096, 2144])
    side = make_group(layer, config).build_metadata(common)
    monkeypatch.setattr(provider, "_in_mtp_first_prefill", lambda: True, raising=False)
    query, output, owner, table = call_reader(qsa_layer, common, side)
    assert [tuple(call[0].shape) for call in used] == [(5, 8, 256), (512, 12, 256)]
    assert used[0][0].data_ptr() == query.data_ptr()
    assert used[0][6].data_ptr() == output.data_ptr()
    assert all(call[4] is table for call in used)
    assert all(call[1].untyped_storage().data_ptr() == owner.untyped_storage().data_ptr() for call in used)
    assert used[1][5].data_ptr() == side.token_to_req[5:].data_ptr()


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


@pytest.fixture
def mtp_scope(monkeypatch):
    from hcu_vllm_das.attention import qwen4_mtp_prefill as scope
    from vllm.config import CUDAGraphMode

    seen = []
    sentinel = object()

    def original(self, *args):
        seen.append((scope.in_first_prefill(), args))
        return self.callback() if hasattr(self, "callback") else sentinel

    decode = scope.MTPSpeculator._multi_step_decode
    monkeypatch.setattr(scope.MTPSpeculator, "_prefill", original)
    scope.install()
    wrapper = scope.MTPSpeculator._prefill
    scope.install()
    assert scope.MTPSpeculator._prefill is wrapper
    assert scope.MTPSpeculator._multi_step_decode is decode
    config = SimpleNamespace(
        use_v2_model_runner=True,
        cache_config=SimpleNamespace(cache_dtype="fp8_e4m3"),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE),
        speculative_config=SimpleNamespace(method="mtp", enable_adaptive_verification=False),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )
    state = SimpleNamespace(model=object.__new__(scope.Qwen4ExpMTP), vllm_config=config)
    return scope, state, seen, sentinel


@pytest.mark.parametrize("skip_sample", [False, True])
@pytest.mark.parametrize("cache_dtype", ["fp8_e4m3", "fp8_e5m2"])
def test_mtp_scope_preserves_arguments_result_and_skip_sample(mtp_scope, skip_sample, cache_dtype):
    from vllm.config import CUDAGraphMode

    scope, state, seen, sentinel = mtp_scope
    state.vllm_config.cache_config.cache_dtype = cache_dtype
    fields = [object() for _ in range(4)]
    assert not scope.in_first_prefill()
    result = scope.MTPSpeculator._prefill(
        state, 3, 517, fields[0], fields[1], fields[2],
        cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
        mm_inputs=fields[3], skip_sample=skip_sample,
    )
    assert result is sentinel
    assert seen == [(True, (3, 517, fields[0], fields[1], fields[2], CUDAGraphMode.PIECEWISE, fields[3], skip_sample))]
    assert not scope.in_first_prefill()


@pytest.mark.parametrize("case", ["other_model", "v1", "bf16", "eager", "adaptive", "pcp", "dcp", "eagle", "full_runtime"])
def test_mtp_scope_preserves_other_execution_paths(mtp_scope, case):
    from vllm.config import CUDAGraphMode

    scope, state, seen, sentinel = mtp_scope
    config = state.vllm_config
    mode = CUDAGraphMode.NONE
    if case == "other_model": state.model = object()
    elif case == "v1": config.use_v2_model_runner = False
    elif case == "bf16": config.cache_config.cache_dtype = "bfloat16"
    elif case == "eager": config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    elif case == "adaptive": config.speculative_config.enable_adaptive_verification = True
    elif case == "pcp": config.parallel_config.prefill_context_parallel_size = 2
    elif case == "dcp": config.parallel_config.decode_context_parallel_size = 2
    elif case == "eagle": config.speculative_config.method = "eagle"
    else: mode = CUDAGraphMode.FULL
    assert scope.MTPSpeculator._prefill(state, 3, 517, None, None, None, mode) is sentinel
    assert seen[0][0] is False
    assert not scope.in_first_prefill()


def test_mtp_scope_resets_after_exception_and_nested_unadmitted_call(mtp_scope):
    from vllm.config import CUDAGraphMode

    scope, state, seen, _ = mtp_scope
    error = RuntimeError("draft failed")

    def fail():
        assert scope.in_first_prefill()
        raise error

    state.callback = fail
    with pytest.raises(RuntimeError) as caught:
        scope.MTPSpeculator._prefill(state, 3, 517, None, None, None)
    assert caught.value is error
    assert not scope.in_first_prefill()
    del state.callback
    outer = scope._FIRST_PREFILL.set(True)
    try:
        scope.MTPSpeculator._prefill(state, 3, 517, None, None, None, CUDAGraphMode.FULL)
        assert seen[-1][0] is False
        assert scope.in_first_prefill()
    finally:
        scope._FIRST_PREFILL.reset(outer)
