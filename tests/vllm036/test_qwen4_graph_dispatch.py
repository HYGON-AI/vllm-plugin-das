"""Drive the real QSA provider and MRV2 wrappers with CPU fixtures."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from hcu_vllm_das.attention import qwen4_qsa as provider
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    ModelCudaGraphManager,
)
from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)


@pytest.fixture
def worker_seams(monkeypatch, request):
    attention = provider.qsa.Qwen4ExpQSAAttention
    impl = provider.qsa.Qwen4ExpQSAImpl
    original_capture = CudaGraphManager.capture
    original_gather = GPUModelRunner.gather_batch_req_state
    originals = []
    for owner, name in (
        (attention, "__init__"),
        (attention, "get_kv_cache_config"),
        (provider.QSAIndexer, "_select"),
        (impl, "forward"),
        (impl, "do_kv_cache_update"),
    ):
        original = getattr(owner, name)
        originals.append((owner, name, original))
        monkeypatch.setattr(owner, name, original)
        if name == "__init__":
            from inspect import unwrap
            monkeypatch.setattr(owner, name, unwrap(original))

    from inspect import unwrap
    upstream_gather = unwrap(GPUModelRunner.gather_batch_req_state)

    def gather(self, scheduler_output, dummy_run):
        if hasattr(self, "original_state"):
            return self.original_state
        return upstream_gather(self, scheduler_output, dummy_run)

    def legacy_capture(self, create_forward_fn, progress_bar_desc="Capturing CUDA graphs"):
        for desc in self.test_descs:
            create_forward_fn(desc, warmup=True)(CUDAGraphMode.NONE)
            mode = CUDAGraphMode.NONE if desc.cg_mode == CUDAGraphMode.FULL else desc.cg_mode
            create_forward_fn(desc, warmup=False)(mode)

    monkeypatch.setattr(GPUModelRunner, "gather_batch_req_state", gather)
    capture = original_capture if getattr(request, "param", None) == "core" else legacy_capture
    monkeypatch.setattr(CudaGraphManager, "capture", capture)
    provider.install()
    yield
    monkeypatch.undo()
    assert CudaGraphManager.capture is original_capture
    assert GPUModelRunner.gather_batch_req_state is original_gather
    assert all(getattr(owner, name) is original for owner, name, original in originals)


@pytest.fixture
def call_reader(worker_seams):
    def vendor(query, *_args, out, **_kwargs):
        out.copy_(query + 3)

    reader = Mock(side_effect=vendor)
    layer = object.__new__(provider.qsa.Qwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.impl = SimpleNamespace(
        _hcu_qsa_reader=reader, kv_cache_dtype="fp8_e4m3", head_size=256,
        num_heads=8, num_kv_heads=1,
        alibi_slopes=None, sinks=None, sliding_window=(-1, -1),
    )
    layer._k_scale = torch.tensor(0.125)
    layer._v_scale = torch.tensor(0.25)

    def call(rows=4, max_query=4, max_seq=276, prefill=0, decode=None, *, expect_crop=True):
        side = SimpleNamespace(num_decode_tokens=rows if decode is None else decode)
        if prefill is not None:
            side.num_prefill_tokens = prefill
        layer.indexer = SimpleNamespace(_metadata=lambda: (side, side))
        layer.topk_indices_buffer = torch.arange(2051, dtype=torch.int32).repeat(rows, 1)
        cache = torch.zeros(2, 1, 16, 512, dtype=torch.uint8)
        table = torch.tensor([[0, 1]], dtype=torch.int32)
        requests = torch.zeros(rows, dtype=torch.int32)
        metadata = SimpleNamespace(
            num_actual_tokens=rows, max_query_len=max_query,
            max_seq_len=max_seq, block_table=table,
        )
        query = (torch.arange(rows * 8 * 256, dtype=torch.float32) / 256).reshape(rows, 8, 256).bfloat16()
        output = torch.full_like(query, float("nan"))
        result = provider.qsa.Qwen4ExpQSAImpl.forward(
            layer.impl, layer, query, cache, metadata, output, token_to_req=requests,
        )
        assert result is output
        torch.testing.assert_close(output, query + 3, rtol=0, atol=0)

        sent_q, sent_k, sent_v, sent_idx, sent_table, sent_requests = reader.call_args.args
        kwargs = reader.call_args.kwargs
        assert torch.equal(sent_q[:, :8], query)
        assert (sent_k.shape, sent_v.shape) == ((2, 16, 1, 256),) * 2
        assert sent_k.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
        assert sent_v.data_ptr() - sent_k.data_ptr() == 256
        width = layer.topk_indices_buffer.shape[1]
        if expect_crop and max_seq > 0:
            width = min(width, (max_seq + 15) // 16 * 16)
        assert sent_idx.shape == (rows, width)
        assert sent_idx.data_ptr() == layer.topk_indices_buffer.data_ptr()
        assert sent_table is table
        assert sent_requests.data_ptr() == requests.data_ptr()
        assert kwargs["k_scale"] is layer._k_scale
        assert kwargs["v_scale"] is layer._v_scale
        assert kwargs["kv_cache_dtype"] == layer.impl.kv_cache_dtype
        assert kwargs["out"].shape == sent_q.shape
        if sent_q.shape[1] == 12:
            assert not sent_q[:, 8:].count_nonzero()
            assert kwargs["out"].data_ptr() != output.data_ptr()
        else:
            assert kwargs["out"].data_ptr() == output.data_ptr()
        return sent_q.shape[1]

    call.layer = layer
    return call


def test_real_prompt_tail4_keeps_g8(call_reader):
    # Core's QSA classification has one uniform decode row and four tokens,
    # even though all four still come from the prompt.
    assert call_reader() == 8


def test_existing_large_prefill_path(call_reader):
    assert call_reader(rows=512, max_query=512, max_seq=2144, prefill=512) == 12
    assert call_reader(rows=512, max_query=512, max_seq=2144, prefill=511) == 8


def test_master_rollback_keeps_unpadded_reader_on_released_model(call_reader, monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert call_reader() == 8
    assert call_reader(rows=512, max_query=512, max_seq=2144, prefill=512) == 12
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert call_reader(rows=512, max_query=512, max_seq=2144, prefill=512, expect_crop=False) == 8
    manager = manager_of(ModelCudaGraphManager, [descriptor()], arch="Qwen4MoeForConditionalGeneration")
    seen = []

    def create_forward_fn(_desc, warmup):
        return lambda mode: seen.append(call_reader(expect_crop=False))

    CudaGraphManager.capture(manager, create_forward_fn)
    assert seen == [8, 8]
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert call_reader() == 8


def model_with_reader(call_reader, model_type=provider.core_model.Qwen4ExpForConditionalGeneration):
    model = object.__new__(model_type)
    torch.nn.Module.__init__(model)
    model.qsa_for_cpu_test = call_reader.layer
    return model


def manager_of(manager_type, descs, mode=CUDAGraphMode.FULL_AND_PIECEWISE,
               arch="Qwen4ExpForConditionalGeneration", cache_dtype="fp8_e4m3"):
    manager = object.__new__(manager_type)
    manager.cudagraph_mode = mode
    manager.decode_query_len = 4
    manager.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(architectures=[arch]),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
    )
    manager.test_descs = descs
    return manager


def descriptor(mode=CUDAGraphMode.FULL, *, uniform=4, maximum=None, ubatches=1):
    return BatchExecutionDescriptor(
        cg_mode=mode, num_tokens=4, num_reqs=1, uniform_token_count=uniform,
        max_query_len=maximum, num_ubatches=ubatches,
    )


def prepare_core_capture(monkeypatch, manager, desc, *, warmup):
    """Run Core's capture loop on CPU, retaining its factory and stream ABI."""
    from vllm.v1.worker.gpu import cudagraph_utils as core

    manager.device = torch.device("cpu")
    manager._capture_descs = {desc.cg_mode: [desc]}
    manager._max_full_descs_to_capture = manager._capture_mem_samples = None
    manager.max_num_reqs = 1
    manager.compilation_config = SimpleNamespace()
    manager.ubatch_runner = manager.pool = None
    manager.use_breakable_cg = True
    manager.graphs = {}
    monkeypatch.setattr(core, "graph_capture", lambda device, stream: nullcontext(
        SimpleNamespace(stream=stream)))
    monkeypatch.setattr(core, "is_global_first_rank", lambda: False)
    monkeypatch.setattr(core, "descs_to_warm", lambda *_: {desc} if warmup else set())
    monkeypatch.setattr(core, "get_offloader", Mock)
    monkeypatch.setattr(core, "capture_pool", lambda pool, config: nullcontext(pool))
    monkeypatch.setattr(core, "current_stream", lambda: manager.capture_stream)
    monkeypatch.setattr(core, "compilation_counter", SimpleNamespace(num_cudagraph_captured=0))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "graph", lambda graph, pool, stream: nullcontext())


@pytest.mark.parametrize("worker_seams", ["core"], indirect=True)
@pytest.mark.parametrize("warmup", [True, False])
def test_core_full_descriptor_only_factory(call_reader, monkeypatch, warmup):
    from hcu_vllm_das.attention import qwen4_graph_dispatch as dispatch

    desc, stream = descriptor(), object()
    manager = manager_of(ModelCudaGraphManager, [desc])
    prepare_core_capture(monkeypatch, manager, desc, warmup=warmup)
    seen = []

    def create(received):
        assert received is desc
        assert not dispatch.in_target_full_capture()

        def run(mode):
            assert dispatch.in_target_full_capture()
            seen.append((mode, dispatch.in_target_full_warmup(), call_reader()))
        return run

    CudaGraphManager.capture(manager, create, stream=stream)
    assert manager.capture_stream is stream
    expected = [(CUDAGraphMode.NONE, True, 12)] if warmup else []
    assert seen == [*expected, (CUDAGraphMode.FULL, False, 12)]
    assert not dispatch.in_target_full_capture() and not dispatch.in_target_full_warmup()


@pytest.mark.parametrize("worker_seams", ["core"], indirect=True)
def test_decoder_replay_preserves_explicit_capture_stream(worker_seams, monkeypatch):
    from hcu_vllm_das.attention import qwen4_graph_dispatch as dispatch
    from vllm.forward_context import ForwardContext, get_forward_context
    from vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph import (
        DecoderReplayCudaGraphManager,
    )

    desc, stream = descriptor(CUDAGraphMode.PIECEWISE), object()
    manager = manager_of(DecoderReplayCudaGraphManager, [desc], CUDAGraphMode.PIECEWISE,
                         arch="DeepseekV41ForCausalLM")
    prepare_core_capture(monkeypatch, manager, desc, warmup=True)
    manager.layers = SimpleNamespace(has_early_aux=lambda: False)
    manager.input_buffers = []
    seen = []

    def prepare(received):
        assert received is desc
        manager.layers.replay_batch = SimpleNamespace(forward_context=ForwardContext({}, {}, {}))

    def replay():
        assert not dispatch.in_target_full_capture() and not dispatch.in_target_full_warmup()
        seen.append(get_forward_context().cudagraph_runtime_mode)

    manager.breakable_cg_runner = replay
    manager.capture_replay_graphs(prepare, stream=stream)
    assert manager.capture_stream is stream
    assert seen == [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE]
    assert manager.layers.replay_batch is None


def _captured_manager(desc, tokens):
    # v0.36 indexes uniform decode graphs by query width, LoRA count and
    # microbatch count. Non-uniform graphs stay in the token-count table.
    manager = object.__new__(CudaGraphManager)
    manager._lora_dispatch_map = {}
    manager._graphs_captured = True
    manager._candidates = {}
    manager._decode_descs = {}
    if desc.uniform_token_count is None:
        manager._candidates[(tokens, desc.num_active_loras)] = [desc]
    else:
        key = (desc.uniform_token_count, desc.num_active_loras, desc.num_ubatches)
        manager._decode_descs[key] = [desc] * (desc.num_reqs + 1)
    return manager


def dispatch_cpu(desc, uniform, maximum):
    manager = _captured_manager(desc, 4)
    return manager.dispatch(1, 4, uniform, 0, max_query_len=maximum)


@pytest.mark.parametrize(("manager_type", "mode", "desc", "arch", "cache_dtype", "heads"), [
    (ModelCudaGraphManager, CUDAGraphMode.FULL_AND_PIECEWISE, descriptor(), "Qwen4ExpForConditionalGeneration", "fp8_e4m3", 12),
    (ModelCudaGraphManager, CUDAGraphMode.FULL_AND_PIECEWISE, descriptor(), "Qwen4ExpForConditionalGeneration", "fp8_e5m2", 12),
    (ModelCudaGraphManager, CUDAGraphMode.FULL_AND_PIECEWISE, descriptor(), "Qwen4MoeForConditionalGeneration", "fp8_e5m2", 12),
    (ModelCudaGraphManager, CUDAGraphMode.FULL_AND_PIECEWISE, descriptor(uniform=None, maximum=4), "Qwen4MoeForConditionalGeneration", "fp8_e4m3", 12),
    (SpeculatorCudaGraphManager, CUDAGraphMode.FULL_AND_PIECEWISE, descriptor(), "Qwen4MoeForConditionalGeneration", "fp8_e5m2", 8),
    (ModelCudaGraphManager, CUDAGraphMode.FULL_DECODE_ONLY, descriptor(), "Qwen4ExpForConditionalGeneration", "fp8_e4m3", 12),
    (ModelCudaGraphManager, CUDAGraphMode.FULL_DECODE_ONLY, descriptor(), "Qwen4ExpForConditionalGeneration", "fp8_e5m2", 12),
    (ModelCudaGraphManager, CUDAGraphMode.FULL_AND_PIECEWISE, descriptor(uniform=None, maximum=4), "Qwen4ExpForConditionalGeneration", "fp8_e4m3", 12),
    (ModelCudaGraphManager, CUDAGraphMode.FULL_DECODE_ONLY, descriptor(uniform=None, maximum=4), "Qwen4ExpForConditionalGeneration", "fp8_e5m2", 12),
    (ModelCudaGraphManager, CUDAGraphMode.FULL_AND_PIECEWISE, descriptor(CUDAGraphMode.PIECEWISE), "Qwen4ExpForConditionalGeneration", "fp8_e4m3", 8),
    (ModelCudaGraphManager, CUDAGraphMode.FULL_AND_PIECEWISE, descriptor(uniform=None), "Qwen4ExpForConditionalGeneration", "fp8_e4m3", 8),
    (ModelCudaGraphManager, CUDAGraphMode.FULL_AND_PIECEWISE, descriptor(ubatches=2), "Qwen4ExpForConditionalGeneration", "fp8_e4m3", 8),
    (ModelCudaGraphManager, CUDAGraphMode.FULL, descriptor(), "Qwen4ExpForConditionalGeneration", "fp8_e4m3", 8),
    (ModelCudaGraphManager, CUDAGraphMode.FULL, descriptor(), "Qwen4ExpForConditionalGeneration", "fp8_e5m2", 8),
    (ModelCudaGraphManager, CUDAGraphMode.FULL_AND_PIECEWISE, descriptor(), "Qwen4ExpForConditionalGeneration", "auto", 8),
    (ModelCudaGraphManager, CUDAGraphMode.FULL_AND_PIECEWISE, descriptor(), "OtherArchitecture", "fp8_e4m3", 8),
    (SpeculatorCudaGraphManager, CUDAGraphMode.FULL_AND_PIECEWISE, descriptor(), "Qwen4ExpForConditionalGeneration", "fp8_e4m3", 8),
    (SpeculatorCudaGraphManager, CUDAGraphMode.FULL_DECODE_ONLY, descriptor(), "Qwen4ExpForConditionalGeneration", "fp8_e5m2", 8),
])
def test_only_target_bounded_full_uses_small_g12(call_reader, manager_type, mode, desc, arch, cache_dtype, heads):
    seen = []
    if cache_dtype in ("fp8_e4m3", "fp8_e5m2"):
        call_reader.layer.impl.kv_cache_dtype = cache_dtype
    manager = manager_of(manager_type, [desc], mode, arch, cache_dtype=cache_dtype)

    def create_forward_fn(received, warmup):
        assert received is desc
        return lambda cg_mode: seen.append((warmup, cg_mode, call_reader(max_seq=32768)))

    CudaGraphManager.capture(manager, create_forward_fn)
    assert [row[2] for row in seen] == [heads, heads]
    assert [row[0] for row in seen] == [True, False]
    assert call_reader() == 8


def test_target_scope_restores_after_error(call_reader):
    manager = manager_of(ModelCudaGraphManager, [descriptor()])

    def create_forward_fn(_desc, warmup):
        def fail(cg_mode):
            assert cg_mode == CUDAGraphMode.NONE
            assert call_reader() == 12
            if not warmup:
                raise RuntimeError("fixture capture failed")
        return fail

    with pytest.raises(RuntimeError, match="fixture capture failed"):
        CudaGraphManager.capture(manager, create_forward_fn)
    assert call_reader() == 8


def test_target_capture_without_prefill_count_keeps_g8(call_reader):
    manager = manager_of(ModelCudaGraphManager, [descriptor()])
    seen = []

    def create_forward_fn(_desc, warmup):
        return lambda mode: seen.append(call_reader(prefill=None))

    CudaGraphManager.capture(manager, create_forward_fn)
    assert seen == [8, 8]


def request_state(query_lens, phases):
    return BatchReqState(
        req_ids=["req-" + str(i) for i in range(len(phases))],
        num_scheduled_tokens=np.array(query_lens), num_tokens=sum(query_lens),
        num_draft_tokens_np=np.array([max(q - 1, 0) for q in query_lens]),
        idx_mapping_np=np.arange(len(phases)), prefill_len_np=np.full(len(phases), 276),
        num_computed_prefill_tokens_np=np.array([272 if p else 276 for p in phases]),
        is_prefilling_np=np.array(phases), max_seq_len_np=None, has_prefill=any(phases),
        prefill_runs_as_decode_np=np.array([p and q == 1 for p, q in zip(phases, query_lens)]),
        decode_graph_eligible=True,
    )


def runner_with_state(model, state, uniform, mode=CUDAGraphMode.FULL_AND_PIECEWISE):
    return SimpleNamespace(
        model=model, original_state=(state, uniform), decode_query_len=4,
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
    )


@pytest.mark.parametrize("cache_dtype", ["fp8_e4m3", "fp8_e5m2"])
@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY])
@pytest.mark.parametrize(("query_lens", "phases"), [
    ([1], [True]), ([4], [True]), ([1, 4], [True, False]),
])
def test_actual_prefill_keeps_gdn_markers_but_is_excluded_from_full(call_reader, cache_dtype, mode, query_lens, phases):
    call_reader.layer.impl.kv_cache_dtype = cache_dtype
    state = request_state(query_lens, phases)
    runner = runner_with_state(model_with_reader(call_reader), state, 4, mode=mode)
    actual, uniform = GPUModelRunner.gather_batch_req_state(runner, object(), False)
    assert uniform is None
    assert actual.decode_graph_eligible is False
    for field in state._fields:
        if field != "decode_graph_eligible":
            assert getattr(actual, field) is getattr(state, field)


def test_generation_dummy_and_unknown_models_keep_existing_state(call_reader):
    target = model_with_reader(call_reader)
    for model, state, dummy in [
        (target, request_state([4], [False]), False),
        (target, None, True),
        (target, request_state([1], [True]), True),
        (None, request_state([1], [True]), False),
        (model_with_reader(call_reader, torch.nn.Module), request_state([1], [True]), False),
    ]:
        runner = runner_with_state(model, state, 4)
        assert GPUModelRunner.gather_batch_req_state(runner, object(), dummy) is runner.original_state

    target.qsa_for_cpu_test.impl.kv_cache_dtype = "auto"
    runner = runner_with_state(target, request_state([1], [True]), 1)
    assert GPUModelRunner.gather_batch_req_state(runner, object(), False) is runner.original_state
    target.qsa_for_cpu_test.impl.kv_cache_dtype = "fp8_e4m3"
    target.qsa_for_cpu_test.impl._hcu_qsa_reader = None
    assert GPUModelRunner.gather_batch_req_state(runner, object(), False) is runner.original_state


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.NONE])
def test_inactive_graph_mode_keeps_prefill_route(call_reader, mode):
    runner = runner_with_state(
        model_with_reader(call_reader), request_state([1], [True]), 1, mode,
    )
    assert GPUModelRunner.gather_batch_req_state(runner, object(), False) is runner.original_state


@pytest.mark.parametrize('rows,width,heads', [
    (1, 1, 12), (128, 4, 12), (129, 3, 12), (132, 4, 12),
    (192, 4, 12), (256, 4, 12), (257, 4, 8), (260, 4, 8),
])
def test_small_query_row_admission_boundary(call_reader, rows, width, heads):
    captured = ((rows + 15) // 16) * 16
    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=captured,
        num_reqs=(captured + width - 1) // width, max_query_len=width,
    )
    assert desc.num_reqs <= (64 if rows <= 256 else 128)
    seen = []
    manager = manager_of(ModelCudaGraphManager, [desc])
    CudaGraphManager.capture(manager, lambda _desc, warmup: lambda mode:
                             seen.append(call_reader(rows=rows, max_query=width, max_seq=32768)))
    assert seen == [heads, heads]


def test_healthy_repeat_install_does_not_stack_wrappers(worker_seams):
    before = (CudaGraphManager.capture, GPUModelRunner.gather_batch_req_state,
              provider.qsa.Qwen4ExpQSAAttention.__init__)
    provider.install()
    assert before == (CudaGraphManager.capture, GPUModelRunner.gather_batch_req_state,
                      provider.qsa.Qwen4ExpQSAAttention.__init__)


@pytest.mark.parametrize('fail_warmup', [True, False])
def test_nested_capture_exception_restores_outer_scope(call_reader, fail_warmup):
    from hcu_vllm_das.attention import qwen4_graph_dispatch as dispatch

    outer = manager_of(ModelCudaGraphManager, [descriptor()])
    inner = manager_of(ModelCudaGraphManager, [descriptor()])

    def create_outer(_desc, warmup):
        def run_outer(mode):
            assert dispatch.in_target_full_capture()
            assert dispatch.in_target_full_warmup() == warmup

            def create_inner(_inner_desc, warmup):
                def run_inner(mode):
                    assert dispatch.in_target_full_capture()
                    assert dispatch.in_target_full_warmup() == warmup
                    if warmup == fail_warmup:
                        raise RuntimeError('nested capture failure')
                return run_inner

            with pytest.raises(RuntimeError, match='nested capture failure'):
                CudaGraphManager.capture(inner, create_inner)
            assert dispatch.in_target_full_capture()
            assert dispatch.in_target_full_warmup() == warmup
        return run_outer

    CudaGraphManager.capture(outer, create_outer)
    assert not dispatch.in_target_full_capture()
    assert not dispatch.in_target_full_warmup()


def test_receipts_use_local_handler_and_cpu_never_queries_stream(call_reader, monkeypatch):
    import logging
    from hcu_vllm_das.attention import qwen4_graph_dispatch as dispatch

    records = []

    class Collector(logging.Handler):
        def emit(self, record):
            records.append(record)

    receipt = dispatch.logger
    parent = logging.getLogger('vllm')
    assert receipt.parent is parent
    assert receipt.level == logging.NOTSET and not receipt.handlers and receipt.propagate
    monkeypatch.setattr(receipt, 'handlers', [Collector()])
    original_level = receipt.level
    receipt.setLevel(logging.INFO)

    def forbidden():
        pytest.fail('CPU reader queried CUDA stream')

    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', forbidden)
    manager = manager_of(ModelCudaGraphManager, [descriptor()])

    def create(desc, warmup):
        assert not dispatch.in_target_full_capture()
        return lambda mode: call_reader(max_seq=32768)

    try:
        unrelated = manager_of(ModelCudaGraphManager, [descriptor()],
                               arch="HYV4FlashVLForConditionalGeneration")
        CudaGraphManager.capture(unrelated, create)
        assert records == []
        CudaGraphManager.capture(manager, create)
    finally:
        receipt.setLevel(original_level)
    assert not dispatch.in_target_full_capture()
    assert [record.name for record in records] == [receipt.name] * 2
    assert 'manager receipt' in records[0].getMessage()
    assert 'admitted=True' in records[0].getMessage()
    assert 'FULL descriptor receipt' in records[1].getMessage()


def test_real_mrv2_gather_and_full_compatibility_for_placeholder_extend(call_reader):
    # One real prompt token plus three placeholder drafts presents the same
    # query width as a true verify. Use Core's actual gather and key predicate.
    model = model_with_reader(call_reader)
    req_states = SimpleNamespace(
        req_id_to_index={"req": 0},
        prefill_len=SimpleNamespace(np=np.array([276])),
        num_computed_prefill_tokens=np.array([275]),
    )
    runner = SimpleNamespace(
        model=model, req_states=req_states, pcp_manager=None, use_pp=False,
        adaptive_verification=None, decode_query_len=4,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE),
    )
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"req": 4}, total_num_scheduled_tokens=4,
        scheduled_spec_decode_tokens={"req": [-1, -1, -1]},
    )
    state, uniform = GPUModelRunner.gather_batch_req_state(runner, scheduler_output, False)
    assert state.has_prefill and state.prefill_runs_as_decode_np.tolist() == [True]
    assert uniform is None and state.decode_graph_eligible is False
    for desc in (descriptor(), descriptor(uniform=None, maximum=4)):
        assert dispatch_cpu(desc, uniform, None).cg_mode != CUDAGraphMode.FULL

    req_states.num_computed_prefill_tokens[0] = 276
    state, uniform = GPUModelRunner.gather_batch_req_state(runner, scheduler_output, False)
    assert not state.has_prefill and state.decode_graph_eligible and uniform == 4
    assert dispatch_cpu(descriptor(), uniform, 4).cg_mode == CUDAGraphMode.FULL


@pytest.mark.parametrize('heads,kv_heads,dim,width,lengths,eligible', [
    (16, 2, 256, 4, [4], False),
    (4, 1, 256, 4, [4], True),
    (8, 1, 256, 8, [8], True),
    (8, 1, 256, 4, [4] * 33, False),
    (8, 1, 256, 3, [3] * 43, False),
    (8, 1, 256, 4, [4] * 48, False),
    (8, 1, 256, 4, [4] * 64, False),
    (8, 1, 256, 4, [4] * 64 + [1], True),
    (8, 1, 256, 4, [4] * 65, True),
    (8, 1, 256, 4, [4] * 32, False),
    (8, 1, None, 4, [4], True),
])
def test_actual_core_preserves_full_outside_reader_admission(
    call_reader, heads, kv_heads, dim, width, lengths, eligible,
):
    model = model_with_reader(call_reader)
    impl = call_reader.layer.impl
    impl.num_heads, impl.num_kv_heads = heads, kv_heads
    if dim is None:
        del impl.head_size
    else:
        impl.head_size = dim
    ids = [f'req-{i}' for i in range(len(lengths))]
    runner = SimpleNamespace(
        model=model, req_states=SimpleNamespace(
            req_id_to_index={key: i for i, key in enumerate(ids)},
            prefill_len=SimpleNamespace(np=np.full(len(ids), 276)),
            num_computed_prefill_tokens=np.full(len(ids), 275),
        ),
        pcp_manager=None, use_pp=False, adaptive_verification=None,
        decode_query_len=width,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE),
    )
    output = SimpleNamespace(
        num_scheduled_tokens=dict(zip(ids, lengths)),
        total_num_scheduled_tokens=sum(lengths),
        scheduled_spec_decode_tokens={key: [-1] * (n - 1) for key, n in zip(ids, lengths)},
    )
    state, uniform = GPUModelRunner.gather_batch_req_state(runner, output, False)
    from inspect import unwrap
    original_state, original_uniform = unwrap(GPUModelRunner.gather_batch_req_state)(
        runner, output, False,
    )
    for field in state._fields:
        if field != 'decode_graph_eligible':
            np.testing.assert_equal(getattr(state, field), getattr(original_state, field))
    assert state.prefill_runs_as_decode_np.all()
    assert state.decode_graph_eligible is eligible
    assert uniform == (original_uniform if eligible else None)
    count = sum(lengths)
    captured = ((count + 15) // 16) * 16 if count > 128 else count
    bounded = len(set(lengths)) != 1
    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=captured,
        num_reqs=(captured + width - 1) // width,
        uniform_token_count=None if bounded else width,
        max_query_len=width if bounded else None,
    )
    assert desc.num_reqs <= (64 if count <= 256 else 128)
    assert desc.num_tokens >= count
    manager = _captured_manager(desc, count)
    selected = manager.dispatch(len(ids), count, uniform, 0,
                                max_query_len=width if bounded else None)
    assert (selected.cg_mode == CUDAGraphMode.FULL) is eligible

    runner.req_states.num_computed_prefill_tokens[:] = 276
    generation, uniform = GPUModelRunner.gather_batch_req_state(runner, output, False)
    assert not generation.has_prefill and generation.decode_graph_eligible
    selected = manager.dispatch(len(ids), count, uniform, 0,
                                max_query_len=width if bounded else None)
    assert selected.cg_mode == CUDAGraphMode.FULL


@pytest.mark.parametrize('width', [None, True, 8])
def test_capture_rejects_missing_noninteger_or_long_decode_width(call_reader, width):
    manager = manager_of(ModelCudaGraphManager, [descriptor()])
    if width is None:
        del manager.decode_query_len
    else:
        manager.decode_query_len = width
    seen = []
    CudaGraphManager.capture(manager, lambda desc, warmup: lambda mode:
                             seen.append(call_reader(max_seq=32768)))
    assert seen == [8, 8]


def test_hisparse_live_counters_ignore_dummy_run(worker_seams):
    layer = object.__new__(provider.qsa.Qwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    host = Mock()
    layer.impl = SimpleNamespace(_hcu_hisparse=host)
    layer.layer_name = "qsa"
    runner = SimpleNamespace(
        original_state=(None, None),
        vllm_config=SimpleNamespace(additional_config={"hcu_qwen4_hisparse": {}}),
        compilation_config=SimpleNamespace(static_forward_context={"qsa": layer}),
    )
    GPUModelRunner.gather_batch_req_state(runner, object(), True)
    runner.cudagraph_manager = SimpleNamespace(graphs={})
    GPUModelRunner.gather_batch_req_state(runner, object(), False)
    host.begin_serving.assert_not_called()
    runner.cudagraph_manager.graphs[1] = object()
    for _ in range(2):
        GPUModelRunner.gather_batch_req_state(runner, object(), False)
    host.begin_serving.assert_called_once_with("qsa")
