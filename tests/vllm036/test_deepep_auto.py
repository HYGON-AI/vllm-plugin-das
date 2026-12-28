"""CPU manager, per-call snapshot and Core configuration contracts."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from hcu_vllm_das.moe import deepep_auto as candidate
from vllm.config import CUDAGraphMode, ParallelConfig
from vllm.forward_context import BatchDescriptor
from vllm.platforms.interface import Platform


def test_rdma_hint_checks_intermediate_capacities_not_only_final(monkeypatch):
    import deep_ep

    hints = {1: 1024, 2: -1024, 3: 4096}
    monkeypatch.setattr(deep_ep.Buffer, "get_low_latency_rdma_size_hint",
                        lambda **kwargs: hints[kwargs["num_max_dispatch_tokens_per_rank"]])
    with pytest.raises(ValueError, match="overflow at capacity 2"):
        candidate.validated_rdma_size_hint(3, 4096, 8, 256)


@pytest.mark.parametrize("hint", [0, -1, True, None, 2**64])
def test_rdma_hint_rejects_invalid_native_sizes(monkeypatch, hint):
    import deep_ep

    monkeypatch.setattr(deep_ep.Buffer, "get_low_latency_rdma_size_hint", lambda **kwargs: hint)
    with pytest.raises(ValueError, match="overflow"):
        candidate.validated_rdma_size_hint(1, 4096, 8, 256)


def test_rdma_hint_allows_realistic_sizes_above_two_gib(monkeypatch):
    import deep_ep

    monkeypatch.setattr(deep_ep.Buffer, "get_low_latency_rdma_size_hint",
                        lambda **kwargs: 2**31 + 4096 * kwargs["num_max_dispatch_tokens_per_rank"])
    assert candidate.validated_rdma_size_hint(512, 4096, 8, 256) == 2**31 + 4096 * 512


@pytest.mark.parametrize("mode,uniform,expected", [
    (CUDAGraphMode.FULL, True, True),
    (CUDAGraphMode.PIECEWISE, False, False),
    (CUDAGraphMode.PIECEWISE, True, False),
    (CUDAGraphMode.NONE, True, False),
    (CUDAGraphMode.NONE, False, False),
])
def test_forward_policy_does_not_guess_prefill_from_small_token_counts(mode, uniform, expected):
    context = SimpleNamespace(cudagraph_runtime_mode=mode,
                              batch_descriptor=BatchDescriptor(8, uniform=uniform))
    assert candidate.use_low_latency(context, 512) is expected


@pytest.mark.parametrize("descriptor", [None, BatchDescriptor(8, uniform=False)])
def test_full_graph_refuses_unknown_phase(descriptor):
    with pytest.raises(RuntimeError, match="uniform decode"):
        candidate.use_low_latency(SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.FULL, batch_descriptor=descriptor,
        ), 512)


def test_full_graph_checks_capacity_before_native_dispatch():
    with pytest.raises(ValueError, match="capacity"):
        candidate.use_low_latency(SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
            batch_descriptor=BatchDescriptor(513, uniform=True),
        ), 512)


def test_concrete_mode_required():
    with pytest.raises(ValueError, match="concrete"):
        candidate.use_low_latency(SimpleNamespace(
            cudagraph_runtime_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        ), 512)


@pytest.mark.parametrize('mode,requests,query_len,largest', [
    (CUDAGraphMode.FULL_AND_PIECEWISE, 64, 6, 512),
    (CUDAGraphMode.FULL_DECODE_ONLY, 32, 1, 64),
    (CUDAGraphMode.FULL_DECODE_ONLY, 32, 8, 512),
])
def test_core_filters_full_decode_candidates(mode, requests, query_len, largest):
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    capacity = requests * query_len
    manager = CudaGraphManager.__new__(CudaGraphManager)
    manager.compilation_config = SimpleNamespace(
        prefill_cudagraph_capture_token_sizes=[query_len, capacity, largest],
        max_cudagraph_capture_size=largest, max_decode_cudagraph_capture_tokens=None,
        decode_cudagraph_capture_request_sizes=[1, requests, requests + 1],
    )
    manager.cudagraph_mode = mode
    manager.max_num_reqs = requests
    manager.decode_query_len = query_len
    manager.decode_max_reqs = {query_len: requests}
    manager.decode_request_sizes = None
    manager.varlen_decode = False
    manager.lora_capture_cases = [0]
    manager.ubatch_runner = None
    manager.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=4096),
        speculative_config=None, cache_config=SimpleNamespace(use_kda_recoverssm=False),
    )
    manager._capture_descs = {}
    manager._decode_descs = {}
    manager._candidates = {}
    manager._init_candidates()
    full = manager._capture_descs[CUDAGraphMode.FULL]
    assert max(descriptor.num_tokens for descriptor in full) == capacity
    if mode == CUDAGraphMode.FULL_AND_PIECEWISE:
        piecewise = manager._capture_descs[CUDAGraphMode.PIECEWISE]
        assert max(descriptor.num_tokens for descriptor in piecewise) == largest
    for descriptor in full:
        context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL,
                                  batch_descriptor=BatchDescriptor(descriptor.num_tokens, uniform=True))
        assert candidate.use_low_latency(context, capacity, token_rows=descriptor.num_tokens)
    assert not candidate.use_low_latency(SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
        batch_descriptor=BatchDescriptor(largest, uniform=False),
    ), capacity, token_rows=largest)


def test_v2_full_capture_accepts_real_context_without_uniform_legacy_descriptor():
    from vllm.config import VllmConfig
    from vllm.forward_context import get_forward_context, set_forward_context

    config = VllmConfig()
    with set_forward_context(None, config, num_tokens=8,
                             cudagraph_runtime_mode=CUDAGraphMode.FULL):
        context = get_forward_context()
        assert context.batch_descriptor.num_tokens == 8
        assert not context.batch_descriptor.uniform
        assert candidate.use_low_latency(context, 512, token_rows=8,
                                         full_decode_only=True)
        with pytest.raises(RuntimeError, match="uniform decode"):
            candidate.use_low_latency(context, 512, token_rows=8)
        with pytest.raises(ValueError, match="capacity"):
            candidate.use_low_latency(context, 512, token_rows=513,
                                      full_decode_only=True)


def test_full_decode_contract_still_checks_descriptor_input_agreement():
    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL,
                              batch_descriptor=BatchDescriptor(8, uniform=True))
    with pytest.raises(ValueError, match="differ"):
        candidate.use_low_latency(context, 512, token_rows=16, full_decode_only=True)


def test_v2_full_capture_and_warmup_keep_ll_with_runtime_mode_none():
    from vllm.config import VllmConfig
    from vllm.forward_context import get_forward_context, set_forward_context
    from hcu_vllm_das.dsv4_graph import capture_scope

    config = VllmConfig()
    with capture_scope(CUDAGraphMode.FULL), set_forward_context(
            None, config, num_tokens=8, cudagraph_runtime_mode=CUDAGraphMode.NONE):
        context = get_forward_context()
        assert context.cudagraph_runtime_mode == CUDAGraphMode.NONE
        assert candidate.use_low_latency(context, 512, token_rows=8,
                                         full_decode_only=True)
    with set_forward_context(None, config, num_tokens=8):
        assert not candidate.use_low_latency(get_forward_context(), 512,
                                             token_rows=8, full_decode_only=True)


def test_real_core_config_accepts_auto_without_changing_ordinary_backends():
    from hcu_vllm_das.dsv4_config import publish_backend_choice
    from pydantic import TypeAdapter, ValidationError
    from vllm.engine.arg_utils import get_kwargs

    publish_backend_choice()
    assert ParallelConfig(all2all_backend="deepep_auto").all2all_backend == "deepep_auto"
    assert ParallelConfig().all2all_backend == "allgather_reducescatter"
    assert not hasattr(Platform, "get_custom_all2all_manager_cls")
    assert "deepep_auto" in get_kwargs(ParallelConfig)["all2all_backend"]["choices"]
    with pytest.raises(ValidationError):
        TypeAdapter(ParallelConfig).validate_python({"all2all_backend": "unknown_backend"})


def test_capture_factory_carries_descriptor_in_warmup_and_capture_and_resets():
    from hcu_vllm_das.dsv4_graph import capture_mode, scoped_factory

    seen = []

    def create(desc, warmup):
        def forward(mode):
            seen.append((warmup, mode, capture_mode()))
            if not warmup:
                raise ValueError("capture failure")
        return forward

    desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL)
    factory = scoped_factory(create)
    factory(desc, warmup=True)(CUDAGraphMode.NONE)
    assert capture_mode() is None
    with pytest.raises(ValueError, match="capture failure"):
        factory(desc, warmup=False)(CUDAGraphMode.NONE)
    assert capture_mode() is None
    assert seen == [(True, CUDAGraphMode.NONE, CUDAGraphMode.FULL),
                    (False, CUDAGraphMode.NONE, CUDAGraphMode.FULL)]


@pytest.mark.parametrize("mode", [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
def test_core_capture_recreates_scoped_forward_and_preserves_stream(monkeypatch, mode):
    from hcu_vllm_das.dsv4_graph import capture_mode
    from hcu_vllm_das.dsv4_runner import HcuV4GraphManager
    from vllm.v1.worker.gpu import cudagraph_utils as core

    desc = core.BatchExecutionDescriptor(mode, 8, 8 if mode == CUDAGraphMode.FULL else None)
    manager = HcuV4GraphManager.__new__(HcuV4GraphManager)
    manager.device, manager.pool, manager.vllm_config = object(), object(), object()
    manager.compilation_config, manager.max_num_reqs = object(), 8
    manager.ubatch_runner = manager._max_full_descs_to_capture = None
    manager._capture_mem_samples = None
    manager._capture_descs, manager.graphs = {mode: [desc]}, {}
    manager.use_breakable_cg = True

    stream = object()
    monkeypatch.setattr(core, "graph_capture", lambda device, stream: nullcontext(
        SimpleNamespace(stream=stream)))
    monkeypatch.setattr(core, "is_global_first_rank", lambda: False)
    monkeypatch.setattr(core, "descs_to_warm", lambda descs, *_: descs)
    monkeypatch.setattr(core, "current_stream", lambda: stream)
    monkeypatch.setattr(core, "capture_pool", lambda pool, config: nullcontext(pool))
    monkeypatch.setattr(core, "get_offloader", Mock())
    monkeypatch.setattr(core, "compilation_counter", SimpleNamespace(num_cudagraph_captured=0))
    cuda = Mock()
    cuda.graph.return_value = nullcontext()
    monkeypatch.setattr(core, "torch", SimpleNamespace(cuda=cuda))

    prepared, seen = [], []

    def create(descriptor):
        assert capture_mode() is None
        prepared.append(descriptor)
        generation = len(prepared)

        def forward(runtime_mode):
            seen.append((generation, runtime_mode, capture_mode()))

        return forward

    # Enter the real Core capture loop at ModelCudaGraphManager's super() call.
    super(core.ModelCudaGraphManager, manager).capture(create, stream=stream)
    assert manager.capture_stream is stream
    assert prepared == [desc, desc]
    assert seen == [(1, CUDAGraphMode.NONE, mode), (2, mode, mode)]
    assert capture_mode() is None


def test_runner_factory_does_not_rebind_core_manager_or_modify_core_method():
    from hcu_vllm_das.dsv4_runner import HcuV4GraphManager, HcuV4ModelRunner
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    original = GPUModelRunner.initialize_kv_cache
    private = HcuV4ModelRunner.initialize_kv_cache
    assert private.__code__ is original.__code__
    assert original.__globals__["ModelCudaGraphManager"] is ModelCudaGraphManager
    assert private.__globals__["ModelCudaGraphManager"] is HcuV4GraphManager


@pytest.mark.parametrize("group,enabled,custom", [
    ("ep:0", True, True), ("ep:0", False, False), ("tp:0", True, False),
])
def test_native_communicator_seam_preserves_backend_and_only_selects_ep(
        monkeypatch, group, enabled, custom):
    from hcu_vllm_das.moe import dsv4_communicator as communicator

    calls = []
    config = SimpleNamespace(parallel_config=SimpleNamespace(all2all_backend="deepep_auto"))
    monkeypatch.setattr(communicator, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(communicator, "get_all2all_manager_cls", lambda backend: "sample.Manager")
    manager = object()
    monkeypatch.setattr(communicator, "resolve_obj_by_qualname",
                        lambda path: lambda *args: manager)

    def initialize(self, *args, use_all2all):
        calls.append(use_all2all)
        self.cpu_group = args[0]
        self.is_ep_communicator = group.startswith("ep:")
        self.all2all_backend = "deepep_auto"
        self.use_all2all = self.is_ep_communicator and use_all2all
        self.all2all_manager = None

    monkeypatch.setattr(communicator.CudaCommunicator, "__init__", initialize)
    instance = communicator.HcuV4Communicator(object(), unique_name=group, use_all2all=enabled)
    assert calls == [False if custom else enabled]
    assert (instance.all2all_manager is manager) == custom
    assert config.parallel_config.all2all_backend == "deepep_auto"


def test_buffer_is_shared_and_live_dimensions_cannot_change():
    manager = candidate.DeepEPAutoAll2AllManager.__new__(candidate.DeepEPAutoAll2AllManager)
    manager._auto_buffer = manager._auto_dimensions = None
    with pytest.raises(RuntimeError, match="before HT"):
        manager.get_handle({})
    handle = object()
    dimensions = {"max_num_tokens_per_dp_rank": 512}
    parent = candidate.DeepEPLLAll2AllManager
    with patch.object(parent, "get_handle", return_value=handle) as allocate:
        assert manager.get_handle(dimensions) is handle
        assert manager.get_handle({}) is handle
        assert manager.get_handle(dict(dimensions)) is handle
        assert allocate.call_count == 1
        with pytest.raises(ValueError, match="dimensions"):
            manager.get_handle({"max_num_tokens_per_dp_rank": 1024})


def test_dispatch_uses_one_snapshot_for_prepare_expert_finalize():
    events = []

    class Kernel:
        can_overlap_shared_experts = True
        prepare_finalize = SimpleNamespace(topk_indices_dtype=lambda: "int64")
        fused_experts = object()

        def __init__(self, label):
            self.label = label

        def output_is_reduced(self):
            return True

        def apply(self, hidden, first, second, *args, **kwargs):
            events.extend((self.label, first, second))
            return self.label

    weights = SimpleNamespace(w1=object(), w2=object(), s1=object(), s2=object(),
                              validate=lambda *args: None)
    low = SimpleNamespace(w1=object(), w2=object())
    dispatcher = candidate.DeepEPAutoKernel(Kernel("ht"), Kernel("ll"), weights, low, 512)
    modes = [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.NONE]
    for mode in modes:
        context = SimpleNamespace(cudagraph_runtime_mode=mode,
                                  batch_descriptor=BatchDescriptor(8, uniform=True))
        with patch.object(candidate, "get_forward_context", return_value=context):
            assert dispatcher.apply(None, weights.w1, weights.w2) == ("ll" if mode == CUDAGraphMode.FULL else "ht")
    assert events == ["ll", low.w1, low.w2, "ht", weights.w1, weights.w2,
                      "ht", weights.w1, weights.w2]


class NativeBufferContract:
    def __init__(self):
        self.events = []

    def clean_low_latency_buffer(self, capacity, hidden, experts,
                                 quant_group_size=0, num_topk=8):
        self.events.append(("clean", capacity, hidden, experts,
                            quant_group_size, num_topk))

    def low_latency_dispatch(self, x, topk_idx, topk_weight, capacity, experts,
                             quant_type=2, quant_group_size=0, fp8_round_scale=False,
                             async_finish=False, return_recv_hook=True):
        self.events.append(("dispatch", topk_idx.shape[1]))
        return (None, None), None, ("handle",), None, lambda: None

    def low_latency_combine(self, x, topk_idx, topk_weights, handle,
                            async_finish=False, zero_copy=False,
                            return_recv_hook=True, out=None):
        raise AssertionError("This CPU contract does not execute transport")


@pytest.mark.parametrize("clean_before_dispatch", [False, True])
def test_auto_cleans_shared_ll_buffer_once_per_forward_with_actual_topk(clean_before_dispatch):
    import torch
    from hcu_vllm_das.moe.channel_fp8_prepare import HcuChannelFP8LLPrepareAndFinalize
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

    buffer = NativeBufferContract()
    layers = [HcuChannelFP8LLPrepareAndFinalize(
        buffer, 2, 8, use_fp8_dispatch=True,
        clean_before_dispatch=clean_before_dispatch,
    ) for _ in range(2)]
    hidden = torch.zeros(1, 4096, dtype=torch.bfloat16)
    ids = torch.arange(6).view(1, 6)
    weights = torch.full((1, 6), 1 / 6, dtype=torch.float32)
    quant = FusedMoEQuantConfig.make(torch.float8_e4m3fn,
                                    per_act_token_quant=True, per_out_ch_quant=True,
                                    is_scale_swizzled=False)
    for _ in range(2):
        with set_forward_context(None, VllmConfig(), num_tokens=1):
            for layer in layers:
                layer.prepare_async(hidden, weights, ids, 256, None, False, quant)
    expected = [("dispatch", 6), ("dispatch", 6)]
    if clean_before_dispatch:
        expected.insert(0, ("clean", 2, 4096, 256, 0, 6))
    assert buffer.events == expected * 2


def test_auto_rejects_cleanup_abi_without_dispatch_topk():
    from hcu_vllm_das.moe.channel_fp8_prepare import (
        ChannelFP8PrepareError, HcuChannelFP8LLPrepareAndFinalize,
    )

    class LegacyBuffer(NativeBufferContract):
        def clean_low_latency_buffer(self, capacity, hidden, experts, quant_group_size=0):
            raise AssertionError("An incompatible cleanup ABI must not execute")

    with pytest.raises(ChannelFP8PrepareError, match="top-k-aware"):
        HcuChannelFP8LLPrepareAndFinalize(LegacyBuffer(), 2, 8,
                                         clean_before_dispatch=True)


@pytest.fixture
def packed_worker(monkeypatch):
    from hcu_adapter.bridges.vllm_model_load import POST_MODEL_LOAD_WORKER
    from vllm import config

    cfg = SimpleNamespace(parallel_config=SimpleNamespace(
        worker_cls=POST_MODEL_LOAD_WORKER, distributed_executor_backend="mp",
        enable_elastic_ep=False,
    ))
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: cfg)


@pytest.mark.parametrize("requested,effective", [
    ("round_robin", "round_robin"),
    ("round_robin", "linear"),
    ("linear", "round_robin"),
])
def test_channel_fp8_auto_rejects_non_linear_placement_before_prepare(requested, effective, packed_worker):
    from hcu_vllm_das.quantization.channel_fp8_moe import HcuDSV41ChannelFP8MoEMethod

    config = SimpleNamespace(parallel_config=SimpleNamespace(expert_placement_strategy=requested))
    method = SimpleNamespace(_config=config, moe=None, _backend_mode="auto", _packed=None)
    layer = SimpleNamespace(expert_placement_strategy=effective)
    with pytest.raises(ValueError, match="expert_placement_strategy=linear"):
        HcuDSV41ChannelFP8MoEMethod.process_weights_after_loading(method, layer)
    assert method._packed is None


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("tokens", [None, 5, 7])
@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY])
def test_auto_build_preserves_unswizzled_channel_scales_for_both_delegates(monkeypatch, tokens, mode, inplace, packed_worker):
    import torch
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig,
    )
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from hcu_vllm_das.moe.channel_fp8_prepare import _check_quant_config
    from hcu_vllm_das.moe import channel_fp8_prepare, channel_fp8_runtime
    from vllm.model_executor.layers.fused_moe import modular_kernel
    from vllm.v1.worker.workspace import WorkspaceManager
    from hcu_vllm_das.quantization.channel_fp8_moe import HcuDSV41ChannelFP8MoEMethod

    parallel = FusedMoEParallelConfig(
        tp_size=1, pcp_size=1, dp_size=8, ep_size=8, tp_rank=0, pcp_rank=0,
        dp_rank=0, ep_rank=0, sp_size=1, use_ep=True,
        all2all_backend="deepep_auto", enable_eplb=False,
    )
    moe = FusedMoEConfig(
        num_experts=256, experts_per_token=6, hidden_dim=4096,
        intermediate_size=2048, num_local_experts=32, num_logical_experts=256, max_num_tokens=8192,
        activation=MoEActivation.SILU, device="cpu", routing_method=None,
        moe_parallel_config=parallel, in_dtype=torch.bfloat16, moe_backend="deep_gemm",
    )
    config = SimpleNamespace(
        use_v2_model_runner=True, parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, decode_context_parallel_size=1, enable_dbo=False,
            expert_placement_strategy="linear",
        ), compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            cudagraph_capture_sizes=[1, 32, 64 * (1 + (tokens or 0))],
        ), offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0),
            prefetch=SimpleNamespace(offload_group_size=0),
        ), scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=8192),
        speculative_config=None if tokens is None else SimpleNamespace(num_speculative_tokens=tokens),
    )
    layer = SimpleNamespace(
        w13_weight=(torch.arange(8192).remainder(251).to(torch.uint8)
                    .view(torch.float8_e4m3fn).reshape(1, 128, 64)),
        w2_weight=(torch.arange(4096).remainder(239).to(torch.uint8)
                   .view(torch.float8_e4m3fn).reshape(1, 64, 64)),
        w13_weight_scale=torch.full((1, 128, 1), 2.0),
        w2_weight_scale=torch.full((1, 64, 1), 3.0),
        swiglu_limit=10.0, _expert_routing_tables=lambda: None, expert_placement_strategy="linear",
    )
    method = SimpleNamespace(_config=config, moe=moe, _backend_mode="auto", _packed=None)
    method.get_fused_moe_quant_config = lambda target: (
        HcuDSV41ChannelFP8MoEMethod.get_fused_moe_quant_config(method, target)
    )
    buffer = object()
    prepare = SimpleNamespace(buffer=buffer, num_dispatchers=lambda: 8)
    monkeypatch.setattr(channel_fp8_prepare, "make_channel_prepare", lambda *args, **kwargs: prepare)
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        setattr(layer, name, torch.nn.Parameter(getattr(layer, name), requires_grad=False))
    original = [tensor.view(torch.uint8).clone()
                for tensor in (layer.w13_weight, layer.w2_weight)]
    observed = []

    def native_pack(weight, layout):
        index = len(observed) % 2
        if not inplace:
            weight = weight.clone()
        raw_bytes = weight.view(torch.uint8)
        # Both delegates must start from the checkpoint, not the other layout.
        assert torch.equal(raw_bytes, original[index])
        observed.append((layout, weight.untyped_storage().data_ptr()))
        raw_bytes.copy_(raw_bytes.flatten().roll(3 if layout == "masked" else 1)
                        .reshape(raw_bytes.shape))
        e, n, k = weight.shape
        return weight.view(channel_fp8_runtime._physical_shape(e, n, k, 6))

    monkeypatch.setattr(channel_fp8_runtime, "_provider_pack", native_pack)
    monkeypatch.setattr(candidate, "ChannelFP8AutoKernel", lambda *args, **kwargs: args)
    monkeypatch.setattr(modular_kernel, "FusedMoEKernel", lambda prepare, expert: expert)
    workspace = WorkspaceManager(torch.device("meta"))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(channel_fp8_runtime, "current_workspace_manager", lambda: workspace)
    HcuDSV41ChannelFP8MoEMethod.process_weights_after_loading(method, layer)
    assert method.moe_kernel[4] == 64 * (1 + (tokens or 0))
    assert workspace._current_workspaces[0].numel() == 6272 * 1024**2
    workspace.lock()
    counts = torch.tensor([65536] * 6 + [0] * 26)
    w13, w2, _ = method.moe_kernel[0].workspace_shapes(
        65536, 4096, 4096, 6, 256, 32, SimpleNamespace(expert_num_tokens_cpu=counts), moe.activation,
    )
    workspace.get_simultaneous((w13, moe.in_dtype), (w2, moe.in_dtype))
    for expert in method.moe_kernel[:2]:
        quant = expert.quant_config
        _check_quant_config(quant)
        assert not quant.is_scale_swizzled
        assert quant.gemm1_clamp_limit == 10.0
        assert quant.w1_scale is expert.packed.s1
        assert quant.w2_scale is expert.packed.s2
    ht, ll = (expert.packed for expert in method.moe_kernel[:2])
    assert method._packed is method.moe_kernel[2] is ht
    assert [layout for layout, _ in observed] == ["masked", "masked", "contiguous", "contiguous"]
    for i, name in enumerate(("w1", "w2")):
        high, low = getattr(ht, name), getattr(ll, name)
        assert high.untyped_storage().data_ptr() != low.untyped_storage().data_ptr()
        assert (high.untyped_storage().data_ptr() == observed[2 + i][1]) is inplace
        assert torch.equal(high.view(torch.uint8).flatten(), original[i].flatten().roll(1))
        assert torch.equal(low.view(torch.uint8).flatten(), original[i].flatten().roll(3))
    for name, value in (("s1", 2.0), ("s2", 3.0)):
        high, low = getattr(ht, name), getattr(ll, name)
        assert high.untyped_storage().data_ptr() != low.untyped_storage().data_ptr()
        assert torch.all(high == value) and torch.all(low == value)
    ht.validate(layer.w13_weight, layer.w2_weight,
                layer.w13_weight_scale, layer.w2_weight_scale)
    ll.validate(ll.w1, ll.w2, ll.s1, ll.s2)
    HcuDSV41ChannelFP8MoEMethod.process_weights_after_loading(method, layer)
    assert len(observed) == 4
