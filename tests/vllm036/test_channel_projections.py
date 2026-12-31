# SPDX-License-Identifier: Apache-2.0
"""Check the target and draft streams independently of filesystem shard order."""
import pytest
import torch

from hcu_vllm_das.quantization.channel_projections import ChannelProjections, dense_channel_projections


def convert(items, draft=False):
    return list(dense_channel_projections(items, draft=draft, dtype=torch.bfloat16))


@pytest.mark.parametrize("draft,projection,head", [
    (False, "layers.3.attn.wo_a", "head"),
    (True, "mtp.0.attn.wo_a", "mtp.2.markov_head.head"),
])
@pytest.mark.parametrize("suffix", ["weight_scale_inv", "weight_scale", "scale"])
def test_interleaved_scales_and_mixed_projection_storage(draft, projection, head, suffix):
    value = torch.arange(-6, 6).reshape(4, 3).to(torch.float8_e4m3fn)
    scale = torch.tensor([0.25, 2., 1.5, 0.5])
    dense = torch.ones(3, 4, dtype=torch.bfloat16)
    dense_key = ("mtp.1" if draft else "layers.4") + ".attn.wo_a.weight"
    other = "head.weight" if draft else "mtp.2.markov_head.head.weight"
    result = dict(convert(iter([
        (projection + "." + suffix, scale[:, None]),
        (head + ".weight", value),
        (dense_key, dense),
        (other, value),
        ("layers.3.attn.wq_a.weight", value),
        (projection + ".weight", value),
        (head + "." + suffix, scale.flip(0)),
    ]), draft))
    assert len(result) == 5
    assert result[dense_key] is dense
    assert result[other] is result["layers.3.attn.wq_a.weight"] is value
    for name, factor in ((projection, scale), (head, scale.flip(0))):
        output = result[name + ".weight"]
        expected = (value.float() * factor[:, None]).bfloat16()
        assert output.dtype == expected.dtype and torch.equal(output, expected)


def test_projection_conversion_spans_chunks_without_mutating_storage():
    value = torch.ones(4097, 3).to(torch.float8_e4m3fn)
    scale = torch.arange(1, 4098, dtype=torch.float32)
    result, = convert([("head.weight", value), ("head.weight_scale_inv", scale)])
    assert result[0] == "head.weight"
    assert torch.equal(result[1], scale[:, None].expand(-1, 3).bfloat16())
    assert torch.all(value.float() == 1)


def test_partial_pairs_cannot_leak_into_another_load():
    weight = ("head.weight", torch.ones(2, 3).to(torch.float8_e4m3fn))
    scale = ("head.weight_scale_inv", torch.ones(2, 1))
    for half in (weight, scale):
        with pytest.raises(ValueError, match="Incomplete"):
            convert([half])
        with pytest.raises(ValueError, match="duplicate"):
            convert([half, half])
    with pytest.raises(ValueError, match="duplicate"):
        convert([weight, scale, scale])
    with pytest.raises(ValueError, match="unexpected scale"):
        convert([scale, ("head.weight", torch.ones(2, 3, dtype=torch.bfloat16))])
    assert len(convert([weight, scale])) == 1


@pytest.mark.parametrize("invalid", [torch.ones(1), torch.ones(2, 2),
                                     torch.ones(2, dtype=torch.bfloat16)])
def test_reject_non_channel_scale(invalid):
    value = torch.ones(2, 3).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="one FP32 scale per row"):
        convert([("head.weight", value), ("head.weight_scale_inv", invalid)])


def _projection_model(monkeypatch, draft):
    if draft:
        from hcu_vllm_das.models.dsv41_dspark import HcuDSparkDeepseekV41ForCausalLM as model
    else:
        from hcu_vllm_das.models.v41_pcp import HcuV41PcpForCausalLM as model

    obj = model.__new__(model)
    torch.nn.Module.__init__(obj)
    monkeypatch.setattr(model.__bases__[0], "load_weights", lambda self, weights: weights)
    return obj


@pytest.mark.parametrize("draft", [False, True])
def test_projection_conversion_precedes_core_mapping_only_on_channel_route(monkeypatch, draft):
    obj = _projection_model(monkeypatch, draft)
    head = "mtp.0.markov_head.head" if draft else "head"
    value = torch.ones(2, 3).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.5], [2.]])
    raw = [(head + ".weight_scale_inv", scale), (head + ".weight", value)]
    assert obj.load_weights(raw) is raw
    obj._hcu_channel_projections = ChannelProjections(obj, draft=draft, dtype=torch.bfloat16)
    result, = obj.load_weights(iter(raw))
    assert result[0] == head + ".weight"
    assert torch.equal(result[1], scale.expand(-1, 3).bfloat16())


@pytest.mark.parametrize("draft,base", [
    (False, "head"), (False, "layers.3.attn.wo_a"),
    (True, "mtp.2.markov_head.head"), (True, "mtp.0.attn.wo_a"),
])
@pytest.mark.parametrize("scale_first", [False, True])
def test_packed_projection_update_reuses_receive_buffer(monkeypatch, draft, base, scale_first):
    from vllm.distributed.weight_transfer.packed_tensor import _Unpacker

    obj = _projection_model(monkeypatch, draft)
    obj._hcu_channel_projections = ChannelProjections(obj, draft=draft, dtype=torch.bfloat16)
    update = obj._hcu_ple_weight_update
    value = torch.arange(-16, 16).reshape(8, 4).to(torch.float8_e4m3fn)
    scale = torch.arange(1, 9, dtype=torch.float32)[:, None]
    pair = [(base + ".weight", value), (base + ".weight_scale_inv", scale)]
    if scale_first:
        pair.reverse()
    # Two aligned 32-byte tensors. Reuse one receive buffer across callbacks.
    wire = torch.cat([t.view(torch.uint8).flatten() for _, t in pair])
    for size in (32, 64):
        update("start")
        unpacker = _Unpacker(size, views=True)
        unpacker.feed([name for name, _ in pair], [(t.shape, t.dtype) for _, t in pair])
        buf = torch.empty(size, dtype=torch.uint8)
        for offset in range(0, 64, size):
            chunk = unpacker.next_chunk()
            assert chunk.nbytes == size
            buf.copy_(wire[offset:offset + size])
            items = unpacker.unpack(buf, chunk.pieces)
            assert len(items) == size // 32
            loaded = list(obj.load_weights(items))
            buf.zero_()
            if offset + size < 64:
                assert not loaded
        update("validate")
        update("end")
        (name, result), = loaded
        assert name == base + ".weight"
        assert result.dtype == torch.bfloat16
        assert torch.equal(result, (value.float() * scale).bfloat16())


@pytest.mark.parametrize("draft", [False, True])
def test_projection_update_validate_abort_and_retry(monkeypatch, draft):
    obj = _projection_model(monkeypatch, draft)
    obj._hcu_channel_projections = ChannelProjections(obj, draft=draft, dtype=torch.bfloat16)
    update = obj._hcu_ple_weight_update
    base = "mtp.0.attn.wo_a" if draft else "head"
    weight = (base + ".weight", torch.ones(2, 3).to(torch.float8_e4m3fn))
    scale = (base + ".scale", torch.tensor([2., 3.]))
    for half in (weight, scale):
        update("start")
        assert not list(obj.load_weights([half]))
        with pytest.raises(ValueError, match="Incomplete"):
            update("validate")
        update("abort")
    for first in ([weight], [weight, scale]):
        update("start")
        list(obj.load_weights(first))
        with pytest.raises(ValueError, match="duplicate"):
            list(obj.load_weights([weight]))
        update("abort")
    update("start")
    assert not list(obj.load_weights([scale]))
    (name, result), = obj.load_weights([weight])
    update("validate")
    update("end")
    assert name == weight[0]
    assert torch.equal(result, scale[1][:, None].expand(2, 3).bfloat16())
    with pytest.raises(ValueError, match="Incomplete"):
        list(obj.load_weights([weight]))


def test_draft_head_aliases_cannot_pair_or_overwrite_one_another():
    first = "mtp.0.markov_head.head"
    last = "mtp.2.markov_head.head"
    weight = torch.ones(2, 3).to(torch.float8_e4m3fn)
    scale = torch.ones(2)
    with pytest.raises(ValueError, match="Incomplete"):
        convert([(first + ".weight", weight), (last + ".scale", scale)], draft=True)
    with pytest.raises(ValueError, match="duplicate"):
        convert([(first + ".weight", weight), (first + ".scale", scale),
                 (last + ".weight", weight), (last + ".scale", scale)], draft=True)


@pytest.mark.parametrize("base", ["head", "layers.0.attn.wo_a"])
@pytest.mark.parametrize("scale_first", [False, True])
def test_target_load_plan_pairs_and_reuses_direct_entries(monkeypatch, base, scale_first):
    """Bake the real 0.36 NCCL plan before the Worker starts collecting pairs."""
    from types import SimpleNamespace as NS

    from vllm.distributed.weight_transfer import nccl_engine as nccl
    from vllm.model_executor.model_loader import utils
    from vllm.model_executor.model_loader.reload import direct, lifecycle

    model = _projection_model(monkeypatch, False)
    model._hcu_channel_projections = ChannelProjections(model, draft=False, dtype=torch.bfloat16)
    key = base + ".weight"
    scale_key = base + ".weight_scale_inv"
    names = {key: "projection", "norm.weight": "norm"}
    for name in names.values():
        model.register_parameter(name, torch.nn.Parameter(
            torch.zeros(2, 3, dtype=torch.bfloat16), requires_grad=False))

    def load(self, weights):
        loaded = set()
        for name, weight in weights:
            getattr(self, names[name]).copy_(weight)
            loaded.add(names[name])
        return loaded

    monkeypatch.setattr(type(model).__bases__[0], "load_weights", load)
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)
    monkeypatch.setattr(utils, "process_weights_after_loading", lambda *args: None)
    monkeypatch.setattr(nccl, "worker_init_process_group", lambda *args: NS())
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    direct.track_loaded_params(model)
    direct.record_checkpoint_layout(model)
    cfg = NS(model_config=NS(dtype=torch.bfloat16), parallel_config=NS())
    engine = nccl.NCCLWeightTransferEngine(NS(backend="nccl"), cfg, torch.device("cpu"), model)
    metadata = [(key, "float8_e4m3fn", [2, 3]), (scale_key, "float32", [2, 1])]
    if scale_first:
        metadata.reverse()
    metadata.append(("norm.weight", "bfloat16", [2, 3]))
    engine.init_transfer_engine(nccl.NCCLWeightTransferInitInfo(
        master_address="localhost", master_port=12345, rank_offset=1, world_size=2,
        use_load_plan=True, metadata=metadata))
    previous = None
    for step in (1, 2):
        before = model.projection.clone()
        engine.start_weight_update()
        plan = engine._plan
        assert plan is not None and (previous is None or plan is previous)
        assert plan.get_dest(key) is None and plan.get_dest(scale_key) is None
        assert plan.get_dest("norm.weight")
        assert torch.equal(model.projection, before)
        model._hcu_ple_weight_update("start")
        tensors = {key: torch.arange(-3, 3).view(2, 3).to(torch.float8_e4m3fn),
                   scale_key: torch.tensor([[0.25], [2.]]) * step,
                   "norm.weight": torch.full((2, 3), step, dtype=torch.bfloat16)}
        for name, dtype, shape in metadata:
            tensor = tensors[name]
            engine.model_update_group.broadcast = lambda buf, t=tensor, **kw: buf.copy_(t)
            engine.receive_weights(nccl.NCCLWeightTransferUpdateInfo(
                names=[name], dtype_names=[dtype], shapes=[shape]))
        model._hcu_ple_weight_update("validate")
        engine.finish_weight_update()
        model._hcu_ple_weight_update("end")
        assert torch.equal(model.projection, (tensors[key].float() * tensors[scale_key]).bfloat16())
        assert torch.equal(model.norm, tensors["norm.weight"])
        previous = plan


@pytest.mark.parametrize("draft,planned", [(False, False), (True, False), (False, True)])
def test_worker_unpacked_projection_abort_and_reload(monkeypatch, draft, planned):
    """Run the Worker, unpacked NCCL callbacks and native head loaders on CPU."""
    from contextlib import ExitStack
    from types import SimpleNamespace as NS

    from hcu_adapter.bridges import vllm_worker
    from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferEngine
    from vllm.model_executor.model_loader import utils
    from vllm.model_executor.model_loader.reload import direct, lifecycle
    from vllm.v1.worker import extensible_kv_cache as kv

    # Keep the real model load_weights and mapper. Only materialize the head.
    if draft:
        from hcu_vllm_das.models.dsv41_dspark import HcuDSparkDeepseekV41ForCausalLM as cls
        raw, key = "mtp.2.markov_head.head", "model.markov_head.markov_w2.weight"
    else:
        from hcu_vllm_das.models.v41_pcp import HcuV41PcpForCausalLM as cls
        from vllm.models.deepseek_v41.amd.vl_model import _make_deepseek_v4_vl_weights_mapper
        raw, key = "head", "language_model.lm_head.weight"
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    head = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
    head.weight.detach().zero_()
    if draft:
        model.config = NS(n_routed_experts=1)
        model.quant_config = None
        model.use_mega_moe = model.pad_shared_expert = False
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList()
        model.model.markov_head = torch.nn.Module()
        model.model.markov_head.markov_w2 = head
    else:
        model.hf_to_vllm_mapper = _make_deepseek_v4_vl_weights_mapper("fp8", "weight_scale_inv")
        model.language_model = torch.nn.Module()
        model.language_model.lm_head = head
    model._hcu_channel_projections = ChannelProjections(model, draft=draft, dtype=torch.bfloat16)
    direct.track_loaded_params(model)
    direct.record_checkpoint_layout(model)
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)
    monkeypatch.setattr(utils, "process_weights_after_loading", lambda *args: None)

    # Exercise Core's actual KV loan under simulated device memory pressure.
    events = []
    cache = NS(buffer=NS(physical_bytes=4096), torch_memory_limit=1024,
               release_physical=lambda: events.append("release"),
               recommit=lambda: events.append("recommit"))
    cache.set_torch_memory_limit = lambda limit: setattr(cache, "torch_memory_limit", limit)
    monkeypatch.setattr(kv, "current_platform", NS(free_device_memory=lambda: 0))
    monkeypatch.setattr(kv, "max_layer_reload_bytes", lambda model: 1024)
    monkeypatch.setattr(kv, "has_kv_transfer_group", lambda: False)
    for name in ("memory_reserved", "memory_allocated", "empty_cache", "synchronize", "current_stream"):
        monkeypatch.setattr(torch.accelerator, name, lambda: 0)
    monkeypatch.setattr(vllm_worker, "_check_optimized_owners", lambda: None)

    target = torch.nn.Module() if draft else model
    worker = object.__new__(vllm_worker.Worker)
    worker.speculative_config = NS(draft_model_config=NS(), prefill_context_kv_only=False) if draft else None
    cfg = worker.vllm_config = NS(
        parallel_config=NS(), model_config=NS(dtype=torch.bfloat16),
        speculative_config=worker.speculative_config, weight_transfer_config=NS(backend="nccl"),
        load_config=NS(load_format="auto"),
    )
    worker.model_runner = NS(get_model=lambda: target, get_draft_model=lambda: model,
                             extensible_kv_cache=cache,
                             on_target_weights_replaced=lambda: events.append("replaced"))
    worker._weight_update_active = worker._weight_update_is_draft = False
    worker._incomplete_weight_updates = set()
    worker._kv_cache_reclaimable = True
    worker._weight_update_kv_cache_loan = ExitStack()
    engine = worker.weight_transfer_engine = NCCLWeightTransferEngine(
        cfg.weight_transfer_config, cfg, torch.device("cpu"), target
    )
    if planned:
        from vllm.distributed.weight_transfer import nccl_engine as nccl

        monkeypatch.setattr(nccl, "worker_init_process_group", lambda *args: NS())
        engine.init_transfer_engine(nccl.NCCLWeightTransferInitInfo(
            master_address="localhost", master_port=12345, rank_offset=1, world_size=2,
            use_load_plan=True, metadata=[
                (raw + ".weight", "float8_e4m3fn", [2, 3]),
                (raw + ".weight_scale_inv", "float32", [2, 1]),
            ]))
    start = worker.start_draft_weight_update if draft else worker.start_weight_update

    def receive(suffix, tensor):
        engine.model_update_group = NS(broadcast=lambda buf, **kwargs: buf.copy_(tensor))
        worker.update_weights(dict(names=[raw + suffix], dtype_names=[str(tensor.dtype).split(".")[-1]],
                                   shapes=[list(tensor.shape)]))

    start()
    first_plan = engine._plan
    assert (first_plan is not None) == planned
    assert engine.model is model and cache.torch_memory_limit is None
    receive(".weight_scale_inv", torch.ones(2, 1))
    with pytest.raises(ValueError, match="Incomplete"):
        worker.finish_weight_update()
    assert events == ["release", "recommit"]
    assert cache.torch_memory_limit == 1024 and engine.model is target
    assert worker._incomplete_weight_updates == {draft} and not worker._weight_update_active
    assert not head.weight.count_nonzero()

    events.clear()
    start()
    assert engine._plan is first_plan
    value = torch.arange(-3, 3).reshape(2, 3).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.25], [2.]])
    receive(".weight", value)
    assert not head.weight.count_nonzero()
    receive(".weight_scale_inv", scale)
    worker.finish_weight_update()
    assert events == ["release", "recommit"] + ([] if draft else ["replaced"])
    assert cache.torch_memory_limit == 1024 and engine.model is target
    assert not worker._incomplete_weight_updates and not worker._weight_update_active
    assert model._required_params == {key}
    assert torch.equal(head.weight, (value.float() * scale).bfloat16())
