"""CPU contracts for the PCP4 and PCP8 DeepGEMM W4A8 MegaMoE provider."""
from types import SimpleNamespace as NS
import pytest
import torch
from hcu_vllm_das.moe import dsv41_w4a8_megamoe as w4

def test_ct_nibbles_across_int32_sign_bit(monkeypatch):
    import deepgemm
    monkeypatch.setattr(deepgemm, "pack_w4a8_moe_hipc_weight", lambda x: x)
    words = torch.tensor([0x76543210, -0x1234568], dtype=torch.int32)
    assert w4.pack_ct_hipc(words.view(1, 1, 2)).view(torch.uint8).flatten().tolist() == [
        0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67]


@pytest.mark.parametrize("rows", [0, 1, 5])
def test_uneven_local_batch_launches_clamped_w4a8(monkeypatch, rows):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    q = torch.arange(rows * 8, dtype=torch.int8).view(rows, 8)
    sf = torch.arange(1, rows + 1, dtype=torch.float).view(rows, 1)
    def stage(buf, x, ids, weights):
        assert x.shape == (rows, 8) and rows
        buf.x[:rows].copy_(q)
        buf.x_sf[:rows].copy_(sf.flatten())
        buf.topk_idx[:rows].copy_(ids)
        buf.topk_weights[:rows].copy_(weights)
    monkeypatch.setattr(w4, "stage_ct_w4a8", stage)
    x = torch.zeros(rows, 8, dtype=torch.bfloat16)
    ids = torch.arange(rows * 2).reshape(rows, 2) % 4
    weights = torch.full((rows, 2), .25)
    calls = []
    ex = object.__new__(w4.W4A8MegaExperts)
    ex.moe_config = NS(hidden_dim=8, experts_per_token=2)
    ex.quant_config = NS(gemm1_clamp_limit=10.)
    ex.l1 = ex.l2 = (object(), object())
    ex.buffer = NS(x=torch.zeros(6, 8, dtype=torch.int8), x_sf=torch.zeros(6),
                   num_max_tokens_per_rank=6, topk_idx=torch.full((6, 2), -1),
                   topk_weights=torch.zeros(6, 2), buffer=object(), local_buffer=object(),
                   handle=NS(buffer_ptrs=[1], signal_ptrs=[2]),
                   group=NS(rank=lambda: 0), num_experts=4, num_topk=2)
    ex.mega = NS(fp8_mega_moe=lambda *args, **kwargs: calls.append((args, kwargs)))
    out = torch.empty_like(x)
    ex.run(out, x, ids, weights)
    assert len(calls) == 1
    args, kw = calls[0]
    assert args[0].shape == out.shape and args[0].data_ptr() == out.data_ptr()
    assert args[1:] == (ex.l1, ex.l2, ex.buffer)
    assert kw == {"mode": "w4a8", "activation_clamp": 10.}
    assert torch.equal(ex.buffer.x[:rows], q)
    assert torch.equal(ex.buffer.x_sf[:rows], sf.flatten())
    assert torch.equal(ex.buffer.topk_idx[:rows], ids)
    assert torch.equal(ex.buffer.topk_weights[:rows], weights)
    assert torch.all(ex.buffer.topk_idx[rows:] == -1)


@pytest.mark.parametrize("pcp,method_name", [
    (4, "HcuDSV41PCP4W4A8MegaMoEMethod"), (8, "HcuDSV41W4A8MegaMoEMethod"),
])
def test_registered_ct_config_routes_w4a8_megamoe(monkeypatch, pcp, method_name):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from hcu_vllm_das import ct_w4a8_activation
    from hcu_vllm_das.quantization import ct_w4a8
    monkeypatch.setattr(ct_w4a8_activation, "check_health", lambda: None)
    monkeypatch.setattr(ct_w4a8, "get_current_vllm_config",
                        lambda: NS(kernel_config=NS(moe_backend="deep_gemm_mega_moe")))
    config = object.__new__(ct_w4a8.HcuDSV41CTW4A8Config)
    config.target_scheme_map = {}
    weights = dict(type="int", num_bits=4, symmetric=True, strategy="channel")
    activations = dict(type="int", num_bits=8, symmetric=True, strategy="token", dynamic=True)
    scheme = dict(weights=weights, input_activations=activations, format="pack-quantized")
    monkeypatch.setattr(config, "get_scheme_dict", lambda *args: scheme)
    layer = object.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = NS(moe_backend="deep_gemm_mega_moe", pcp_size=pcp, ep_size=pcp)
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = "gate_proj", "up_proj", "down_proj"
    calls = []
    expected = object()
    def construct(*args):
        calls.append(args)
        return expected
    monkeypatch.setattr(w4, method_name, construct)
    assert config.get_quant_method(layer, "model.layers.0.mlp.experts") is expected
    assert calls == [(weights, activations, layer.moe_config, "model.layers.0.mlp.experts")]
    scheme["output_activations"] = dict(num_bits=8)
    with pytest.raises(ValueError, match="plain channel"):
        config.get_quant_method(layer, "model.layers.0.mlp.experts")


def test_w4a8_static_eplb_requires_explicit_admission():
    from test_dsv41_megamoe_cpu import mega_config
    from hcu_vllm_das.moe.dsv41_megamoe import validate_config
    assert w4.HcuDSV41W4A8MegaMoEMethod.supports_static_eplb
    assert w4.HcuDSV41W4A8MegaMoEMethod.supports_swa_bounded_replay
    config, moe = mega_config()
    validate_config(config, moe)
    config.speculative_config = NS(method="dspark")
    with pytest.raises(ValueError, match="speculative"):
        validate_config(config, moe)
    config.speculative_config = None
    moe.num_experts = 416
    with pytest.raises(ValueError, match="expert counts"):
        validate_config(config, moe)


@pytest.fixture
def local_ep(monkeypatch):
    monkeypatch.setattr(w4, "get_ep_group", lambda: NS(world_size=1, cpu_group=None))

    def gather(received, local, *, group):
        received[:] = [local]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)


def test_w4a8_failed_reload_blocks_forward(local_ep):
    method = object.__new__(w4.HcuDSV41W4A8MegaMoEMethod)
    method._processed = True
    method._failure = None
    with pytest.raises(RuntimeError, match="postprocessed twice"):
        method.process_weights_after_loading(None)
    with pytest.raises(RuntimeError, match="post-load failed"):
        method.apply(None, None, None, None, None, None)


@pytest.mark.parametrize("state", ["loading", "packing", "failed", "ready"])
def test_w4a8_requires_loaded_state_before_packing(state, local_ep):
    method = object.__new__(w4.HcuDSV41W4A8MegaMoEMethod)
    method._processed = False
    method._failure = None
    method._packed = NS(state=state)
    with pytest.raises(RuntimeError, match="expected loaded"):
        method.process_weights_after_loading(None)
    assert method._packed.state == state
    assert not method._processed


def _workspace_config(monkeypatch):
    from test_dsv41_megamoe_cpu import mega_config
    from hcu_vllm_das.moe import dsv41_megamoe as common

    config, moe = mega_config()
    config.model_config.quantization = "hcu_dsv41_ct_w4a8"
    config.scheduler_config = NS(max_num_batched_tokens=32768, max_num_seqs=128)
    moe.max_num_tokens = 32768
    monkeypatch.setattr(common, "get_current_vllm_config", lambda: config)
    return config, moe


@pytest.mark.parametrize("method_name", [
    "HcuDSV41PCP4W4A8MegaMoEMethod", "HcuDSV41W4A8MegaMoEMethod",
])
def test_deepgemm_provider_selected_with_standalone_present(monkeypatch, method_name):
    import sys
    from deepgemm import mega

    standalone = NS(w4a8=NS(w4a8_mega_moe=lambda *args: None))
    monkeypatch.setitem(sys.modules, "megamoe", standalone)
    monkeypatch.delenv("W4A8_HANG_FIX", raising=False)
    monkeypatch.delattr(mega, "w4a8_hang_fix_enabled_for_config", raising=False)
    config, moe = _workspace_config(monkeypatch)
    moe.ep_size = moe.pcp_size = getattr(w4, method_name).pcp_size
    config.parallel_config.prefill_context_parallel_size = moe.pcp_size
    cuda_initialized = torch.cuda.is_initialized()
    method = getattr(w4, method_name)(None, None, moe, "experts")

    assert method.mega is mega
    assert not method.hang_fix
    assert method.experts_cls is w4.W4A8MegaExperts
    assert torch.cuda.is_initialized() == cuda_initialized


@pytest.mark.parametrize("override,auto,expected", [
    (None, True, True), (None, False, False), ("0", True, False), ("1", False, True),
])
def test_hang_fix_matches_buffer_before_capacity_selection(monkeypatch, override, auto, expected):
    if override is None:
        monkeypatch.delenv("W4A8_HANG_FIX", raising=False)
    else:
        monkeypatch.setenv("W4A8_HANG_FIX", override)
    calls = []
    policies = []
    mega = NS(w4a8_hang_fix_enabled_for_config=lambda **shape: calls.append(shape) or auto)

    def provider(*, hang_fix=False):
        policies.append(hang_fix)
        return mega

    monkeypatch.setattr(w4, "native_w4a8_provider", provider)
    config, moe = _workspace_config(monkeypatch)
    from hcu_vllm_das import fp4_workspace
    monkeypatch.setattr(fp4_workspace, "uses_bounded_workspace", lambda device: True)
    config.device_config = NS(device="cuda:0")
    method = w4.HcuDSV41W4A8MegaMoEMethod(None, None, moe, "experts")
    assert method.mega is mega and policies[-1] is expected
    assert method.hang_fix is expected
    assert method.buffer_capacity == (2048 if expected else 4096)
    shape = dict(num_experts=384, num_topk=6, hidden=5120, intermediate_hidden=2304, num_ranks=8)
    assert calls == ([shape] if override is None else [])


def test_hang_fix_invalid_override(monkeypatch):
    _, moe = _workspace_config(monkeypatch)
    monkeypatch.setenv("W4A8_HANG_FIX", "invalid")
    with pytest.raises(ValueError, match="W4A8_HANG_FIX must be 0 or 1"):
        w4.HcuDSV41W4A8MegaMoEMethod(None, None, moe, "experts")


def test_hang_fix_requires_native_wheel_symbol(monkeypatch):
    import deepgemm

    provider = NS(
        _C=NS(w4a8_mega_moe=lambda: None, get_symm_buffer_size_for_w4a8_mega_moe=lambda: None),
        get_symm_buffer_for_mega_moe=lambda *args, quant_mode: None,
        fp8_mega_moe=lambda *args, mode, activation_clamp: None,
        tile256_gate_up=lambda weight: weight,
    )
    monkeypatch.setattr(deepgemm, "mega", provider)
    select = w4.native_w4a8_provider.__wrapped__
    assert select(hang_fix=False) is provider
    with pytest.raises(RuntimeError, match="W4A8_HANG_FIX=1.*w4a8_mega_moe_hang_fix"):
        select(hang_fix=True)


@pytest.mark.parametrize("rows", [0, 2])
def test_hang_fix_pairs_preprocess_and_launch_for_every_rank(monkeypatch, rows):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(w4, "stage_ct_w4a8", lambda *args: pytest.fail("vendor owns staging"))
    # A short tile and the main buffer must both pair preprocessing with launch.
    tile = object.__new__(w4._W4A8MegaTile)
    tile.stage_empty = True
    tile.buffer = NS(num_max_tokens_per_rank=256)
    tile.moe_config = NS(hidden_dim=8, experts_per_token=2)
    tile.quant_config = NS(gemm1_clamp_limit=10.)
    tile.l1, tile.l2 = object(), object()
    x = torch.zeros(8, rows, dtype=torch.bfloat16).t()
    ids = torch.zeros(2, rows, dtype=torch.int32).t()
    weights = torch.full((2, rows), .25, dtype=torch.bfloat16).t()
    out = torch.empty_like(x)
    calls = []

    def preprocess(values, indices, scores, buffer, count, *, mode):
        assert values.is_contiguous() and torch.equal(values, x)
        assert indices.is_contiguous() and indices.dtype == torch.int64
        assert scores.is_contiguous() and scores.dtype == torch.float32
        assert torch.equal(indices, ids) and torch.equal(scores, weights)
        assert buffer is tile.buffer and count == rows and mode == "w4a8"
        calls.append("preprocess")

    def launch(output, l1, l2, buffer, *, mode, activation_clamp):
        assert (output is out and l1 is tile.l1 and l2 is tile.l2 and buffer is tile.buffer)
        assert mode == "w4a8" and activation_clamp == 10.
        calls.append("launch")

    tile.mega = NS(mega_moe_preprocess=preprocess, fp8_mega_moe=launch)
    tile.run(out, x, ids, weights)
    tile.run(out, x, ids, weights)
    assert calls == ["preprocess", "launch"] * 2


def test_native_scales_support_vendor_versioned_cache():
    from deepgemm import mega

    with torch.inference_mode():
        gate_up = torch.arange(1024, dtype=torch.float32).view(1, -1)
        down = torch.ones((1, 512))
        tiled, down_for_launch = w4._native_w4a8_scales(mega, gate_up, down)

    torch.testing.assert_close(tiled, mega.tile256_gate_up(gate_up))
    torch.testing.assert_close(down_for_launch, down)
    assert not tiled.is_inference()
    assert not down_for_launch.is_inference()

@pytest.mark.parametrize("rows,expected", [(0, [0, 0, 0]), (6, [4, 2, 0]), (10, [4, 4, 2])])
@pytest.mark.parametrize("padded", [False, True])
def test_replay_tiles_follow_common_pcp_extent(monkeypatch, rows, expected, padded):
    from hcu_adapter.bridges.vllm_dsv41.replay import REPLAY_LIVE_ROWS

    # Padding may change the local payload but never the number of EP launches.
    metadata = {REPLAY_LIVE_ROWS: rows} if padded else {}
    context = NS(batch_descriptor=NS(num_tokens=10), additional_kwargs=metadata)
    monkeypatch.setattr(w4, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(w4, "get_forward_context", lambda: context)
    seen = []

    def launch(self, out, x, ids, weights):
        seen.append(x.shape[0])
        out.copy_(x)
        assert ids[:, 0].tolist() == x[:, 0].tolist()
        assert weights[:, 0].tolist() == x[:, 0].tolist()

    monkeypatch.setattr(w4.MegaExperts, "run", launch)
    ex = object.__new__(w4.W4A8MegaExperts)
    ex.buffer = NS(num_max_tokens_per_rank=4)
    x = torch.arange(10 if padded else rows).reshape(-1, 1)
    out = torch.full_like(x, -1)
    ex.run(out, x, x, x)
    assert seen == expected
    assert torch.equal(out[:rows], x[:rows])
    assert (out[rows:] == 0).all()


@pytest.mark.parametrize("shard,projection", [("w1", "gate"), ("w3", "up"), ("w2", "down")])
@pytest.mark.parametrize("missing", ["weight_packed", "weight_scale"])
def test_incomplete_expert_checkpoint(monkeypatch, shard, projection, missing):
    layer, method = _load_checkpoint(monkeypatch, omit=(2, shard, missing))
    assert layer.w13_weight_shape.tolist() == [[256, 512]] * 3
    assert layer.w2_weight_shape.tolist() == [[512, 256]] * 3
    before = [p.clone() for p in layer.parameters()]
    with pytest.raises(RuntimeError, match=rf"layers.7.*local expert 2, projection {projection}, missing {missing}"):
        method.process_weights_after_loading(layer)
    assert method._packed.state == "loaded" and not method._processed
    assert method.moe_kernel is None
    for original, param in zip(before, layer.parameters()):
        assert torch.equal(original.view(torch.uint8), param.view(torch.uint8))


def _load_checkpoint(monkeypatch, *, omit=None, static=False):
    from types import MethodType
    from contextlib import nullcontext
    from hcu_vllm_das import static_eplb_runtime as eplb
    from test_ct_w4a8_static_eplb import make_experts

    layer, _ = make_experts(rank=1)  # Physical IDs 3, 4, 5 map to local slots 0, 1, 2.
    method = object.__new__(w4.HcuDSV41W4A8MegaMoEMethod)
    method._prefix, method._processed, method._failure = "layers.7", False, None
    method.moe_kernel, method.buffer_capacity = None, 1
    method.hang_fix = False
    layer.quant_method = method
    layer.apply_router_weight_on_input, layer.swiglu_limit = False, 10.0
    method.moe = NS(hidden_dim=512, intermediate_size_per_partition=256, ep_size=2,
                    num_logical_experts=4, num_experts=6)
    method.create_weights(layer, 3, 512, 256, torch.bfloat16, weight_loader=layer.weight_loader)
    if static:
        # Logical expert 1 has two replicas on this rank (physical 3 and 5).
        layer._hcu_static_eplb_row = [0, 2, 3, 1, 0, 1]
        for name, param in layer.named_parameters():
            original = eplb._loader_function(param.weight_loader, layer, name)
            param.weight_loader = MethodType(eplb._static_loader(original), layer)

    for expert in range(4 if static else 6):
        for shard, stem, n, k in [("w1", "w13", 256, 512), ("w3", "w13", 256, 512),
                                  ("w2", "w2", 512, 256)]:
            value = (expert + int(shard[1])) % 8
            for field, data in [
                ("weight_shape", torch.tensor([n, k])),
                ("weight_packed", torch.full((n, k // 8), value * 0x11111111, dtype=torch.int32)),
                ("weight_scale", torch.full((n, 1), float(value))),
            ]:
                name = f"{stem}_{field}"
                param = getattr(layer, name)
                if omit == (2, shard, field):
                    if not static and expert == 5:
                        continue
                    if static and expert == 1:
                        # The fan-out still reports success through physical ID 3.
                        mapping = layer.expert_map_manager.map_global_to_local
                        with monkeypatch.context() as patch:
                            patch.setattr(layer.expert_map_manager, "map_global_to_local",
                                          lambda physical: -1 if physical == 5 else mapping(physical))
                            assert param.weight_loader(param, data, name, shard, expert, True)
                        continue
                param.weight_loader(param, data, name, shard_id=shard, expert_id=expert)

    import deepgemm
    monkeypatch.setattr(deepgemm, "pack_w4a8_moe_hipc_weight", lambda data: data)
    method.mega = deepgemm.mega
    cpu_group = object()

    def gather_workspace(policies, policy, *, group):
        assert group is cpu_group
        policies[:] = [policy] * len(policies)

    monkeypatch.setattr(w4, "get_ep_group",
                        lambda: NS(world_size=2, rank_in_group=1, cpu_group=cpu_group))
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_workspace)
    monkeypatch.setattr(w4, "_layer_buffer", lambda *args: nullcontext(None))
    def make_megamoe_experts(moe, quant, buf, l1, l2, mega, *, hang_fix):
        assert hang_fix is False
        return NS(l1=l1, l2=l2)

    method.experts_cls = make_megamoe_experts
    monkeypatch.setattr(w4, "MegaKernel", lambda prepare, experts: experts)
    return layer, method


@pytest.mark.parametrize("rank", [0, 1])
def test_mixed_ep_workspace_policy_fails_before_collectives(monkeypatch, rank):
    from hcu_adapter.kernels import fp4_staging_triton

    layer, method = _load_checkpoint(monkeypatch)
    ep = w4.get_ep_group()
    ep.rank_in_group = rank
    monkeypatch.setattr(w4, "get_ep_group", lambda: ep)
    monkeypatch.setattr(fp4_staging_triton, "supports_staging_device", lambda device: True)
    memory = {"cuda:0": 96, "cuda:1": 144}
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: NS(total_memory=memory[device] * 1024**3))
    config = NS(scheduler_config=NS(max_num_batched_tokens=32768, max_num_seqs=256),
                model_config=NS(enforce_eager=True))
    moe = NS(pcp_size=8, max_num_tokens=32768)
    policies = []
    for device in memory:
        config.device_config = NS(device=device)
        local = object.__new__(w4.HcuDSV41W4A8MegaMoEMethod)
        monkeypatch.setenv("W4A8_HANG_FIX", "1")
        capacity = local._buffer_capacity(config, moe)
        policies.append((capacity, local.short_capacity, local.descriptorless_extent, local.hang_fix))
    assert policies == [(2048, 0, 4096, True), (4608, 256, 0, True)]
    (method.buffer_capacity, method.short_capacity,
     method.descriptorless_extent, method.hang_fix) = policies[rank]
    calls = []

    def gather(received, proposal, *, group):
        assert group is ep.cpu_group and proposal == (policies[rank], None, None)
        received[:] = [(policy, None, None) for policy in policies]
        calls.append(proposal[0])

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(w4, "_layer_buffer",
                        lambda *args: pytest.fail("symmetric buffer allocation must not start"))
    with pytest.raises(RuntimeError, match="workspace policy differs across EP ranks"):
        method.process_weights_after_loading(layer)
    assert calls == [policies[rank]]
    assert method._packed.state == "loaded"


def test_static_fanout_requires_every_replica(monkeypatch):
    layer, method = _load_checkpoint(monkeypatch, static=True, omit=(2, "w1", "weight_scale"))
    with pytest.raises(RuntimeError, match="local expert 2, projection gate, missing weight_scale"):
        method.process_weights_after_loading(layer)
    assert method.moe_kernel is None


@pytest.mark.parametrize("static,experts", [(False, [3, 4, 5]), (True, [1, 0, 1])])
def test_complete_checkpoint_packs_local_experts(monkeypatch, static, experts):
    layer, method = _load_checkpoint(monkeypatch, static=static)
    method.process_weights_after_loading(layer)
    assert method._packed.state == "ready" and method._processed
    (w13, s13), (w2, s2) = method.moe_kernel.l1, method.moe_kernel.l2
    for slot, expert in enumerate(experts):
        for weights, scales, offset in [(w13[slot, :256], s13[slot, :256], 1),
                                        (w13[slot, 256:], s13[slot, 256:], 3),
                                        (w2[slot], s2[slot], 2)]:
            value = (expert + offset) % 8
            assert torch.all(weights.view(torch.uint8) == (value ^ 8) * 0x11)
            assert torch.all(scales == value)


def test_full_local_tensor_load_fills_all_expert_slots(monkeypatch):
    layer, method = _load_checkpoint(monkeypatch, omit=(2, "w2", "weight_scale"))
    scales = layer.w2_weight_scale
    rows = torch.arange(1, 4, dtype=scales.dtype).view(3, 1, 1).expand_as(scales)
    assert scales.weight_loader(scales, rows, "w2_weight_scale", "w2", 3, True)
    method.process_weights_after_loading(layer)
    _, packed_scales = method.moe_kernel.l2
    torch.testing.assert_close(packed_scales, rows.squeeze(-1))


@pytest.mark.parametrize("extent,local,short", [(128, 128, True), (128, 0, True),
                                                (257, 8, False), (None, 8, False)])
def test_short_w4a8_tile_uses_common_extent(monkeypatch, extent, local, short):
    monkeypatch.setattr(w4, "is_forward_context_available", lambda: extent is not None)
    context = NS(batch_descriptor=NS(num_tokens=extent), additional_kwargs={})
    monkeypatch.setattr(w4, "get_forward_context", lambda: context)
    selected = []
    monkeypatch.setattr(w4.MegaExperts, "run", lambda self, *args: selected.append(self))
    ex = object.__new__(w4.W4A8MegaExperts)
    ex.buffer = NS(num_max_tokens_per_rank=4352)
    ex.short_tile = object.__new__(w4._W4A8MegaTile)
    ex.short_tile.buffer = NS(num_max_tokens_per_rank=256)
    x = torch.empty((local, 8))
    ex.run(x, x, x, x)
    assert selected == [ex.short_tile if short else ex]


def test_pcp4_ep_group_contract():
    from test_dsv41_megamoe_cpu import mega_config
    from hcu_vllm_das.moe.dsv41_megamoe import validate_config

    cfg, moe = mega_config()
    cfg.parallel_config.prefill_context_parallel_size = moe.pcp_size = moe.ep_size = 4
    validate_config(cfg, moe, pcp_size=w4.HcuDSV41PCP4W4A8MegaMoEMethod.pcp_size)
    with pytest.raises(ValueError, match="PCP8/EP8"):
        validate_config(cfg, moe)
    moe.ep_size = 8
    with pytest.raises(ValueError, match="PCP4/EP4"):
        validate_config(cfg, moe, pcp_size=4)


def test_native_gate_up_packing_matches_scale_tiles(monkeypatch):
    layer, method = _load_checkpoint(monkeypatch, static=True)
    # Two 256-column gate/up pairs distinguish tile256 from natural order.
    method.moe.intermediate_size_per_partition = 512
    for name in ("w13_weight_packed", "w13_weight_scale"):
        param = getattr(layer, name)
        chunks = [torch.full_like(param[:, :256], i if name.endswith("scale")
                                  else i * 0x11111111) for i in range(4)]
        param.data = torch.cat(chunks, dim=1)
    layer.w13_weight_shape.data.fill_(512)
    layer.w2_weight_shape.data.fill_(512)
    layer.w2_weight_packed.data = layer.w2_weight_packed.data.repeat(1, 1, 2)
    method.process_weights_after_loading(layer)
    packed, scales = method.moe_kernel.l1
    order = torch.tensor([0, 2, 1, 3]).repeat_interleave(256)
    torch.testing.assert_close(scales, order.expand_as(scales).float())
    expected = ((order ^ 8) * 0x11).to(torch.uint8)[None, :, None]
    assert torch.equal(packed.view(torch.uint8), expected.expand_as(packed))


@pytest.mark.parametrize("local,counts", [(0, [0, 0]), (2, [2, 0]), (7, [4, 3]), (8, [4, 4])])
def test_descriptorless_bounded_tiles_participate_with_empty_rows(monkeypatch, local, counts):
    monkeypatch.setattr(w4, "is_forward_context_available", lambda: False)
    calls = []
    def run(self, out, x, ids, weights):
        calls.append(x.shape[0])
        assert out.shape[0] == ids.shape[0] == weights.shape[0] == x.shape[0]
    monkeypatch.setattr(w4.MegaExperts, "run", run)
    ex = object.__new__(w4.W4A8MegaExperts)
    ex.descriptorless_extent = 8
    ex.buffer = NS(num_max_tokens_per_rank=4)
    x = torch.empty(local, 1)
    ex.run(x, x, x, x)
    assert calls == counts


@pytest.mark.parametrize("has_repack,mls,short,pcp", [
    (True, True, 0, 8), (False, True, 0, 8), (True, False, 0, 8),
    (True, True, 256, 8), (True, True, 0, 4),
])
def test_load_time_mls_preserves_storage(monkeypatch, has_repack, mls, short, pcp):
    from contextlib import nullcontext

    layer, method = _load_checkpoint(monkeypatch, static=True)
    method.moe.pcp_size = pcp
    method.short_capacity = short
    buf = NS(_w4a8_mls=object() if mls else None)
    monkeypatch.setattr(w4, "_layer_buffer", lambda *args: nullcontext(buf))
    calls = []

    def repack(w1, s1, w2, s2):
        a = (w1 + 1).view(*w1.shape, 1, 1)
        b = (w2 + 2).view(*w2.shape, 1, 1)
        calls.append((a, s1 + 3, b, s2 + 4))
        return calls[0]

    native = NS(w4a8_mls_repack_weights=repack) if has_repack else NS()
    monkeypatch.setattr(method.mega, "_C", native)
    before = (layer.w13_weight_packed.data_ptr(), layer.w2_weight_packed.data_ptr())
    method.process_weights_after_loading(layer)
    w1, s1 = method.moe_kernel.l1
    w2, s2 = method.moe_kernel.l2
    assert (w1.data_ptr(), w2.data_ptr()) == before
    active = has_repack and mls and not short and pcp == 8
    assert len(calls) == int(active)
    assert w1.ndim == w2.ndim == (5 if active else 3)
    if active:
        for actual, expected in zip((w1, s1, w2, s2), calls[0]):
            torch.testing.assert_close(actual, expected)


def test_mls_rejects_incompatible_repack():
    src = torch.zeros((2, 4, 8), dtype=torch.int8)
    valid = torch.ones((2, 4, 8, 1, 1), dtype=torch.int8)
    wrong = torch.zeros((2, 4, 8, 1, 2), dtype=torch.int8)
    with pytest.raises(RuntimeError, match="packed weight layout"):
        w4._prepack_mls(lambda *args: (valid, None, wrong, None), src, None, src, None)
    assert torch.count_nonzero(src) == 0
