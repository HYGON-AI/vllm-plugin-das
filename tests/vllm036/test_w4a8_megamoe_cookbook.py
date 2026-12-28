"""CPU composition of MegaMoE with native replay and DSpark ownership."""
from types import SimpleNamespace as NS
import pytest
from test_dsv41_megamoe_cpu import mega_config
from hcu_vllm_das.moe import dsv41_megamoe as common
from hcu_vllm_das.moe import dsv41_w4a8_megamoe as w4
from hcu_vllm_das.dsv41.profile_worker import profile_token_capacity, WORKER


@pytest.mark.parametrize("replay,speculative", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("hang_fix", [False, True])
def test_real_w4a8_constructor_bounds_tile_capacity(monkeypatch, replay, speculative, bounded, hang_fix):
    monkeypatch.setenv("W4A8_HANG_FIX", str(int(hang_fix)))
    config, moe = mega_config()
    config.model_config.quantization = "hcu_dsv41_ct_w4a8"
    config.parallel_config.worker_cls = WORKER
    config.scheduler_config = NS(max_num_batched_tokens=32768, max_num_seqs=128)
    config.cache_config.swa_bounded_replay = replay
    config.model_config.enforce_eager = True
    config.device_config = NS(device="cuda:0")
    from hcu_vllm_das import fp4_workspace

    monkeypatch.setattr(fp4_workspace, "uses_bounded_workspace", lambda device: bounded)
    if speculative:
        config.speculative_config = NS(method="dspark", moe_backend="deep_gemm", draft_load_config=None,
                                       draft_model_config=NS(enforce_eager=True))
    moe.max_num_tokens = 32768
    monkeypatch.setattr(common, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(w4, "native_w4a8_provider", lambda *, hang_fix: NS())
    method = w4.HcuDSV41W4A8MegaMoEMethod(None, None, moe, "experts")
    expected = 2048 if bounded and hang_fix else (4096 if bounded else 4352)
    assert method.buffer_capacity == expected
    assert method.short_capacity == (0 if bounded and hang_fix else 256)
    assert method.descriptorless_extent == (4096 if bounded and hang_fix and expected < 4096 else 0)


@pytest.mark.parametrize("method,backend,eager", [
    ("eagle", "deep_gemm", True), ("dspark", "deep_gemm_mega_moe", True),
    ("dspark", "deep_gemm", False)])
def test_unsupported_draft_fails_before_provider(monkeypatch, method, backend, eager):
    config, moe = mega_config()
    config.speculative_config = NS(method=method, moe_backend=backend,
                                   draft_model_config=NS(enforce_eager=eager))
    monkeypatch.setattr(common, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(w4, "native_w4a8_provider", lambda **kwargs: pytest.fail("provider must remain unopened"))
    with pytest.raises(ValueError, match="eager DSpark with deep_gemm draft"):
        w4.HcuDSV41W4A8MegaMoEMethod(None, None, moe, "experts")


def test_native_dspark_keeps_deepgemm_draft_for_megamoe_target(monkeypatch):
    import test_pcp_dspark_draft as draft
    original = draft.config
    def target_config():
        cfg = original()
        cfg.kernel_config.moe_backend = "deep_gemm_mega_moe"
        cfg.speculative_config.moe_backend = "deep_gemm"
        return cfg
    monkeypatch.setattr(draft, "config", target_config)
    cfg = draft.native_draft_config()
    assert cfg.kernel_config.moe_backend == "deep_gemm_mega_moe"
    owned = draft.draft_config(cfg)
    assert owned.kernel_config.moe_backend == "deep_gemm"
    assert owned.kernel_config is not cfg.kernel_config
    assert cfg.kernel_config.moe_backend == "deep_gemm_mega_moe"
    assert owned.parallel_config.prefill_context_parallel_size == 1
    assert draft.moe_pcp_size(owned) == 8
    assert "hcu_static_eplb" not in owned.additional_config


from test_fp4_full_chain import chain
from test_v41_static_eplb import static_config
from hcu_vllm_das import static_eplb_runtime as static


def test_real_megamoe_constructor_admits_416_physical_experts(chain, monkeypatch):
    monkeypatch.setenv("HCU_VLLM_PCP_IMPL", "native")
    cfg = static_config(chain.cfg)
    cfg.model_config.quantization = "hcu_dsv41_ct_w4a8"
    cfg.kernel_config.moe_backend = "deep_gemm_mega_moe"
    _, moe = mega_config()
    moe.num_experts = 416
    moe.max_num_tokens = cfg.scheduler_config.max_num_batched_tokens
    monkeypatch.setattr(common, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(w4, "native_w4a8_provider", lambda *, hang_fix: NS())
    method = w4.HcuDSV41W4A8MegaMoEMethod(None, None, moe, "model.layers.0.ffn.experts")
    assert method.supports_eplb
    assert method.buffer_capacity == min(moe.max_num_tokens, (moe.max_num_tokens + 7) // 8 + 2 * cfg.scheduler_config.max_num_seqs)
    assert static.moe_eplb_kwargs(cfg, "model.layers.0.ffn.experts") == {
        "enable_eplb": True, "num_redundant_experts": 32}
    moe.num_experts = 384
    with pytest.raises(ValueError, match="expert counts"):
        w4.HcuDSV41W4A8MegaMoEMethod(None, None, moe, "experts")


@pytest.mark.parametrize("quant", ["fp8", None])
def test_static_megamoe_does_not_expand_other_quantization(chain, monkeypatch, quant):
    monkeypatch.setenv("HCU_VLLM_PCP_IMPL", "native")
    cfg = static_config(chain.cfg)
    cfg.kernel_config.moe_backend = "deep_gemm_mega_moe"
    cfg.model_config.quantization = quant
    with pytest.raises(static.StaticEplbError, match="owned DeepGEMM"):
        static.validate_config(cfg)


@pytest.mark.parametrize("rank", [0, 1])
def test_megamoe_packed_checkpoint_fanout_uses_native_loader(chain, monkeypatch, tmp_path, rank):
    import json
    import torch
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from replay_v41_static_eplb import cfg as placement_config

    experts = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(experts)
    experts.shared_expert_online_loader = None
    experts.quant_config = NS(get_name=lambda: "hcu_dsv41_ct_w4a8")
    method = w4.HcuDSV41W4A8MegaMoEMethod.__new__(w4.HcuDSV41W4A8MegaMoEMethod)
    method.moe_kernel = None
    experts.quant_method = method
    experts.local_num_experts = 3
    experts.moe_config = NS(num_logical_experts=4, num_experts=6, num_local_experts=3,
        tp_rank=0, is_act_and_mul=True, tp_shard_with_padding=False,
        moe_parallel_config=NS(tp_size=1))
    experts.expert_map_manager = NS(num_fused_shared_experts=0,
        map_global_to_local=lambda e: e-rank*3 if rank*3 <= e < (rank+1)*3 else -1)
    experts._fused_shared_expert_quantizer = None
    method.create_weights(experts, 3, 512, 256, torch.bfloat16, weight_loader=experts.weight_loader)
    cfg = placement_config(width=2, num_redundant_experts=2)
    cfg.model_config.hf_config.n_routed_experts = 4
    row = [2, 0, 3, 1, 0, 1]
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"version": 2,
        "format": "vllm_offline_eplb_physical_to_logical_by_model",
        "model_maps": {"CTModel": {"record_kind": "proposal", "model_class": "CTModel",
            "model_name": cfg.model_config.model, "num_moe_layers": 1,
            "num_logical_experts": 4, "num_physical_experts": 6,
            "num_redundant_experts": 2, "physical_to_logical_map": [row]}}}))
    cfg.additional_config["hcu_static_eplb"].update(expert_map_path=str(path))
    model = NS(moe_mlp_layers=[NS(experts=NS(routed_experts=experts))],
        num_moe_layers=1, num_redundant_experts=2, num_physical_experts=6, num_logical_experts=4)
    monkeypatch.setattr(static, "resolve_model_key", lambda m: "CTModel")
    monkeypatch.setattr("vllm.model_executor.models.interfaces.get_mixture_of_experts_model", lambda m: m)
    static.bind_placement(model, cfg)
    for logical in range(4):
        for shard, rows, cols in [("w1", 256, 512), ("w3", 256, 512), ("w2", 512, 256)]:
            stem = "w2" if shard == "w2" else "w13"
            for suffix, data in [
                ("weight_packed", torch.full((rows, cols//8), logical*0x11111111, dtype=torch.int32)),
                ("weight_scale", torch.full((rows, 1), float(logical+1))),
                ("weight_shape", torch.tensor([rows, cols]))]:
                name = stem+"_"+suffix
                param = getattr(experts, name)
                loaded = param.weight_loader(param, data, name, shard_id=shard,
                    expert_id=logical, return_success=True)
                assert bool(loaded) == (logical in row[rank*3:(rank+1)*3])
    for local, logical in enumerate(row[rank*3:(rank+1)*3]):
        for stem in ("w13", "w2"):
            assert torch.all(getattr(experts, stem+"_weight_packed")[local] == logical*0x11111111)
            assert torch.all(getattr(experts, stem+"_weight_scale")[local] == logical+1)
        assert torch.equal(experts.w13_weight_shape[local], torch.tensor([256, 512]))
        assert torch.equal(experts.w2_weight_shape[local], torch.tensor([512, 256]))


def test_megamoe_static_dspark_replay_uses_existing_layer_split(monkeypatch):
    from test_pcp_dspark import config
    from hcu_vllm_das import pcp_dspark, v41_pcp_layer_split
    from hcu_vllm_das.models import v41_pcp as models
    monkeypatch.setenv("VLLM_HCU_DSV41_PCP_ATTENTION", "1")
    monkeypatch.setenv("HCU_VLLM_PCP_IMPL", "native")
    cfg = config()
    cfg.model_config.quantization = "hcu_dsv41_ct_w4a8"
    cfg.kernel_config.moe_backend = "deep_gemm_mega_moe"
    cfg.speculative_config.moe_backend = "deep_gemm"
    cfg.additional_config["hcu_layer_split"] = {"enabled": True}
    cfg.model_config.hf_config.kv_source_layer_ids = [2]
    cfg.cache_config.swa_bounded_replay = True
    assert static.validate_config(cfg)
    selected = models.select_attention(cfg)
    assert issubclass(selected, pcp_dspark.HcuV41PcpDSparkAttention)
    assert selected.forward_mqa is v41_pcp_layer_split.LayerSplitAttentionMixin.forward_mqa
    assert selected._indexer_cls(None, None) is v41_pcp_layer_split.HcuV41PcpIndexer


@pytest.mark.parametrize("quantization,bounded_workspace", [
    ("hcu_dsv41_ct_w4a8", False),
    ("hcu_dsv41_ct_w4a8", True),
    ("hcu_dsv41_channel_fp8", True),
])
@pytest.mark.parametrize("run_profile", [True, False])
def test_forward_pool_reserves_workspace_and_releases_segments(
        monkeypatch, quantization, bounded_workspace, run_profile):
    from contextlib import contextmanager
    import torch
    from vllm import distributed
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from hcu_vllm_das import fp4_workspace
    from hcu_vllm_das.moe import dsv41_forward_pool as fp
    monkeypatch.setattr(fp4_workspace, "uses_bounded_workspace", lambda _: bounded_workspace)
    bounded_profile = bounded_workspace and quantization == "hcu_dsv41_ct_w4a8"

    events = []
    pools = []
    def new_pool(allocator, use_on_oom):
        assert allocator == "segments" and use_on_oom
        pools.append(len(pools))
        return pools[-1]

    @contextmanager
    def enter(pool):
        events.append(("enter", pool))
        yield
        events.append(("exit", pool))

    compile_calls = []

    def compile_allocator():
        if bounded_profile:
            raise RuntimeError("HIP compiler unavailable")
        compile_calls.append("allocator.so")
        return compile_calls[-1]

    monkeypatch.setattr(fp, "_segment_allocator_library", compile_allocator)
    monkeypatch.setattr(torch.cuda.memory, "CUDAPluggableAllocator",
                        lambda *a: NS(allocator=lambda: "segments"))
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(torch.cuda, "MemPool", new_pool)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", enter)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("trim"))
    free_bytes = 7 * 1024**3
    reserved_bytes = 80 * 1024**3
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: reserved_bytes)
    clock = 0.0
    monkeypatch.setattr(fp, "monotonic", lambda: clock)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free_bytes, 96 * 1024**3))
    monkeypatch.setattr(distributed, "get_pcp_group", lambda: NS(rank_in_group=0))
    monkeypatch.setattr(fp, "_reserve_attention_workspace", lambda runner: events.append("reserve"))
    # Some Core versions expose only the wire fields on NewRequestData.
    monkeypatch.delattr(NewRequestData, "prompt_len", raising=False)

    def batch(tokens, prompt_len=None, *, embeds=False):
        length = tokens if prompt_len is None else prompt_len
        request = NewRequestData(
            prefill_token_ids=None,
            req_id="req", prompt_token_ids=None if embeds else [0] * length,
            prompt_embeds=torch.empty(length, 1, device="meta") if embeds else None,
            mm_features=[], sampling_params=None, pooling_params=None,
            block_ids=([],), num_computed_tokens=0, lora_request=None,
        )
        output = SchedulerOutput.make_empty()
        output.scheduled_new_reqs.append(request)
        output.num_scheduled_tokens["req"] = tokens
        output.total_num_scheduled_tokens = tokens
        return output

    speculator = NS(_hcu_context_tile_rows=8192)
    def execute(batch, intermediate_tensors=None, dummy_run=False):
        if dummy_run:
            events.append("dummy")
            return "warmup"
        return batch.total_num_scheduled_tokens

    runner = NS(device=torch.device("cpu"), execute_model=execute,
                sample_tokens=lambda: "sampled", speculator=speculator)

    def profile():
        assert speculator._hcu_context_tile_rows == (1024 if bounded_profile else 8192)
        assert runner.sample_tokens() == "sampled"
        return runner.execute_model(batch(32768))

    runner.profile_run = profile
    config = NS(model_config=NS(quantization=quantization),
                kernel_config=NS(moe_backend="deep_gemm"),
                cache_config=NS(kv_cache_memory_bytes=0))
    @contextmanager
    def split_scope(max_split_size_mb):
        assert max_split_size_mb == 512
        events.append("profile_split")
        yield

    ctx = NS(worker=NS(model_runner=runner, _scoped_allocator_max_split=split_scope),
             vllm_config=config)
    fp.configure_forward_pool(ctx)
    assert not pools
    config.kernel_config.moe_backend = "deep_gemm_mega_moe"
    fp.configure_forward_pool(ctx)
    fp.configure_forward_pool(ctx)
    assert compile_calls == ([] if bounded_profile else ["allocator.so"])
    if run_profile:
        assert runner.profile_run() == 32768
    assert speculator._hcu_context_tile_rows == 8192
    assert runner.execute_model(batch(8)) == 8
    assert runner.sample_tokens() == "sampled"
    if bounded_profile:
        assert not pools
        assert events == (["reserve", "profile_split", "sync", "trim"] if run_profile else ["reserve"])

        free_bytes = 1024**3
        events.clear()
        assert runner.execute_model(batch(8)) == 8
        assert not events
        clock = fp._RUNTIME_MEMORY_CHECK_SECONDS
        # Dummy forwards outside profile_run must not consume the next real
        # batch's memory poll, even if Core supplies a scheduler payload.
        assert runner.execute_model(None, dummy_run=True) == "warmup"
        assert runner.execute_model(batch(8), None, True) == "warmup"
        assert events == ["dummy", "dummy"]
        events.clear()
        assert runner.execute_model(batch(8)) == 8
        assert events == ["sync", "trim"]

        clock += fp._IDLE_RECLAIM_SECONDS + 0.25
        events.clear()
        assert runner.execute_model(batch(8)) == 8
        assert not events

        # A different prompt geometry and higher non-Torch pressure still
        # receive the existing headroom reclaim.
        clock += fp._RUNTIME_MEMORY_CHECK_SECONDS
        assert runner.execute_model(batch(8, prompt_len=51200, embeds=True)) == 8
        assert events == ["sync", "trim"]

        clock += fp._RUNTIME_MEMORY_CHECK_SECONDS
        events.clear()
        continued = batch(8)
        continued.scheduled_new_reqs.clear()
        continued.scheduled_cached_reqs.req_ids.append("req")
        continued.scheduled_cached_reqs.num_computed_tokens.append(51200 - 8)
        assert runner.execute_model(continued) == 8
        assert not events

        clock += fp._RUNTIME_MEMORY_CHECK_SECONDS
        reserved_bytes -= 2 * 1024**3
        assert runner.execute_model(batch(8, prompt_len=51200)) == 8
        assert events == ["sync", "trim"]
    else:
        assert compile_calls == ["allocator.so"]
        if run_profile:
            assert pools == [0, 1]
            assert events == ["reserve", ("enter", 0), ("exit", 0), "sync", ("enter", 1), ("exit", 1)]
        else:
            assert pools == [0]
            assert events == ["reserve", ("enter", 0), ("exit", 0)]
