# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the explicitly selected V4 Flash extension."""
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das import dsv4_prefill as port
from hcu_vllm_das.dsv41.profile_worker import WORKER


def config(backend="deep_gemm_mega_moe"):
    hf = NS(model_type="deepseek_v4", num_hidden_layers=43, n_routed_experts=256,
            num_experts_per_tok=6, hidden_size=4096, moe_intermediate_size=2048,
            index_topk=512, head_dim=512, index_head_dim=128, num_attention_heads=64)
    return NS(
        parallel_config=NS(worker_cls=WORKER, prefill_context_parallel_size=8,
                           tensor_parallel_size=1, pipeline_parallel_size=1,
                           data_parallel_size=1,
                           decode_context_parallel_size=1, enable_expert_parallel=True,
                           enable_eplb=False, enable_dbo=False, all2all_backend="deepep_high_throughput"),
        model_config=NS(hf_config=hf, enforce_eager=True, quantization="compressed-tensors"),
        kernel_config=NS(moe_backend=backend), use_v2_model_runner=True,
        cache_config=NS(enable_prefix_caching=False, swa_bounded_replay=False,
                        cache_dtype="fp8", block_size=256),
        speculative_config=None, kv_transfer_config=None, lora_config=None,
    )


@pytest.mark.parametrize("backend", ["deep_gemm", "deep_gemm_mega_moe"])
def test_scope(backend):
    cfg = config(backend)
    port.validate(cfg)
    cfg.model_config.hf_config.model_type = "deepseek_v41"
    assert not port.is_v4(cfg)
    with pytest.raises(ValueError):
        port.validate(cfg)


@pytest.mark.parametrize("owner,key,value", [
    ("parallel_config", "prefill_context_parallel_size", 4),
    ("parallel_config", "enable_eplb", True),
    ("model_config", "enforce_eager", False),
    ("kernel_config", "moe_backend", "auto"),
    ("cache_config", "enable_prefix_caching", True),
    ("cache_config", "cache_dtype", "auto"),
    ("model_config", "quantization", "fp8"),
])
def test_unreviewed_config(owner, key, value):
    cfg = config()
    setattr(getattr(cfg, owner), key, value)
    with pytest.raises(ValueError):
        port.validate(cfg)


def test_no_shape_inference_from_name():
    cfg = config()
    cfg.model_config.hf_config.n_routed_experts = 384
    with pytest.raises(ValueError):
        port.validate(cfg)


@pytest.fixture
def prefill_platform(monkeypatch):
    from hcu_adapter.bridges.vllm import HcuPlatform
    from vllm import platforms

    class Host(HcuPlatform):
        _worker_selector = None

    class Registry:
        models = {
            port.ARCH: NS(module_name="vllm.models.deepseek_v4", class_name=port.ARCH),
            "DSparkDraftModel": NS(module_name="vllm.models.deepseek_v4",
                                   class_name="DSparkDeepseekV4ForCausalLM"),
        }

        @classmethod
        def register_model(cls, name, path):
            mod, symbol = path.split(":")
            cls.models[name] = NS(module_name=mod, class_name=symbol)

    monkeypatch.setattr(port, "_registry", lambda: Registry)
    monkeypatch.setattr(port, "_entry", None)
    monkeypatch.setattr(port, "_draft_entry", None)
    context = NS(requested_extensions=set(), requested_capabilities=set())
    with pytest.raises(RuntimeError):
        port.activate(context)
    context.requested_extensions.add(port.ENTRY)
    with monkeypatch.context() as patch:
        patch.setattr(platforms, "current_platform", Host())
        port.activate(context)
        port.activate(context)
    return Host, Registry


def test_publication(prefill_platform):
    _, registry = prefill_platform
    port.check_health()
    registry.models[port.ARCH] = object()
    with pytest.raises(RuntimeError):
        port.check_health()


@pytest.mark.parametrize("backend", ["deep_gemm", "deep_gemm_mega_moe"])
def test_auto_worker_binds_v4_runner(prefill_platform, monkeypatch, backend):
    import torch
    from hcu_adapter.bridges.vllm_worker import Worker
    from hcu_vllm_das.models.dsv4_attention import V4State
    from vllm.config.compilation import CUDAGraphMode
    from vllm.utils.import_utils import resolve_obj_by_qualname

    host, _ = prefill_platform
    # The V4.1 optional memory profile switch must not disable V4's runner binding.
    monkeypatch.setenv("VLLM_HCU_DSV41_PCP_PROFILE_WORKER", "0")
    cfg = config(backend)
    cfg.parallel_config.worker_cls = "auto"
    cfg.parallel_config.distributed_executor_backend = "mp"
    cfg.model_config.is_mm_prefix_lm = False
    cfg.scheduler_config = NS()
    cfg.attention_config = NS(indexer_kv_dtype="fp8")
    cfg.compilation_config = NS(cudagraph_mode=CUDAGraphMode.NONE)
    host.check_and_update_config(cfg)
    assert cfg.parallel_config.worker_cls == WORKER
    port.validate(cfg)

    worker = object.__new__(resolve_obj_by_qualname(cfg.parallel_config.worker_cls))
    worker.vllm_config = cfg
    worker.device = None
    state = object.__new__(V4State)
    worker.model_runner = NS(model_state=state, pcp_manager=object())

    def initialize(self, kv_cache_config):
        assert state.runner is self.model_runner
        return kv_cache_config

    monkeypatch.setattr(Worker, "initialize_from_config", initialize)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: NS(gcnArchName="cpu"))
    cache = object()
    assert worker.initialize_from_config(cache) is cache


@pytest.mark.parametrize("worker", ["auto", "user.module.CustomWorker"])
def test_prefill_rejects_incompatible_resolved_worker(worker):
    cfg = config()
    cfg.parallel_config.worker_cls = worker
    with pytest.raises(ValueError, match="HcuDSV41PcpWorker"):
        port.validate(cfg)


def test_prefill_worker_requires_active_flash_pcp8(prefill_platform, monkeypatch):
    from hcu_adapter.bridges.vllm_model_load import POST_MODEL_LOAD_WORKER

    host, _ = prefill_platform
    cfg = config()
    default = POST_MODEL_LOAD_WORKER
    cfg.parallel_config.worker_cls = default
    cfg.parallel_config.prefill_context_parallel_size = 1
    assert host._worker_selector(default, cfg) == default
    cfg.parallel_config.prefill_context_parallel_size = 8
    cfg.model_config.hf_config.num_hidden_layers = 61
    assert host._worker_selector(default, cfg) == default
    monkeypatch.setattr(port, "_entry", None)
    cfg.model_config.hf_config.num_hidden_layers = 43
    assert host._worker_selector(default, cfg) == default


def test_flash_methods_support_dspark_only_on_mega():
    from hcu_vllm_das.models.dsv4_prefill import V4DeepGemm, V4MegaMoE

    for method in (V4DeepGemm, V4MegaMoE):
        assert method.supports_static_eplb
        assert not method.supports_swa_bounded_replay
        assert method.supports_dspark == (method is V4MegaMoE)


def test_v4_placement_and_mega_geometry(monkeypatch):
    from hcu_vllm_das.moe.dsv41_megamoe import validate_config
    from test_dsv41_megamoe_cpu import mega_config

    cfg = config()
    cfg.parallel_config.enable_elastic_ep = False
    cfg.parallel_config.expert_placement_strategy = "linear"
    plan = dict(expert_map_path="unused", static_dispatch_policy="locality_fair",
                num_redundant_experts=16)
    cfg.additional_config = {"hcu_static_eplb": plan}
    monkeypatch.setattr(port, "check_health", lambda: None)
    _, moe = mega_config()
    moe.num_experts, moe.num_logical_experts = 272, 256
    moe.hidden_dim, moe.intermediate_size_per_partition = 4096, 2048
    validate_config(cfg, moe, supports_static_eplb=True, v4_flash=True)
    with pytest.raises(ValueError):
        validate_config(cfg, moe, supports_static_eplb=True)
    moe.num_experts = 256
    with pytest.raises(ValueError):
        validate_config(cfg, moe, supports_static_eplb=True, v4_flash=True)
    plan["num_redundant_experts"] = 0
    with pytest.raises(ValueError):
        validate_config(cfg, moe, supports_static_eplb=True, v4_flash=True)


def test_unknown_zeroer_layout_is_untouched():
    from hcu_vllm_das.dsv41.worker import _tune_v4_zeroing
    from vllm.v1.worker.utils import KVBlockZeroer

    zeroer = object.__new__(KVBlockZeroer)
    _tune_v4_zeroing(zeroer)
    for meta in (None, (1, 2), (1, 2, 3, 4, 1024, 6, 7)):
        zeroer._meta = meta
        _tune_v4_zeroing(zeroer)
        assert zeroer._meta is meta


def test_local_slots_and_global_compressor_order(monkeypatch):
    import torch
    from hcu_vllm_das.models import dsv4_attention as attention

    class Base:
        def build(self, prefix, cm):
            return cm

    class Builder(attention._LocalSlots, Base):
        pass

    monkeypatch.setattr(attention, "get_pcp_group", lambda: NS(world_size=2, rank_in_group=1))
    slots = torch.tensor([0, 1, 6, -1, 2, 3, 4, 5])
    cm = NS(slot_mapping=slots, replace=lambda **kwargs: NS(**kwargs))
    assert Builder().build(0, cm).slot_mapping.tolist() == [2, 3, 4, 5]
    assert cm.slot_mapping is slots
    positions = torch.arange(7)
    data = torch.stack((slots, slots + 10), -1)
    meta = {"_v4_restore": (lambda x: x[[0, 1, 4, 5, 6, 7, 2]], positions)}
    monkeypatch.setattr(attention, "get_forward_context", lambda: NS(attn_metadata=meta))
    scores, pos, _ = attention._global_scores(None, (data, None, None))
    torch.testing.assert_close(scores, torch.stack((positions, positions + 10), -1))
    assert pos is positions


def test_constructor_isolation():
    from hcu_vllm_das.models import dsv4_prefill as owned
    from vllm.models.deepseek_v4.amd import model as native

    assert owned.V4MoE.forward is native.DeepseekV4MoE.forward
    assert owned.V4Backbone.load_weights is native.DeepseekV4Model.load_weights
    assert native.DeepseekV4DecoderLayer.__init__.__globals__["DeepseekV4MoE"] is native.DeepseekV4MoE
    assert owned.V4Decoder.__init__.__globals__["DeepseekV4MoE"] is owned.V4MoE


def test_profile_worker_retains_load_seam(monkeypatch):
    from hcu_adapter.bridges.vllm_model_load import _fp8_pcp_worker_inherits_load_seam
    from hcu_vllm_das.dsv41.profile_worker import profile_token_capacity

    cfg = config()
    cfg.scheduler_config = NS(max_num_batched_tokens=32768, max_num_seqs=64)
    monkeypatch.setattr(port, "check_health", lambda: None)
    assert _fp8_pcp_worker_inherits_load_seam(WORKER)
    assert not _fp8_pcp_worker_inherits_load_seam("unverified.V4Worker")
    assert profile_token_capacity(cfg, 8, 32768) == 4224
    cfg.parallel_config.worker_cls = "auto"
    assert profile_token_capacity(cfg, 8, 32768) == 32768


def test_v4_bf16_gate_keeps_return_contract():
    import torch
    from hcu_vllm_das.models.dsv4_prefill import V4Gate

    x = torch.tensor([[1.5, 0.125], [-0.25, 1.75]], dtype=torch.bfloat16)
    w = torch.tensor([[0.375, 0.25], [0.2, -0.1]], dtype=torch.bfloat16)
    gate = NS(weight=w, allow_cublas_router_gemm=True, _return=lambda t: (t, None))
    logits, bias = V4Gate.forward(gate, x)
    assert bias is None and logits.dtype == torch.float32
    torch.testing.assert_close(logits, (x.float() @ w.float().T).bfloat16().float(),
                               rtol=0, atol=0)


def test_pcp_compressor_instance_scope():
    from hcu_vllm_das.models import dsv4_attention as attn

    hooks = []
    layer = NS(state_cache=NS(), register_forward_pre_hook=hooks.append)
    attn._bind_global_compressor(layer)
    assert layer.state_cache.get_attn_backend().supports_pcp()
    assert not attn.CompressorBackend.supports_pcp()
    assert hooks == [attn._global_scores]


def test_swa_selects_mixed_warmup_metadata():
    from hcu_vllm_das.models import dsv4_attention as attn
    builder = attn.V4Attention.swa_backend_cls.get_builder_cls()
    assert issubclass(builder, attn.rocm.DeepseekV4ROCMAiterSparseSWAMetadataBuilder)


def test_replicated_writes_keep_local_queries(monkeypatch):
    import torch
    from hcu_vllm_das.models import dsv4_attention as attn

    pos = torch.tensor([0, 1, 2, 16, 17])
    batch = NS(num_tokens=5, num_reqs=2, positions=pos, idx_mapping=torch.arange(2),
               query_start_loc=torch.tensor([0, 3, 5]), seq_lens=torch.tensor([3, 18]))
    slots = torch.arange(15).view(3, 5)
    blocks = [torch.zeros(2, 1, dtype=torch.int32) for _ in range(3)]
    state = object.__new__(attn.V4State)
    state.runner = NS(pcp_manager=NS(global_batch=batch, restore_hidden_states=lambda x: x,
                                     _global_batch_slot_mappings=torch.nn.functional.pad(slots, (0, 3))),
                      block_tables=NS(gather_block_tables=lambda *_: blocks))
    comp = object.__new__(attn.CompressorMetadata)
    swa = object.__new__(attn.DeepseekSparseSWAMetadata)
    local = torch.tensor([1])
    swa.slot_mapping = local
    index = NS(slot_mapping=local, block_table=local)
    metadata = dict(comp=comp, swa=swa, index=index)

    def prepare(*args, **kwargs):
        assert isinstance(kwargs["model_specific_attn_metadata"], attn._GlobalWrites)
        return metadata

    monkeypatch.setattr(attn.DefaultModelState, "prepare_attn", prepare)
    monkeypatch.setattr(attn, 'get_compressed_slot_mapping',
                        lambda n, slot, start, lens, table, size, ratio: slot // ratio)
    groups = [[NS(layer_names=[name], kv_cache_spec=NS(tokens_per_state=4, num_states=64))]
              for name in metadata]
    result = state.prepare_attn(NS(pcp=True), None, None, None, groups, None)
    assert comp.token_to_req_indices.tolist() == [0, 0, 0, 1, 1]
    assert comp.block_table is blocks[0] and comp.num_decode_tokens == 0
    assert torch.equal(comp.slot_mapping, slots[0])
    assert torch.equal(swa.cache_slot_mapping, slots[1]) and swa.slot_mapping is local
    assert torch.equal(index.slot_mapping, slots[2] // 4) and index.block_table is local
    assert torch.equal(result['_v4_restore'][1], pos)


@pytest.mark.parametrize("rank,rows", [(0, 7), (3, 1), (7, 0)])
def test_c4_global_writes_skip_local_gather(monkeypatch, rank, rows):
    import torch
    from hcu_vllm_das.models import dsv4_attention as attn
    from vllm.v1.attention.backends.mla import indexer

    builder = object.__new__(attn._IndexerBackend.get_builder_cls())
    builder.pcp_rank, builder.pcp_world_size = rank, 8
    builder.use_pcp, builder.compress_ratio = True, 4
    builder.decode_threshold = 1
    builder.use_flattening = True
    builder.kv_cache_spec = NS(num_states=64)
    builder.dcp_world_size = builder.cp_kv_cache_interleave_size = 1
    builder.compressed_slot_mapping_buffer = torch.zeros(8, dtype=torch.int64)
    slots = torch.arange(64)
    cm = NS(slot_mapping=slots, num_actual_tokens=rows, num_reqs=1,
            query_start_loc=torch.tensor([0, rows]), seq_lens=torch.tensor([16 + rows]),
            max_seq_len=16 + rows, block_table_tensor=None, dcp_local_seq_lens=None)
    cm.query_start_loc_cpu = cm.query_start_loc
    cm.replace = lambda **kw: NS(**{**vars(cm), **kw})
    seen = []
    monkeypatch.setattr(indexer, "get_pcp_group", lambda: pytest.fail("unexpected slot gather"))

    def compress(n, local, *args, **kwargs):
        seen.append(local)
        return local[:n]

    monkeypatch.setattr(indexer, "get_compressed_slot_mapping", compress)
    # Stop after slot assembly, before Core builds device-specific query metadata.
    class Planned(Exception):
        pass

    def split(*args, **kwargs):
        assert not kwargs["treat_short_extends_as_decodes"]
        raise Planned

    monkeypatch.setattr(indexer, "split_decodes_and_prefills", split)
    extra = attn._GlobalWrites().get_extra_attn_kwargs(builder, 1)
    if rows:
        with pytest.raises(Planned):
            builder.build(0, cm, **extra)
    else:
        assert builder.build(0, cm, **extra).slot_mapping.numel() == 0
    assert len(seen) == 1 and torch.equal(seen[0], slots.view(8, -1)[rank])
    assert (builder.pcp_rank, builder.pcp_world_size) == (rank, 8)
    assert attn._GlobalWrites().get_extra_attn_kwargs(object(), 1) == {}
    if not rows:
        # Without global replacement the original all-gather is still required.
        group = NS(all_gather=lambda tensor, dim: slots)
        monkeypatch.setattr(indexer, "get_pcp_group", lambda: group)
        assert builder.build(0, cm).slot_mapping is slots


def test_idle_pcp_rank_skips_empty_attention_only():
    import torch
    from hcu_vllm_das.models.dsv4_attention import V4Attention

    assert V4Attention._forward_decode(None, q=torch.empty(0, 64, 512)) == 0


@pytest.mark.parametrize("rows,columns", [(256, 1024), (4096, 8192), (2304, 12800), (4096, 24576)])
@pytest.mark.hcu
@pytest.mark.gfx938
def test_v4_mqa_window_scores(rows, columns):
    import torch
    if not torch.cuda.is_available() or not torch.version.hip or not getattr(
            torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx938"):
        pytest.skip("Requires gfx938")
    from hcu_vllm_das.models import dsv4_attention as attention
    from hcu_adapter.bridges.vllm_dsv41 import indexer as bridge

    owner, scorer, indexer = attention._v4_indexer()
    scores = indexer.__globals__["_indexer"].__globals__["rocm_fp8_mqa_logits"]
    assert scores is not bridge.prefill_logits and owner.fp8_mqa_logits is scorer
    rng = torch.Generator(device="cuda").manual_seed(20261213)
    q = torch.randn(rows, 64, 128, device="cuda", generator=rng).to(torch.float8_e4m3fn)
    k = torch.randn(columns, 128, device="cuda", generator=rng).to(q.dtype)
    w = torch.randn(rows, 64, device="cuda", generator=rng) / 128
    scales = torch.rand(columns, 1, device="cuda", generator=rng)
    half = columns // 2
    starts = (torch.arange(rows, device="cuda", dtype=torch.int32) // (rows // 2)) * half
    ends = starts + half
    logits = scores(q, (k, scales), w, starts, ends)
    assert logits.shape == (rows, columns) and logits.dtype == torch.float32
    top = torch.full((rows, 512), -1, device="cuda", dtype=torch.int32)
    torch.ops._C.top_k_per_row_prefill(logits, starts, ends, top, rows, *logits.stride(), 512)
    # Only the specified key interval is defined. Top-k returns relative indices.
    for i, start in ((0, 0), (rows - 1, half)):
        region = slice(start, start + half)
        ref = (torch.relu(q[i].float() @ k[region].float().T) * w[i, :, None]).sum(0)
        ref *= scales[region, 0]
        torch.testing.assert_close(logits[i, region], ref, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(logits[i, region][top[i].long()].sort().values,
                                   ref.topk(512).values.flip(0), atol=2e-5, rtol=1e-5)


def test_flash_ht_does_not_replace_native_permutation():
    from hcu_vllm_das.moe import dsv41_deepgemm as ht
    from vllm.model_executor.layers.fused_moe import deep_gemm_utils as core

    native = ht.ChannelDeepGemmExperts.permute
    flash = ht.V4ChannelDeepGemmExperts.permute
    assert native.__globals__["ep_scatter"] is core.ep_scatter
    assert flash.__globals__["ep_scatter"] is ht._scatter_flash
    assert native.__code__ is flash.__code__ is core.deepgemm_moe_permute.__code__


@pytest.mark.hcu
@pytest.mark.gfx938
def test_v4_ht_physical_scatter_activation_and_gather():
    import torch
    if not torch.cuda.is_available() or not torch.version.hip or not getattr(
            torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx938"):
        pytest.skip("Requires gfx938")
    from hcu_vllm_das.moe.dsv41_deepgemm import V4ChannelDeepGemmExperts as Flash
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.modular_kernel import ExpertTokensMetadata

    # Full physical rank 1, including its last slot and a non-local dummy ID.
    rows, hidden = 513, 4096
    experts = torch.full((272,), -1, dtype=torch.int32, device="cuda")
    experts[34:68] = torch.arange(34, device="cuda", dtype=torch.int32)
    topk = torch.tensor([[34, 67, 0, 0, 0, 0]], device="cuda").repeat(rows, 1)
    counts = ExpertTokensMetadata.make_from_list([rows] + [0] * 32 + [rows], "cuda")
    rng = torch.Generator(device="cuda").manual_seed(20261213)
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16, generator=rng)
    from hcu_vllm_das.moe.channel_fp8_prepare import V4FlashHTPrepareAndFinalize
    prepare = NS(_do_dispatch=lambda **kw: kw)
    config = NS(quant_dtype=torch.float8_e4m3fn, per_act_token_quant=True,
                per_out_ch_quant=True, block_shape=None, a1_scale=None, is_scale_swizzled=False)
    dispatch = V4FlashHTPrepareAndFinalize.prepare_async(
        prepare, x, torch.ones_like(topk, dtype=torch.float32), topk, 272, experts, False, config)
    assert dispatch["defer_input_quant"] and dispatch["rank_topk_ids"] is topk
    q, scales = Flash.quantize_input(dispatch["tokens"], dispatch["token_scales"])
    expected, ref_scale = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
    assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(scales, ref_scale)
    perm, scale, ids, inverse, alignment = Flash.permute(
        q, scales, topk, 34, experts, counts, block_size=hidden)
    assert alignment == 256 and perm.shape == (1536, hidden)
    assert torch.all((inverse[:, :2] >= 0) & (inverse[:, :2] < 1536))
    for slot, expert in enumerate((0, 33)):
        index = inverse[:, slot].long()
        assert torch.all(ids[index] == expert)
        assert torch.equal(perm.view(torch.uint8)[index], q.view(torch.uint8))
        assert torch.equal(scale[index], scales)
    weights = torch.tensor([[0.25, 0.75, 0., 0., 0., 0.]], device="cuda").repeat(rows, 1)
    tmp = torch.zeros_like(perm, dtype=x.dtype)
    tmp[inverse[:, 0].long()] = x
    tmp[inverse[:, 1].long()] = x * 2
    out = torch.empty_like(x)
    Flash.reduce(tmp, topk, weights, inverse, experts, out)
    torch.testing.assert_close(out, x * 1.75, atol=0, rtol=0)
    tmp[:, 0], tmp[:, hidden // 2] = 16, -20
    dest = torch.empty((1536, 2048), dtype=q.dtype, device="cuda")
    owner = NS(quant_config=NS(gemm1_clamp_limit=10.0))
    quant, act_scale = Flash.quantize_activation(owner, tmp, ids, None, dest)
    assert quant.data_ptr() == dest.data_ptr()
    valid = inverse[:, :2].long().flatten()
    torch.testing.assert_close((quant.float() * act_scale)[valid, 0],
                               torch.full_like(act_scale[valid, 0], -100), atol=0.1, rtol=0)


def test_flash_ht_uses_core_shared_stream(monkeypatch):
    from vllm.model_executor.layers.fused_moe.runner import shared_experts
    from hcu_vllm_das.models.dsv4_prefill import V4DeepGemm
    from hcu_vllm_das.moe.dsv41_deepgemm import HcuDSV41DeepGemmMethod
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
        SharedExperts, SharedExpertsOrder,
    )

    monkeypatch.setattr(shared_experts, "current_platform", NS(is_cuda_alike=lambda: True))
    monkeypatch.setattr(shared_experts, "envs", NS(VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=8))
    method = NS(moe_kernel=NS(can_overlap_shared_experts=True))
    assert HcuDSV41DeepGemmMethod.mk_can_overlap_shared_experts.fget(method)
    shared = NS(_disable_shared_experts_overlap=False, _stream=object(),
                _mk_can_overlap_shared_experts=lambda: V4DeepGemm.mk_can_overlap_shared_experts.fget(method))
    order = SharedExperts._determine_shared_experts_order
    hidden = NS(shape=(8, 4096))
    assert order(shared, hidden) == SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
    assert order(shared, NS(shape=(9, 4096))) == SharedExpertsOrder.NO_OVERLAP
    shared._stream = None
    assert order(shared, hidden) == SharedExpertsOrder.NO_OVERLAP


@pytest.mark.parametrize("k", [4096, 2048])
@pytest.mark.hcu
@pytest.mark.gfx938
def test_v4_ht_packed_gemm(k):
    import torch
    if not torch.cuda.is_available() or not torch.version.hip or not getattr(
            torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx938"):
        pytest.skip("Requires gfx938")
    from hcu_vllm_das.moe.dsv41_deepgemm import V4ChannelDeepGemmExperts

    pack, gemm = V4ChannelDeepGemmExperts.kernels()
    rng = torch.Generator(device="cuda").manual_seed(123)
    x = torch.randint(-2, 3, (512, k), generator=rng, device="cuda", dtype=torch.int8)
    w = torch.randint(-2, 3, (2, 4096, k), generator=rng, device="cuda", dtype=torch.int8)
    sx = torch.ones((512, 1), device="cuda")
    sw = torch.ones((2, 4096), device="cuda")
    sx[::2] = 0.25
    sw[:, ::2] = 0.5
    ids = torch.arange(2, device="cuda", dtype=torch.int32).repeat_interleave(256)
    out = torch.empty((512, 4096), device="cuda", dtype=torch.bfloat16)
    gemm((x.to(torch.float8_e4m3fn), sx), (pack(w.to(torch.float8_e4m3fn)), sw), out, ids)
    expected = torch.bmm(x.float().view(2, 256, k), w.float().transpose(1, 2))
    expected = (expected * sw[:, None, :]).view(512, -1) * sx
    torch.testing.assert_close(out, expected.bfloat16(), rtol=0, atol=0)


def test_v4_ht_quant_contract():
    import torch
    from hcu_vllm_das.models.dsv4_prefill import V4DeepGemm, V4MegaMoE
    from hcu_vllm_das.moe.channel_fp8_prepare import _check_quant_config

    layer = NS(w13_weight_scale=torch.ones(1), w2_weight_scale=torch.ones(1), swiglu_limit=10.0)
    config = V4DeepGemm.get_fused_moe_quant_config(V4DeepGemm, layer)
    _check_quant_config(config)
    assert V4MegaMoE.get_fused_moe_quant_config(V4MegaMoE, layer).is_scale_swizzled


@pytest.mark.parametrize("override,buffer_sms,ranks,capacity,local", [
    (None, 24, 8, 65536, True),
    ("  ", 24, 8, 65536, True),
    ("24", 24, 8, 65536, False),
    ("36", 36, 8, 65536, False),
    ("48", 48, 8, 65536, False),
    (None, 24, 8, 65535, False),
    (None, 24, 4, 65536, False),
    (None, 36, 8, 65536, False),
])
def test_v4_ht_config_is_local(monkeypatch, override, buffer_sms, ranks, capacity, local):
    import sys
    from vllm.model_executor.layers.fused_moe.prepare_finalize import deepep_ht
    from hcu_vllm_das.moe.channel_fp8_prepare import V4FlashHTPrepareAndFinalize

    class Config:
        def __init__(self, sms, chunk, *args):
            self.params = (sms, chunk)

        def get_nvl_buffer_size_hint(self, row_bytes, ranks):
            return row_bytes * ranks

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    if override is None:
        monkeypatch.delenv("VLLM_HCU_DEEPEP_NUM_SMS", raising=False)
    else:
        monkeypatch.setenv("VLLM_HCU_DEEPEP_NUM_SMS", override)
    buffer = NS(num_sms=buffer_sms)
    buffer.get_dispatch_config = lambda n: Config(buffer.num_sms, 6)
    buffer.get_combine_config = lambda n: Config(buffer.num_sms, 4)
    provider = NS(Buffer=buffer, Config=Config)
    monkeypatch.setitem(sys.modules, "deep_ep", provider)
    monkeypatch.setattr(deepep_ht, "deep_ep", provider, raising=False)
    ht = V4FlashHTPrepareAndFinalize(NS(num_nvl_bytes=capacity), ranks, 1, 0)
    expected = 48 if local else buffer_sms
    assert ht._get_dispatch_config().params == (expected, 6)
    assert ht._get_combine_config().params == (expected, 4)
    assert (ht._ht_configs is not None) == local
    assert buffer.num_sms == buffer_sms


@pytest.mark.parametrize("rows,expected", [
    (1, 32), (511, 32), (512, 32), (513, 16), (1024, 16), (1025, 8), (4096, 8),
])
def test_flash_mhc_prefill_policy(rows, expected):
    from hcu_vllm_das.models.dsv4_prefill import _SplitProjection
    from types import SimpleNamespace

    residual = SimpleNamespace(shape=(rows, 4, 4096))
    def op(*args, n_splits, **kwargs):
        return n_splits

    auto = _SplitProjection(op, "auto")
    assert auto(residual=residual) == auto(None, residual) == expected
    mega = _SplitProjection(op, "auto", mega_moe=True)
    assert mega(residual=residual) == mega(None, residual) == (1 if rows < 512 else 16 if rows == 512 else expected)
    assert _SplitProjection(op, 1)(None, residual) == 1
    assert _SplitProjection(op, 16, mega_moe=True)(None, residual) == 16


@pytest.mark.parametrize("chunks", [1, 3, 4, 5, 36, 37])
def test_v4_zeroing_chunk_coverage(chunks):
    from vllm.v1.worker.utils import KVBlockZeroer
    from hcu_vllm_das.dsv41.worker import _tune_v4_zeroing

    zeroer = object.__new__(KVBlockZeroer)
    arrays = (object(), object(), object())
    zeroer._meta = (*arrays, chunks, 1024, 32)
    _tune_v4_zeroing(zeroer)
    assert zeroer._meta[:3] == arrays and zeroer._meta[-1] == 32
    count, width = zeroer._meta[3:5]
    assert width == (4096 if chunks >= 4 else 1024)
    assert (count - 1) * width < chunks * 1024 <= count * width


def test_compact_zeroing_preserves_byte_offsets_and_tail():
    import torch
    from hcu_vllm_das.dsv41.worker import _compact_zeroing

    meta = (torch.tensor([1024, 2048, 3072], dtype=torch.uint64),
            torch.tensor([1024, 4096, 6000]), torch.tensor([1023, 4096, 5121]), 2, 4096, 3)
    flat = _compact_zeroing(meta)
    assert flat[3:] == (1, 4096, 4)
    assert [x.tolist() for x in flat[:3]] == [
        [1024, 2048, 3072, 3072 + 4096 * 4],
        [1024, 4096, 6000, 6000], [1023, 4096, 4096, 1025]]
    assert _compact_zeroing(flat) is flat


@pytest.mark.hcu
@pytest.mark.parametrize("compact", [False, True])
def test_v4_zeroing_masks_mixed_pages(compact):
    import torch
    from vllm.v1.worker.utils import KVBlockZeroer
    from hcu_vllm_das.dsv41.worker import _tune_v4_zeroing

    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("Requires HIP")
    zeroer = object.__new__(KVBlockZeroer)
    zeroer.device = torch.device("cuda")
    tensors = [torch.full((5, 6400), 7, device="cuda", dtype=torch.int32) for _ in range(3)]
    lengths = [1023, 4096, 5121]
    zeroer._meta = (
        torch.tensor([x.data_ptr() for x in tensors], device="cuda", dtype=torch.uint64),
        torch.full((3,), 6400, device="cuda", dtype=torch.int64),
        torch.tensor(lengths, device="cuda", dtype=torch.int64), 6, 1024, 3,
    )
    _tune_v4_zeroing(zeroer, compact=compact)
    zeroer.zero_block_ids([1, 4])
    for x, length in zip(tensors, lengths):
        ref = torch.full_like(x, 7)
        ref[[1, 4], :length] = 0
        assert torch.equal(x, ref)


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("rule", [
    "uniform", "partial", "ignored", "override", "custom", "nonzero_w2",
    "last_gate", "nonzero_up", "last_w3", "regex_w1", "redundant",
])
def test_expert_checkpoint_schemes(monkeypatch, role, rule):
    from hcu_vllm_das.models import dsv4_decode, dsv4_prefill

    prefix = "model.layers.5.ffn.experts"
    target = f"{prefix}.0.down_proj"
    ignore = []
    if rule == "partial":
        ignore = [target]
    elif rule == "ignored":
        ignore = [r"re:.*ffn\.experts\..*"]
    fp8 = dict(num_bits=8, type="float", symmetric=True)
    group = dict(targets=["Linear"], weights=dict(fp8, strategy="channel", dynamic=False),
                 input_activations=dict(fp8, strategy="token", dynamic=True))
    quant = dsv4_prefill.CompressedTensorsConfig.from_config(dict(
        config_groups={"base": group}, format="float-quantized", ignore=ignore))
    layer = object.__new__(dsv4_prefill.RoutedExperts)
    layer.ckpt_gate_proj_name = "gate_proj"
    layer.ckpt_up_proj_name = "up_proj"
    layer.ckpt_down_proj_name = "down_proj"
    layer.moe_config = NS(num_logical_experts=256, num_experts=272, num_local_experts=34)
    if rule == "override":
        quant.target_scheme_map[target] = dict(quant.target_scheme_map["Linear"],
                                               input_activations=None)
    elif rule == "custom":
        layer.ckpt_down_proj_name = "w2"
        quant.ignore = [f"{prefix}.0.w2"]
    elif rule == "nonzero_w2":
        quant.ignore = [f"{prefix}.7.w2"]
    elif rule == "last_gate":
        quant.ignore = [f"{prefix}.255.gate_proj"]
    elif rule in ("nonzero_up", "last_w3"):
        suffix = "42.up_proj" if rule == "nonzero_up" else "255.w3"
        quant.target_scheme_map[f"{prefix}.{suffix}"] = dict(
            quant.target_scheme_map["Linear"], input_activations=None)
    elif rule == "regex_w1":
        quant.ignore = [r"re:.*ffn\.experts\.19\.w1$"]
    elif rule == "redundant":
        quant.ignore = [f"{prefix}.256.down_proj", f"{prefix}.271.w2"]
    module = dsv4_prefill if role == "prefill" else dsv4_decode
    monkeypatch.setattr(module, "get_current_vllm_config", lambda: config("deep_gemm"))
    factory = "V4DeepGemm" if role == "prefill" else "create_channel_fp8_moe_method"
    monkeypatch.setattr(module, factory, lambda *args: args)
    if rule in ("uniform", "redundant"):
        w, a, moe, name = module._method(quant, layer, prefix)
        assert w.strategy == "channel" and a.strategy == "token"
        assert moe is layer.moe_config and name == prefix
    else:
        with pytest.raises(ValueError, match="Channel-FP8"):
            module._method(quant, layer, prefix)
    assert "RoutedExperts" not in quant.target_scheme_map


def test_pcp_draft_publication(prefill_platform):
    _, registry = prefill_platform
    assert registry.models["DSparkDraftModel"].class_name == "HcuV4DraftForCausalLM"
    registry.models["DSparkDraftModel"] = object()
    with pytest.raises(RuntimeError, match="draft registration"):
        port.check_health()


@pytest.mark.parametrize("key,value", [
    ("method", "mtp"), ("num_speculative_tokens", 4), ("moe_backend", "auto"),
    ("enable_adaptive_verification", True), ("draft_model_config", NS(enforce_eager=False)),
    ("draft_model_config", None), ("draft_model_config", NS(enforce_eager=True)),
])
def test_pcp_dspark_scope(key, value):
    cfg = config()
    spec = cfg.speculative_config = NS(method="dspark", moe_backend="deep_gemm",
        num_speculative_tokens=5, draft_model_config=NS(enforce_eager=True,
            hf_config=NS(model_type="deepseek_v4", dspark_block_size=5)))
    port.validate(cfg)
    setattr(spec, key, value)
    with pytest.raises(ValueError, match="DSpark 5"):
        port.validate(cfg)


@pytest.mark.parametrize("model,block", [("deepseek_v4", 3), ("deepseek_v41", 5)])
def test_validate_actual_draft(model, block):
    cfg = config()
    cfg.model_config.hf_config.dspark_block_size = 5
    draft = NS(enforce_eager=True, hf_config=NS(model_type=model, dspark_block_size=block))
    cfg.speculative_config = NS(method="dspark", moe_backend="deep_gemm",
                                num_speculative_tokens=5, draft_model_config=draft)
    with pytest.raises(ValueError, match="DSpark 5"):
        port.validate(cfg)


@pytest.mark.parametrize("dspark", [False, True])
def test_prefill_rejects_decode_auto_backend(dspark):
    cfg = config()
    if dspark:
        cfg.speculative_config = NS(method="dspark")
    cfg.additional_config = {"dsv4_all2all_backend": "deepep_auto"}
    with pytest.raises(ValueError, match="dsv4_all2all_backend"):
        port.validate(cfg)


def test_pcp_dspark_private_draft_config(monkeypatch, request):
    from test_dsv4_decode import _draft_quant_config
    from test_pcp_dspark_draft import native_draft_config
    from hcu_vllm_das.models import dsv4_decode
    from hcu_vllm_das.pcp_dspark_draft import moe_pcp_size

    request.getfixturevalue("prefill_platform")
    cfg = native_draft_config()
    cfg.quant_config = _draft_quant_config(monkeypatch, []).quant_config
    cfg.speculative_config.moe_backend = "deep_gemm"
    cfg.kernel_config = NS(moe_backend="deep_gemm_mega_moe")
    cfg.additional_config["hcu_static_eplb"] = {"num_redundant_experts": 16}
    cfg.additional_config["dsv4_all2all_backend"] = "deepep_auto"
    local = dsv4_decode._config(cfg, draft=True)
    assert not dsv4_decode.scope.use_auto(local)
    assert cfg.additional_config["dsv4_all2all_backend"] == "deepep_auto"
    assert local.parallel_config.prefill_context_parallel_size == 1
    assert moe_pcp_size(local) == 8
    assert "hcu_static_eplb" not in local.additional_config
    assert local.kernel_config.moe_backend == "deep_gemm"
    assert cfg.kernel_config.moe_backend == "deep_gemm_mega_moe"
    assert "hcu_static_eplb" in cfg.additional_config
    assert local.quant_config is not cfg.quant_config


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("rows", [0, 1, 8, 512])
def test_one_restore_per_c4_layer(monkeypatch, rows, fused):
    import torch
    from hcu_vllm_das.models import dsv4_attention as attn

    with torch.inference_mode():
        packed = torch.arange(rows * 2560, dtype=torch.float32).reshape(rows, 2560)
        main, index = packed.split((2048, 512), dim=-1)
        if not fused:
            main, index = main.clone(), index.clone()
        order = torch.arange(rows).flip(0)[:max(rows - 1, 1)]
        positions = torch.arange(len(order))
        calls = []

        def restore(x):
            calls.append(x)
            return x[order]

        meta = {"_v4_restore": (restore, positions)}
        monkeypatch.setattr(attn, "get_forward_context", lambda: NS(attn_metadata=meta))
        out = attn._restore_pair(main, index, restore)
        assert len(calls) == 1
        if fused:
            assert calls[0].data_ptr() == packed.data_ptr()
        for src, score in zip((main, index), out):
            result, pos, _ = attn._global_positions(None, (score, None, None))
            assert torch.equal(result, src[order])
            assert pos is positions
        assert len(calls) == 1
        meta.clear()
        assert attn._global_positions(None, (main, None, None)) is None


@pytest.mark.parametrize("indexer", [False, True])
@pytest.mark.parametrize("rows", [0, 1, 8, 512])
def test_bundle_kv_preserves_bits(indexer, rows):
    import torch
    from hcu_vllm_das.models.dsv4_attention import _restore_bundle

    with torch.inference_mode():
        kv = torch.randn(rows, 512, dtype=torch.bfloat16)
        scores = torch.randn(rows, 2560 if indexer else 1024)
        main, index = scores.split((2048, 512), -1) if indexer else (scores, None)
        order = torch.arange(rows).flip(0)
        calls = []

        def restore(packed):
            calls.append(packed)
            return packed[order]

        outputs = _restore_bundle(kv, main, index, restore)
        assert len(calls) == 1 and calls[0].dtype == torch.int32
        assert outputs[0].is_contiguous()
        for src, actual in zip((kv, main, index), outputs):
            if src is None:
                assert actual is None
            else:
                assert actual.dtype == src.dtype
                assert torch.equal(src[order].view(torch.int32), actual.view(torch.int32))


@pytest.mark.hcu
@pytest.mark.gfx938
@pytest.mark.parametrize("use_lt,stream_fp8", [(False, False), (True, False), (True, True)])
def test_prefill_fp8_stream_and_fallback(use_lt, stream_fp8, monkeypatch):
    import torch
    from hcu_vllm_das.models import dsv4_prefill as pre

    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("Requires HIP")
    if not torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.startswith("gfx938"):
        pytest.skip("Requires gfx938")
    kernel = object.__new__(pre._PrefillFP8)
    kernel.use_lt = use_lt
    kernel.stream_fp8 = stream_fp8
    calls = []
    native = getattr(torch, "_scaled_mm", None)
    if stream_fp8 and not callable(native):
        pytest.skip("Caller-stream FP8 requires torch._scaled_mm")

    def tracked(*args, **kwargs):
        calls.append((torch.cuda.current_stream(), kwargs["scale_a"].shape,
                      kwargs["scale_b"].shape))
        return native(*args, **kwargs)

    if callable(native):
        monkeypatch.setattr(torch, "_scaled_mm", tracked)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        gen = torch.Generator(device="cuda").manual_seed(37)
        for m, n, k in [(512, 32768, 1024), (1024, 4096, 2048), (1536, 1536, 4096),
                        (640, 4096, 2048), (2304, 1536, 4096), (4096, 4096, 2048),
                        (4096, 32768, 1024), (129, 1536, 4096)]:
            a = torch.randn(m, k, generator=gen, device="cuda").to(torch.float8_e4m3fn)
            w = torch.randn(n, k, generator=gen, device="cuda").to(torch.float8_e4m3fn)
            sa = torch.rand(m, 1, generator=gen, device="cuda")
            sb = torch.rand(n, 1, generator=gen, device="cuda")
            ref = pre.triton_scaled_mm(a, w.T, sa, sb, torch.bfloat16)
            expect_native = kernel.stream_fp8 and (m in (512, 1024, 1536) or m >= 2048)
            got = kernel.apply_scaled_mm(
                A=a, B=w.T, As=sa, Bs=sb, out_dtype=torch.bfloat16,
                bias=None, output_shape=(1, m, n))
            assert torch.cuda.current_stream() == stream
            assert got.shape == (1, m, n)
            expected = [(stream, (m, 1), (1, n))] if expect_native else []
            assert calls == expected
            calls.clear()
            if not expect_native and (not use_lt or m < 2048 or k == 2048):
                assert torch.equal(ref, got[0])
            else:
                rel = (got[0].float() - ref.float()).norm() / ref.float().norm()
                assert rel < 1e-4


@pytest.mark.parametrize("rows,actual,decode,pcp,expected", [
    (4096, 4096, 0, True, True), (2304, 2304, 0, True, True),
    (4096, 4000, 0, True, False), (4096, 4096, 1, True, False),
    (2304, 2304, 0, False, False), (256, 256, 0, True, False),
])
def test_direct_prefill_scope(monkeypatch, rows, actual, decode, pcp, expected):
    import torch
    from hcu_adapter.kernels import mla_sparse_prefill_dtk as mla
    from hcu_vllm_das.models import dsv4_attention as attn

    # Exercise the public contract even before the companion adapter lands.
    from contextlib import contextmanager

    active = []

    @contextmanager
    def scope(root, *, dsv4_direct=False):
        active.append((root, dsv4_direct))
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(mla, "zero_copy_output_scope", scope, raising=False)
    meta = {"swa": NS(num_decodes=decode, num_decode_tokens=decode,
                      num_prefill_tokens=actual)}
    if pcp:
        meta["_v4_restore"] = ()
    monkeypatch.setattr(attn, "get_forward_context", lambda: NS(attn_metadata=meta))
    monkeypatch.setattr(mla, "can_swap_prefill_output", lambda out: True, raising=False)
    layer = NS(swa_cache_layer=NS(prefix="swa"))
    output = torch.empty(rows, 64, 512, device="meta")

    def forward(self, q, kv, positions, out):
        assert bool(active) == expected
        if expected:
            assert active[-1][0] is out and active[-1][1] is True
        return out

    assert attn._direct_prefill(forward)(layer, output, None, None, output) is output
    assert not active


def test_foreign_draft_does_not_block_plain_prefill(prefill_platform, monkeypatch):
    monkeypatch.setattr(port, "_draft_entry", None)
    port.validate(config())
    cfg = config()
    cfg.speculative_config = NS(method="dspark")
    with pytest.raises(ValueError, match="foreign DSpark"):
        port.validate(cfg)


@pytest.mark.parametrize("case", ["missing_both", "missing_scope", "missing_check", "old_signature"])
def test_prefill_accepts_older_mla_adapter(monkeypatch, case):
    from hcu_adapter.kernels import mla_sparse_prefill_dtk as mla
    from hcu_vllm_das.models import dsv4_attention as attn

    # Specify both capabilities so the installed adapter cannot mask a missing one.
    if case in ("missing_both", "missing_scope"):
        monkeypatch.delattr(mla, "zero_copy_output_scope", raising=False)
    elif case == "old_signature":
        monkeypatch.setattr(mla, "zero_copy_output_scope", lambda output: None, raising=False)
    else:
        monkeypatch.setattr(mla, "zero_copy_output_scope",
                            lambda output, *, dsv4_direct=False: None, raising=False)
    if case in ("missing_both", "missing_check"):
        monkeypatch.delattr(mla, "can_swap_prefill_output", raising=False)
    else:
        monkeypatch.setattr(mla, "can_swap_prefill_output", lambda out: True, raising=False)

    forward = object()
    assert attn._direct_prefill(forward) is forward


def _flash_draft():
    import torch
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from hcu_vllm_das.models import dsv4_decode as dec

    proj = ReplicatedLinear.__new__(ReplicatedLinear)
    torch.nn.Module.__init__(proj)
    kernel = object.__new__(dec.TritonFP8ScaledMMLinearKernel)
    kernel.config = NS(activation_quant_key=dec.kFp8DynamicTokenSym)
    proj.scheme = NS(fp8_linear=kernel)
    draft = dec.HcuV4DraftForCausalLM.__new__(dec.HcuV4DraftForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.model = NS(main_proj=proj, combine_hidden_states=lambda x: x.sum(-1, keepdim=True))
    draft._pcp_prefill = True
    return draft


def test_flash_draft_projector_keeps_pcp_order(prefill_platform):
    import torch

    draft = _flash_draft()
    kernel = draft.model.main_proj.scheme.fp8_linear
    draft._pcp_prefill = False
    cfg = config()
    assert draft.get_pcp_context_projector(cfg) is None
    draft._pcp_prefill = True
    projector = draft.get_pcp_context_projector(cfg)
    aux = [torch.arange(24).reshape(8, 3) + i for i in range(3)]
    idx = torch.tensor([2, 7, 5, 3, 0, 4])
    expected = draft.combine_hidden_states(torch.cat([a[idx] for a in aux], dim=-1))
    assert torch.equal(projector(aux)[idx], expected)
    cfg.parallel_config.prefill_context_parallel_size = 1
    assert draft.get_pcp_context_projector(cfg) is None
    cfg.parallel_config.prefill_context_parallel_size = 8
    kernel.config.activation_quant_key = None
    assert draft.get_pcp_context_projector(cfg) is None


@pytest.mark.parametrize("case", ["profile", "decode", "missing", "bf16"])
def test_flash_draft_context_falls_back(monkeypatch, case):
    import torch
    from hcu_vllm_das.models import dsv4_decode as dec

    calls = []
    monkeypatch.setattr(dec.dspark.DSparkDeepseekV4ForCausalLM, "precompute_and_store_context_kv",
                        lambda self, *args: calls.append(args))
    monkeypatch.setattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert",
                        None if case == "missing" else lambda *args: pytest.fail("unexpected insert"),
                        raising=False)
    monkeypatch.setattr(dec.scope.dsv4_prefill, "is_active", lambda: case != "decode")
    draft = dec.HcuV4DraftForCausalLM.__new__(dec.HcuV4DraftForCausalLM)
    torch.nn.Module.__init__(draft)
    draft._pcp_prefill = case != "decode"
    # Keep the cache eligible unless the dtype itself is the fallback trigger.
    dtype = torch.bfloat16 if case == "bf16" else torch.uint8
    cache = NS(dtype=dtype, kv_cache=torch.zeros(1, dtype=dtype))
    draft.model = NS(layers=[NS(attn=NS(swa_cache_layer=cache))])
    slots = None if case == "profile" else [object()]
    states, positions = object(), object()
    draft.precompute_and_store_context_kv(states, positions, slots)
    assert calls == [(states, positions, slots)]


@pytest.mark.hcu
@pytest.mark.parametrize("rows", [17, 4096])
def test_flash_draft_kv_only_matches_core(rows):
    import torch
    from hcu_vllm_das.models import dsv4_decode as dec

    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("Requires HIP")
    gen = torch.Generator(device="cuda").manual_seed(17)
    states = torch.randn(rows, 512, generator=gen, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(rows, 32, generator=gen, device="cuda")
    positions = torch.arange(rows, device="cuda")
    slots = positions.clone()
    slots[::7] = -1
    original = torch.zeros((rows + 255) // 256, 256, 584, dtype=torch.uint8, device="cuda")
    actual = original.clone()
    attn = NS(swa_cache_layer=NS(kv_cache=original, block_size=256), n_local_heads=64,
              padded_heads=64, head_dim=512, eps=1e-6, q_lora_rank=2,
              rotary_emb=NS(cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=1)),
              fused_wqa_wkv=lambda x: (torch.cat((x[:, :2], x), dim=1), None),
              kv_norm=lambda kv: kv.contiguous())
    dec.dspark._insert_context_kv(attn, states, positions, slots)
    attn.swa_cache_layer.kv_cache = actual
    draft = dec.HcuV4DraftForCausalLM.__new__(dec.HcuV4DraftForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.model = NS(layers=[NS(attn=attn), NS(attn=attn)])
    draft._pcp_prefill = True
    draft.precompute_and_store_context_kv(states, positions, [slots, None])
    assert torch.count_nonzero(actual) > 0
    assert torch.equal(original, actual)


def test_flash_draft_profile_only_layer_keeps_workspace(monkeypatch):
    import torch
    from hcu_vllm_das.models import dsv4_decode as dec

    events = []
    monkeypatch.setattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert",
                        lambda kv, cache, slots, *args: events.append(("insert", slots)),
                        raising=False)
    attn = NS(swa_cache_layer=NS(kv_cache=torch.empty(1, dtype=torch.uint8), block_size=256),
              fused_wqa_wkv=lambda x: (x, None), q_lora_rank=1,
              kv_norm=lambda kv: events.append("norm") or kv, rotary_emb=NS(cos_sin_cache=None))
    draft = dec.HcuV4DraftForCausalLM.__new__(dec.HcuV4DraftForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.model = NS(layers=[NS(attn=attn), NS(attn=attn)])
    draft._pcp_prefill = True
    x = torch.zeros(1, 3)
    slots = torch.zeros(1, dtype=torch.long)
    draft.precompute_and_store_context_kv(x, slots, [None, slots])
    assert events == ["norm", "norm", ("insert", slots)]
    events.clear()
    with pytest.raises(ValueError):
        draft.precompute_and_store_context_kv(x, slots, [slots])
    assert not events


@pytest.mark.parametrize("layout", ["offset", "strided"])
def test_bundle_kv_with_unaligned_storage(layout):
    import torch
    from hcu_vllm_das.models.dsv4_attention import _restore_bundle

    raw = torch.arange(3 * 1024, dtype=torch.float32).reshape(3, 1024).bfloat16()
    kv = raw[:, 1:513] if layout == "offset" else raw[:, ::2]
    scores = torch.arange(3 * 128, dtype=torch.float32).reshape(3, 128)
    calls = []

    def restore(x):
        calls.append(x)
        return x.flip(0)

    out, main, index = _restore_bundle(kv, scores, None, restore)
    assert len(calls) == 1 and index is None
    assert torch.equal(out, kv.flip(0)) and torch.equal(main, scores.flip(0))


def test_compact_zeroing_rejects_inconsistent_segment_count():
    import torch
    from hcu_vllm_das.dsv41.worker import _compact_zeroing

    meta = (torch.tensor([1024, 2048], dtype=torch.uint64),
            torch.tensor([1024]), torch.tensor([512, 512]), 2, 4096, 2)
    assert _compact_zeroing(meta) is meta


@pytest.mark.parametrize("error", [
    "unsupported", "missing", "arch", "dtype", "oom", "device", "unknown",
])
def test_stream_fp8_capability_errors(monkeypatch, error):
    import torch
    from hcu_vllm_das.models import dsv4_prefill as pre

    failure = {"unsupported": RuntimeError("HIPBLAS_STATUS_NOT_SUPPORTED"),
               "missing": NotImplementedError("missing backend"),
               "arch": RuntimeError("torch._scaled_mm is only supported on CUDA devices "
                                    "with compute capability >= 9.0 or 8.9, or ROCm MI300+"),
               "dtype": RuntimeError("Float8_e4m3fn is only supported for ROCm MI300+"),
               "unknown": RuntimeError("invalid _scaled_mm matrix shape"),
               "oom": torch.OutOfMemoryError("OOM"),
               "device": RuntimeError("device fault")}[error]

    def fail(a, b, *, scale_a, scale_b, out_dtype):
        assert scale_a.shape == (len(a), 1) and scale_b.shape == (1, b.shape[1])
        raise failure

    monkeypatch.setattr(torch, "_scaled_mm", fail, raising=False)
    if error in ("arch", "dtype"):
        assert pre._probe_stream_fp8("meta") is None
    elif error in ("unsupported", "missing"):
        assert pre._probe_stream_fp8("meta") == {(2048, n, k) for n, k in pre._PROJECTIONS}
    else:
        with pytest.raises(type(failure), match=str(failure)):
            pre._probe_stream_fp8("meta")


def test_stream_fp8_probe_is_local_to_projection(monkeypatch):
    import torch
    from hcu_vllm_das.models import dsv4_prefill as pre

    def native(a, b, **kwargs):
        if b.shape == (2048, 4096):
            raise RuntimeError("HIPBLAS_STATUS_NOT_SUPPORTED")
        return a.new_empty((len(a), b.shape[1]), dtype=torch.bfloat16)

    monkeypatch.setattr(torch, "_scaled_mm", native, raising=False)
    assert pre._probe_stream_fp8("meta") == {(2048, 4096, 2048)}


def test_stream_fp8_stops_retrying_after_unsupported_arch(monkeypatch):
    import torch
    from hcu_vllm_das.models import dsv4_prefill as pre

    calls = []

    def unsupported(*args, **kwargs):
        calls.append("native")
        raise RuntimeError("torch._scaled_mm is only supported on CUDA devices")

    def fallback(a, b, *args):
        calls.append("triton")
        return a.new_empty((len(a), b.shape[1]), dtype=torch.bfloat16)

    monkeypatch.setattr(torch, "_scaled_mm", unsupported, raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(pre, "_prefill_mm", fallback)
    kernel = object.__new__(pre._PrefillFP8)
    kernel.use_lt = kernel.stream_fp8 = True
    w = torch.empty(4096, 2048, dtype=torch.float8_e4m3fn, device="meta")
    for m in (2304, 4096):
        out = kernel.apply_scaled_mm(
            A=w.new_empty((m, 2048)), B=w.T, out_dtype=torch.bfloat16,
            As=torch.ones(m, 1, device="meta"), Bs=torch.ones(4096, 1, device="meta"),
            bias=None, output_shape=(1, m, 4096))
        assert out.shape == (1, m, 4096)
        assert not kernel.stream_fp8
    assert calls == ["native", "triton", "triton"]


@pytest.mark.parametrize("failed_m", [512, 2304])
def test_fp8_fallback_is_local_to_rows_and_layer(monkeypatch, failed_m):
    import torch
    from hcu_vllm_das.models import dsv4_prefill as pre

    calls = []

    def native(a, b, **kwargs):
        calls.append(("native", len(a)))
        if len(a) != failed_m:
            return a.new_empty((len(a), b.shape[1]), dtype=torch.bfloat16)
        raise RuntimeError("HIPBLAS_STATUS_NOT_SUPPORTED")

    def triton(a, b, *args):
        calls.append(("triton", len(a)))
        return a.new_empty((len(a), b.shape[1]), dtype=torch.bfloat16)

    def stock(self, **kwargs):
        calls.append(("stock", len(kwargs["A"])))
        return kwargs["A"].new_empty(kwargs["output_shape"], dtype=kwargs["out_dtype"])

    monkeypatch.setattr(torch, "_scaled_mm", native, raising=False)
    monkeypatch.setattr(pre, "_prefill_mm", triton)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(pre.TritonFP8ScaledMMLinearKernel, "apply_scaled_mm", stock)
    w = torch.empty(4096, 2048, dtype=torch.float8_e4m3fn, device="meta")

    def apply(layer, m):
        out = layer.apply_scaled_mm(
            A=w.new_empty((m, 2048)), B=w.T, out_dtype=torch.bfloat16,
            As=torch.ones(m, 1, device="meta"), Bs=torch.ones(4096, 1, device="meta"),
            bias=None, output_shape=(1, m, 4096))
        assert out.shape == (1, m, 4096)

    first, other = (object.__new__(pre._PrefillFP8) for _ in range(2))
    first.stream_fp8 = other.stream_fp8 = True
    good = [m for m in (512, 1024, 1536, 4096) if m != failed_m]
    for m in [*good, failed_m, failed_m, *good, 640]:
        apply(first, m)
    apply(other, failed_m)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    apply(first, 1536)
    hits = [("native", m) for m in good]
    miss = ("stock" if failed_m == 512 else "triton", failed_m)
    assert calls == [*hits, ("native", failed_m), miss, miss, *hits, ("stock", 640),
                     ("native", failed_m), miss, ("stock", 1536)]


@pytest.mark.parametrize("case", ["kv_only", "disabled", "missing", "bf16", "fp8", "padded"])
def test_draft_profile_core_query_workspace(monkeypatch, case):
    import weakref
    import torch
    from hcu_vllm_das.models import dsv4_decode as dec

    monkeypatch.setattr(dec.scope.dsv4_prefill, "is_active", lambda: True)
    monkeypatch.setattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert",
                        None if case == "missing" else lambda *args: pytest.fail("cache write"),
                        raising=False)
    draft = dec.HcuV4DraftForCausalLM.__new__(dec.HcuV4DraftForCausalLM)
    torch.nn.Module.__init__(draft)
    draft._pcp_prefill = case not in ("disabled", "padded")
    states = torch.empty(32768, 4096, dtype=torch.bfloat16, device="meta")
    events, refs = [], []
    new_empty = torch.Tensor.new_empty

    def allocate(tensor, shape, **kwargs):
        # The input must still be live when the separate Q output is allocated.
        live = [ref() for ref in refs if ref() is not None]
        assert len(live) == (0 if events[-1] == "norm" else 1)
        out = new_empty(tensor, shape, **kwargs)
        events.append(("query", out.shape, out.dtype, out.device))
        refs.append(weakref.ref(out))
        return out

    def project(x):
        assert all(ref() is None for ref in refs)
        events.append("project")
        return x, None

    def layer(dtype):
        # The empty placeholder has not yet been bound to the SWA cache.
        cache = NS(dtype=dtype, kv_cache=torch.empty(0))
        return NS(attn=NS(swa_cache_layer=cache, n_local_heads=64, head_dim=512,
                          padded_heads=128 if case == "padded" else 64,
                          fused_wqa_wkv=project, q_lora_rank=3584,
                          kv_norm=lambda x: events.append("norm") or x))

    second = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}.get(case, torch.uint8)
    layers = [layer(torch.uint8), layer(second)]
    draft.model = NS(layers=layers)
    draft.model.precompute_and_store_context_kv = (
        lambda *args: dec.dspark.DSparkDeepseekV4Model.precompute_and_store_context_kv(
            draft.model, *args))
    monkeypatch.setattr(torch.Tensor, "new_empty", allocate)
    draft.precompute_and_store_context_kv(states, None)
    query = ("query", (32768, 64, 512), states.dtype, states.device)
    heads = 128 if case == "padded" else 64
    padded = ("query", (32768, heads, 512), states.dtype, states.device)
    projection = ["project", "norm"]
    if case == "kv_only":
        assert events == projection * 2
    else:
        outputs = {torch.uint8: [padded], torch.bfloat16: [],
                   torch.float8_e4m3fn: [("query", query[1], torch.float8_e4m3fn, states.device)]}
        assert events == projection + [query, padded] + projection + [query] + outputs[second]
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("fail", [False, True])
def test_draft_profile_global_context_restores_worker(monkeypatch, fail):
    import torch
    from hcu_adapter.bridges.vllm_worker import Worker
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from hcu_vllm_das.dsv41 import worker

    events = []
    spec = object.__new__(DFlashSpeculator)
    spec.hidden_states = torch.empty(32768, 2)
    spec.context_positions = torch.zeros(32768, dtype=torch.long)

    def combine(states):
        events.append(("project", states.shape))
        return states[:, :2]

    def kv(states, positions, slots):
        assert slots is None and len(positions) == len(states)
        events.append(("kv", states.shape))
        if fail:
            raise torch.OutOfMemoryError("draft profile")

    store = spec._store_hidden_states

    def checked_store(tokens, hidden, aux):
        assert hidden.shape == (32768, 2)
        assert all(x.shape == hidden.shape for x in aux)
        return store(tokens, hidden, aux)

    spec._store_hidden_states = checked_store
    spec.model = NS(combine_hidden_states=combine, precompute_and_store_context_kv=kv)
    spec.propose = original = lambda **kw: events.append(("local", len(kw["last_hidden_states"])))
    cfg = config()
    cfg.speculative_config = NS(method="dspark")
    runner = NS(max_num_tokens=32768, max_num_reqs=64, speculator=spec, pcp_manager=object())
    instance = object.__new__(worker.HcuDSV41PcpWorker)
    instance.vllm_config = cfg
    instance.parallel_config = cfg.parallel_config
    instance.model_runner = runner
    instance.rank = 0
    monkeypatch.setattr(worker, "_check_v4_collectives", lambda *_: None)
    monkeypatch.setattr(instance, "_uses_pcp_channel_fp8", lambda: True)

    def profile(self):
        assert runner.max_num_tokens == 4224
        x = torch.zeros(4224, 2)
        spec.propose(is_profile=True, skip_attn_for_dummy_run=True,
                     last_hidden_states=torch.zeros(4224, 8), aux_hidden_states=[x, x, x])
        return 41

    monkeypatch.setattr(Worker, "determine_available_memory", profile)
    if fail:
        with pytest.raises(torch.OutOfMemoryError, match="draft profile"):
            instance.determine_available_memory()
    else:
        assert instance.determine_available_memory() == 41
    assert events[:2] == [("project", (32768, 6)), ("kv", (32768, 2))]
    assert events[2:] == ([] if fail else [("local", 4224)])
    assert runner.max_num_tokens == 32768 and spec.propose is original


@pytest.mark.parametrize("mismatch", [False, True])
def test_pcp_policy_consensus(monkeypatch, mismatch):
    import torch
    import vllm.distributed as dist
    from hcu_vllm_das.dsv41.worker import _check_v4_collectives
    from hcu_vllm_das.models.dsv4_attention import V4Attention

    layer = object.__new__(V4Attention)
    layer._bundle_kv, layer._pair_scores = True, False
    pcp = NS(world_size=8, cpu_group=object())
    monkeypatch.setattr(dist, "get_pcp_group", lambda: pcp)

    def gather(items, policy, group):
        assert group is pcp.cpu_group and len(items) == 8
        assert policy == (((True, False),), False)
        items[:] = [policy] * 8
        if mismatch:
            items[-1] = (((False, True),), False)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    runner = NS(model=NS(modules=lambda: [layer]))
    if mismatch:
        with pytest.raises(RuntimeError, match="PCP ranks disagree"):
            _check_v4_collectives(runner, config())
    else:
        _check_v4_collectives(runner, config())


@pytest.fixture
def isolated_projection(monkeypatch):
    from vllm.v1.worker.gpu import model_runner as mr, pcp_manager as pcp
    from hcu_vllm_das.dsv41 import prefill_sample_rpc as rpc

    monkeypatch.setenv(rpc.RANK_LOCAL_PROJ_ENV, "1")
    monkeypatch.setattr(rpc, "_installed", dict(rpc._installed))
    monkeypatch.setattr(mr.GPUModelRunner, "sample_tokens", mr.GPUModelRunner.sample_tokens)
    if not hasattr(pcp.PCPManager, "restore_sampled_hidden_states"):
        monkeypatch.setattr(pcp.PCPManager, "restore_sampled_hidden_states", None, raising=False)
        monkeypatch.delattr(pcp.PCPManager, "restore_sampled_hidden_states")


@pytest.mark.parametrize("case", ["disabled", "unsupported", "opt_out", "enabled", "mismatch"])
def test_pcp_projection_policy(prefill_platform, isolated_projection, monkeypatch, case):
    from unittest.mock import Mock

    import torch
    import vllm.distributed as dist
    from vllm.v1.worker.gpu import model_runner as mr, pcp_manager as pcp
    from hcu_vllm_das.dsv41 import prefill_sample_rpc as rpc, worker

    cfg = config()
    cfg.speculative_config = NS(method="dspark")
    draft = _flash_draft()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if case == "disabled" else "1")
    if case in ("unsupported", "mismatch"):
        draft.model.main_proj.scheme.fp8_linear.config.activation_quant_key = None
    if case == "opt_out":
        monkeypatch.setenv(rpc.RANK_LOCAL_PROJ_ENV, "0")

    sample = mr.GPUModelRunner.sample_tokens
    restore = vars(pcp.PCPManager).get("restore_sampled_hidden_states", rpc._MISSING)
    install = Mock(wraps=rpc.install_rank_local_projection)
    monkeypatch.setattr(rpc, "install_rank_local_projection", install)
    runner = NS(model=NS(modules=lambda: []), speculator=NS(model=draft))
    group = NS(world_size=8, cpu_group=object())
    monkeypatch.setattr(dist, "get_pcp_group", lambda: group)
    policies = []

    def gather(items, policy, group):
        policies.append(policy)
        items[:] = [policy] * len(items)
        if case == "mismatch":
            items[-1] = ((), True)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    if case == "mismatch":
        with pytest.raises(RuntimeError, match="PCP ranks disagree"):
            worker._check_v4_collectives(runner, cfg)
    else:
        worker._check_v4_collectives(runner, cfg)
    assert policies == [((), case == "enabled")]
    if case != "enabled":
        assert mr.GPUModelRunner.sample_tokens is sample
        assert vars(pcp.PCPManager).get("restore_sampled_hidden_states", rpc._MISSING) is restore
    if case in ("disabled", "unsupported", "mismatch"):
        install.assert_not_called()


@pytest.mark.parametrize("prompt_scores", [False, True])
def test_flash_draft_runner_projection(prefill_platform, isolated_projection, monkeypatch, prompt_scores):
    """Drive the audited Core sampler up to the DFlash context store."""
    import inspect
    from contextlib import nullcontext
    from dataclasses import dataclass
    from unittest.mock import Mock

    import numpy as np
    import torch
    from vllm.v1.worker.gpu import model_runner as mr, pcp_manager as pcp
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from hcu_vllm_das.dsv41 import prefill_sample_rpc as rpc

    # Exercise installation even when the V4.1 extension was not loaded.
    assert rpc.install_rank_local_projection()
    sample = inspect.unwrap(mr.GPUModelRunner.sample_tokens)
    monkeypatch.setitem(sample.__globals__, "AsyncOutput", Mock())
    monkeypatch.setitem(sample.__globals__, "use_workspace_lane", lambda _: nullcontext())

    @dataclass
    class Batch:
        logits_indices: torch.Tensor
        positions: torch.Tensor
        input_ids: torch.Tensor
        num_reqs = 1
        num_tokens = 4
        num_draft_tokens = 0
        is_prefilling_np = np.array([True])
        idx_mapping_np = np.array([0])
        idx_mapping = torch.tensor([0])
        req_ids = ["r"]
        query_start_loc = torch.tensor([0, 4])

    batch = Batch(torch.tensor([3]), torch.arange(4), torch.arange(4))
    manager = object.__new__(pcp.PCPManager)
    manager._global_batch = batch
    manager._hidden_restore_idx = torch.tensor([3, 1, 2, 0])
    gathered = []

    def gather(rows, dim):
        gathered.append(tuple(rows.shape))
        return rows

    monkeypatch.setattr(pcp, "get_pcp_group", lambda: NS(all_gather=gather))
    hidden = torch.arange(8).reshape(4, 2)
    aux = [hidden + i for i in range(3)]
    draft = _flash_draft()
    spec = object.__new__(DFlashSpeculator)
    spec.model = draft
    spec.hidden_states = torch.empty(4, 1, dtype=hidden.dtype)

    class Stored(Exception):
        pass

    def propose(batch, attn, slots, last, states, *args, **kwargs):
        spec._store_hidden_states(batch.num_tokens, last, states)
        raise Stored

    state = Mock(input_batch=batch, hidden_states=hidden, aux_hidden_states=aux,
                 num_spec_tokens_to_schedule=0)
    runner = Mock(execute_model_state=state, pcp_manager=manager, is_last_pp_rank=True,
                  batch_sharder=None, pp_handler=None, vllm_config=config(),
                  speculator=NS(model=draft, propose=propose, supports_mm_inputs=False),
                  aux_output_connector=None, model=NS(compute_logits=Mock()))
    runner.prompt_logprobs_worker.uses_prompt_logprobs = np.array([prompt_scores])
    runner.prompt_logprobs_worker.token_id_scores = {}
    runner.sample.return_value = Mock(), 1, 0
    with pytest.raises(Stored):
        sample(runner, None)
    expected = draft.combine_hidden_states(torch.cat(aux, dim=-1))[manager._hidden_restore_idx]
    assert torch.equal(spec.hidden_states, expected)
    assert gathered == ([(4, 2)] * 4 if prompt_scores else [(1, 2), (4, 1)])
