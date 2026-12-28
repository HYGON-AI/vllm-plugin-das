"""CPU contracts for PCP MegaMoE; native GPU execution is not tested here."""
from types import SimpleNamespace as NS
import pytest
import torch
from hcu_vllm_das.moe.dsv41_megamoe import MegaExperts, MegaPrepare, validate_config, provider

@pytest.mark.parametrize("rows",[0,1,7])
def test_collective_empty_rank_and_no_weight_rescaling(monkeypatch,rows):
    monkeypatch.setattr(torch.cuda,"is_current_stream_capturing",lambda:False)
    calls=[]
    class Vendor:
        def mega_moe_preprocess(self,x,ids,weights,buf,n):
            calls.append(("pre",n,ids.clone(),weights.clone()))
        def fp8_mega_moe(self,out,l1,l2,buf,**kw):
            calls.append(("launch",out.shape[0],kw));out.fill_(3)
    expert=object.__new__(MegaExperts)
    expert.moe_config=NS(hidden_dim=8,experts_per_token=2)
    expert.quant_config=NS(gemm1_clamp_limit=7.0)
    expert.buffer=NS(num_max_tokens_per_rank=16)
    expert.mega=Vendor();expert.l1=expert.l2=None
    x=torch.zeros(rows,8,dtype=torch.bfloat16)
    ids=torch.zeros(rows,2,dtype=torch.int64);weights=torch.full((rows,2),0.25)
    out=torch.empty_like(x);expert.run(out,x,ids,weights)
    assert calls[-1][0:2]==("launch",rows)
    assert calls[-1][2]["activation_clamp"]==7.0
    assert len(calls)==(2 if rows else 1)
    if rows:assert torch.equal(calls[0][3],weights)
    assert torch.equal(out,torch.full_like(out,3))


def test_prepare_reuses_core_passthrough():
    from vllm.model_executor.layers.fused_moe.prepare_finalize.passthrough import PassThroughPrepareAndFinalize
    prepare = MegaPrepare()
    assert MegaPrepare.prepare is PassThroughPrepareAndFinalize.prepare
    assert MegaPrepare.finalize is PassThroughPrepareAndFinalize.finalize
    assert prepare.output_is_reduced() and not prepare.supports_deferred_moe_finalize()
    assert prepare.topk_indices_dtype() is torch.int64


def test_native_provider_signature():
    from deepgemm import mega

    assert provider() is mega


@pytest.mark.parametrize("write_outputs",[False,True])
def test_startup_probe_rejects_nonexecuting_vendor(write_outputs):
    from hcu_vllm_das.moe.dsv41_megamoe import preflight_staging
    class Vendor:
        def mega_moe_preprocess(self,x,ids,weights,buf,rows):
            if write_outputs:
                buf.topk_idx.copy_(ids);buf.topk_weights.copy_(weights)
                sf=x.float().abs().amax(-1)*torch.tensor(1/448,dtype=torch.float32)
                buf.x.copy_((x.float()/sf[:,None]).to(buf.x.dtype));buf.x_sf.copy_(sf)
    vendor=Vendor()
    if write_outputs:
        preflight_staging(vendor,"cpu")
    else:
        with pytest.raises(RuntimeError,match="startup execution probe"):
            preflight_staging(vendor,"cpu")


def test_rejected_reload_latches_forward_failure():
    from hcu_vllm_das.moe.dsv41_megamoe import HcuDSV41MegaMoEMethod
    method=object.__new__(HcuDSV41MegaMoEMethod)
    method._processed=True;method._failure=None
    with pytest.raises(RuntimeError,match="postprocessed twice"):
        method.process_weights_after_loading(None)
    with pytest.raises(RuntimeError,match="postprocessed twice"):
        method.apply(None,None,None,None,None,None)


def test_staging_routing_dtype_ignores_bf16_default():
    from hcu_vllm_das.moe.dsv41_megamoe import preflight_staging
    class Vendor:
        def mega_moe_preprocess(self,x,ids,weights,buf,rows):
            assert weights.dtype == buf.topk_weights.dtype == torch.float32
            assert buf.x_sf.dtype == torch.float32
            buf.topk_idx.copy_(ids);buf.topk_weights.copy_(weights)
            sf=x.float().abs().amax(-1)*torch.tensor(1/448,dtype=torch.float32)
            buf.x.copy_((x.float()/sf[:,None]).to(buf.x.dtype));buf.x_sf.copy_(sf)
    previous=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        preflight_staging(Vendor(),"cpu")
    finally:
        torch.set_default_dtype(previous)


def test_incompatible_native_pool_is_destroyed_before_rejection():
    from hcu_vllm_das.moe.dsv41_megamoe import make_buffer
    destroyed=[]
    class Vendor:
        def get_symm_buffer_for_mega_moe(self,*args,**kwargs):
            return NS(l1_acts=NS(shape=(61441,5120)),l2_acts=NS(shape=(128,2304)),
                      destroy=lambda:destroyed.append(True))
    with pytest.raises(RuntimeError,match="pool capacity"):
        make_buffer(Vendor(),NS(size=lambda:8),392,2048,6,5120,2304)
    assert destroyed==[True]


def test_staging_rejects_division_at_fp8_midpoint():
    from hcu_vllm_das.moe.dsv41_megamoe import preflight_staging
    class DividingVendor:
        def mega_moe_preprocess(self,x,ids,weights,buf,rows):
            scale=x.float().abs().amax(-1)/448
            buf.x.copy_((x.float()/scale[:,None]).to(buf.x.dtype))
            buf.x_sf.copy_(scale)
            buf.topk_idx.copy_(ids);buf.topk_weights.copy_(weights)
    with pytest.raises(RuntimeError,match="rounding/scale contract"):
        preflight_staging(DividingVendor(),"cpu")


def test_staging_checks_known_bf16_fp8_midpoint_bytes():
    from hcu_vllm_das.moe.dsv41_megamoe import preflight_staging
    class Vendor:
        def mega_moe_preprocess(self,x,ids,weights,buf,rows):
            scale=x.float().abs().amax(-1)*torch.tensor(1/448,dtype=torch.float32)
            q=(x.float()/scale[:,None]).to(buf.x.dtype)
            assert int(scale[0].view(torch.int32)) == 0x3be00001
            assert int(q.view(torch.uint8)[0,1]) == 0xdf
            buf.x.copy_(q);buf.x_sf.copy_(scale)
            buf.topk_idx.copy_(ids);buf.topk_weights.copy_(weights)
    preflight_staging(Vendor(),"cpu")



def mega_config():
    config = NS(
        parallel_config=NS(tensor_parallel_size=1, data_parallel_size=1,
            pipeline_parallel_size=1, enable_expert_parallel=True,
            prefill_context_parallel_size=8, decode_context_parallel_size=1,
            worker_cls="auto", enable_dbo=False, enable_eplb=False,
            expert_placement_strategy="linear"),
        model_config=NS(enforce_eager=True, enable_sleep_mode=False,
            quantization="hcu_dsv41_channel_fp8", hf_config=NS(model_type="deepseek_v41")),
        kernel_config=NS(moe_backend="deep_gemm_mega_moe"),
        speculative_config=None, offload_config=None, load_config=NS(load_format="auto"),
        cache_config=NS(swa_bounded_replay=False))
    moe = NS(pcp_size=8, ep_size=8, num_experts=384, num_logical_experts=384,
        moe_parallel_config=NS(use_deepep_ht_kernels=True),
        in_dtype=torch.bfloat16, is_sequence_parallel=False, has_bias=False,
        is_lora_enabled=False, is_act_and_mul=True, activation=NS(value="silu"),
        experts_per_token=6, hidden_dim=5120, intermediate_size_per_partition=2304,
        swiglu_alpha=None, swiglu_beta=None, swiglu_limit=None, activation_situ_beta=None,
        activation_situ_linear_beta=None, skip_final_all_reduce=False)
    return config, moe


def test_target_contract_and_excluded_features():
    config, moe = mega_config()
    validate_config(config, moe)
    for owner, name, value, message in [
        (config, "speculative_config", object(), "speculative"),
        (config.cache_config, "swa_bounded_replay", True, "replay"),
        (config.parallel_config, "enable_eplb", True, "EPLB"),
        (moe, "num_experts", 392, "redundant"),
        (moe, "experts_per_token", 3, "target shape"),
        (config.model_config, "enforce_eager", False, "eager"),
        (config.parallel_config, "tensor_parallel_size", 2, "TP1"),
    ]:
        previous = getattr(owner, name)
        setattr(owner, name, value)
        with pytest.raises(ValueError, match=message):
            validate_config(config, moe)
        setattr(owner, name, previous)


def test_fp8_target_admits_swa_replay_and_eager_dspark(monkeypatch):
    from hcu_vllm_das.moe import dsv41_megamoe as module
    from hcu_vllm_das.moe.dsv41_deepgemm import (
        ChannelDeepGemmExperts, HcuDSV41DeepGemmMethod,
    )

    config, moe = mega_config()
    config.cache_config.swa_bounded_replay = True
    config.kernel_config.moe_backend = "deep_gemm"
    moe.max_num_tokens = 32768
    monkeypatch.setattr(module, "get_current_vllm_config", lambda: config)
    method = HcuDSV41DeepGemmMethod(None, None, moe, "experts")
    assert method.experts_cls is ChannelDeepGemmExperts

    config.kernel_config.moe_backend = "deep_gemm_mega_moe"
    config.speculative_config = NS(
        method="dspark", moe_backend="deep_gemm", draft_load_config=None,
        draft_model_config=NS(enforce_eager=True),
    )
    method = module.HcuDSV41MegaMoEMethod(None, None, moe, "experts")
    assert method.experts_cls is module.PCPMegaExperts
    assert method.supports_eplb
    assert not module.HcuDSV41PCP4MegaMoEMethod.supports_static_eplb
    config.speculative_config.draft_model_config.enforce_eager = False
    with pytest.raises(ValueError, match="speculative decoding"):
        module.HcuDSV41MegaMoEMethod(None, None, moe, "experts")


def _fp8_dspark_config(monkeypatch, mode):
    from test_pcp_dspark import config as dspark_config

    monkeypatch.setenv("HCU_VLLM_PCP_IMPL", "native")
    _, moe = mega_config()
    cfg = dspark_config()
    cfg.kernel_config.moe_backend = "deep_gemm_mega_moe"
    cfg.model_config.quantization = "hcu_dsv41_channel_fp8"
    cfg.model_config.hf_config.n_routed_experts = 384
    spec = cfg.speculative_config
    spec.moe_backend = "deep_gemm"
    spec.draft_load_config = None
    spec.draft_model_config.hf_config.dspark_n_routed_experts = 128
    spec.draft_model_config.get_num_experts = lambda: 384
    cfg.load_config = NS(load_format="safetensors")
    cfg.additional_config = {}
    if mode != "no-eplb":
        key = "expert_map_record_path" if mode == "calibrate" else "expert_map_path"
        cfg.additional_config["hcu_static_eplb"] = {key: "/tmp/proposal.json"}
    cfg.parallel_config.enable_ep_weight_filter = False
    return cfg, moe


@pytest.mark.parametrize("target,override", [
    ("deep_gemm", None),
    ("deep_gemm", "deep_gemm"),
    ("deep_gemm_mega_moe", "deep_gemm"),
])
def test_fp8_pcp_dspark_uses_effective_draft_backend(monkeypatch, target, override):
    from copy import copy
    from hcu_vllm_das.pcp_dspark_draft import draft_config, moe_pcp_size

    cfg, moe = _fp8_dspark_config(monkeypatch, "no-eplb")
    cfg.kernel_config.moe_backend = moe.moe_backend = target
    cfg.speculative_config.moe_backend = override
    cfg.speculative_config.target_parallel_config = cfg.parallel_config
    validate_config(cfg, moe, supports_dspark=True)

    # Replicated draft attention retains the target EP group. Exercise the
    # actual draft config to catch disagreement with the target admission.
    replicated = copy(cfg)
    replicated.parallel_config = copy(cfg.parallel_config)
    replicated.parallel_config.prefill_context_parallel_size = 1
    draft = draft_config(replicated)
    assert draft.kernel_config.moe_backend == "deep_gemm"
    assert moe_pcp_size(draft) == 8
    assert cfg.kernel_config.moe_backend == target
    assert cfg.speculative_config.moe_backend == override


@pytest.mark.parametrize("target,layer,override", [
    ("deep_gemm_mega_moe", "deep_gemm_mega_moe", None),
    ("auto", "deep_gemm", None),
    ("deep_gemm", "deep_gemm_mega_moe", None),
    ("deep_gemm", "deep_gemm", "auto"),
    ("deep_gemm", "deep_gemm", "deep_gemm_mega_moe"),
])
def test_fp8_pcp_dspark_rejects_unsupported_draft_backend(monkeypatch, target, layer, override):
    cfg, moe = _fp8_dspark_config(monkeypatch, "no-eplb")
    cfg.kernel_config.moe_backend = target
    moe.moe_backend = layer
    cfg.speculative_config.moe_backend = override
    with pytest.raises(ValueError, match="deep_gemm draft"):
        validate_config(cfg, moe, supports_dspark=True)


def test_pcp_dspark_backend_inheritance_is_scoped_to_channel_fp8(monkeypatch):
    cfg, moe = _fp8_dspark_config(monkeypatch, "no-eplb")
    cfg.kernel_config.moe_backend = moe.moe_backend = "deep_gemm"
    cfg.model_config.quantization = "hcu_dsv41_ct_w4a8"
    cfg.speculative_config.moe_backend = None
    with pytest.raises(ValueError, match="deep_gemm draft"):
        validate_config(cfg, moe, supports_dspark=True)


@pytest.mark.parametrize("mode", ["no-eplb", "calibrate", "deploy"])
def test_pcp_dspark_rejects_ep_weight_filter(monkeypatch, mode):
    cfg, moe = _fp8_dspark_config(monkeypatch, mode)
    validate_config(cfg, moe, supports_dspark=True, supports_static_eplb=True)
    cfg.parallel_config.enable_ep_weight_filter = True
    with pytest.raises(ValueError, match="--enable-ep-weight-filter"):
        validate_config(cfg, moe, supports_dspark=True, supports_static_eplb=True)
    if mode != "deploy":
        cfg.speculative_config = None
        validate_config(cfg, moe, supports_static_eplb=True)


@pytest.mark.parametrize("mode", ["no-eplb", "calibrate", "deploy"])
@pytest.mark.parametrize("dspark", [False, True], ids=["no-draft", "safe-draft"])
@pytest.mark.parametrize("target", [
    "sharded_state", "runai_streamer_sharded", "tensorizer", "safetensors",
])
def test_fp8_megamoe_checks_target_loader_independently(monkeypatch, mode, dspark, target):
    from vllm.config.load import LoadConfig
    from hcu_vllm_das.moe import dsv41_megamoe as module

    cfg, moe = _fp8_dspark_config(monkeypatch, mode)
    cfg.load_config = LoadConfig(load_format=target)
    if dspark:
        cfg.speculative_config.draft_load_config = LoadConfig(load_format="safetensors")
    else:
        cfg.speculative_config = None
    cfg.parallel_config.worker_cls = "auto"
    moe.max_num_tokens = 32768
    monkeypatch.setattr(module, "get_current_vllm_config", lambda: cfg)
    if target == "safetensors":
        module.HcuDSV41MegaMoEMethod(None, None, moe, "experts")
    else:
        with pytest.raises(ValueError, match=f"--load-format {target}"):
            module.HcuDSV41MegaMoEMethod(None, None, moe, "experts")


@pytest.mark.parametrize("target,draft,blocked", [
    ("safetensors", "sharded_state", "sharded_state"),
    ("safetensors", "runai_streamer_sharded", "runai_streamer_sharded"),
    ("auto", "tensorizer", "tensorizer"),
    ("sharded_state", None, "sharded_state"),
    ("runai_streamer_sharded", None, "runai_streamer_sharded"),
    ("tensorizer", None, "tensorizer"),
    ("auto", None, None),
    ("safetensors", "runai_streamer", None),
])
def test_fp8_megamoe_checks_effective_dspark_loader(target, draft, blocked):
    from vllm.config.load import LoadConfig

    cfg, moe = mega_config()
    cfg.load_config = LoadConfig(load_format=target)
    cfg.speculative_config = NS(
        method="dspark", moe_backend="deep_gemm", draft_model_config=NS(enforce_eager=True),
        draft_load_config=LoadConfig(load_format=draft) if draft else None,
    )
    if blocked:
        owner = "DSpark" if draft else "target"
        with pytest.raises(ValueError, match=f"{owner}.*{blocked}"):
            validate_config(cfg, moe, supports_dspark=True)
    else:
        validate_config(cfg, moe, supports_dspark=True)


@pytest.mark.parametrize("rows,expected", [(0, [0, 0, 0]), (6, [4, 2, 0]), (10, [4, 4, 2])])
def test_fp8_replay_tiles_follow_common_pcp_extent(monkeypatch, rows, expected):
    from hcu_vllm_das.moe import dsv41_megamoe as module

    monkeypatch.setattr(module, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(module, "get_forward_context",
                        lambda: NS(batch_descriptor=NS(num_tokens=10)))
    seen = []

    def launch(self, output, x, ids, weights):
        seen.append(x.shape[0])
        output.copy_(x)
        assert torch.equal(ids, x) and torch.equal(weights, x)

    monkeypatch.setattr(MegaExperts, "run", launch)
    experts = object.__new__(module.PCPMegaExperts)
    experts.buffer = NS(num_max_tokens_per_rank=4)
    tokens = torch.arange(rows).reshape(-1, 1)
    output = torch.empty_like(tokens)
    experts.run(output, tokens, tokens, tokens)
    assert seen == expected
    assert torch.equal(output, tokens)


def test_identity_routes_and_no_redundant_factory():
    from hcu_vllm_das.models import v41_pcp as model
    from vllm.models.deepseek_v41.amd import model as native
    assert model._DECODER_INIT.__globals__["DeepseekV4MoE"] is model.HcuV41PcpMoE
    assert model.HcuV41PcpMoE.__mro__[1] is native.DeepseekV4MoE
    ids = torch.tensor([[1, 5], [7, 2]])
    x = torch.ones(2, 8)
    weights = torch.full((2, 2), .25)
    result = MegaPrepare().prepare(x, weights, ids, 384, None, False, None, True)
    assert result[0] is x and result[3:] == (None, None)


def test_mega_native_modular_instance():
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    _, moe = mega_config()
    quant = FusedMoEQuantConfig.make(
        torch.float8_e4m3fn, per_act_token_quant=True, per_out_ch_quant=True)
    experts = MegaExperts(moe, quant, NS(), None, None, NS())
    assert experts.expects_unquantized_inputs
    assert experts._supports_parallel_config(NS(use_deepep_ht_kernels=True,
                                                use_deepep_ll_kernels=False))
    assert experts.supports_expert_map()


def test_pcp_reports_ep_local_expert_count(monkeypatch):
    from hcu_vllm_das.models import v41_pcp as model
    from vllm.models.deepseek_v41.amd import model as native
    def initialize(self, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.n_local_physical_experts = 384
        self.experts = NS(moe_config=NS(num_local_experts=48))
    monkeypatch.setattr(native.DeepseekV4MoE, "__init__", initialize)
    config = NS(model_config=NS(quantization="hcu_dsv41_channel_fp8"),
                kernel_config=NS(moe_backend="deep_gemm_mega_moe"))
    bound = []
    from hcu_vllm_das.moe import shared_act_quant
    monkeypatch.setattr(shared_act_quant, "bind_shared_expert_fp8",
                        lambda cfg, moe: bound.append((cfg, moe)))
    moe = model.HcuV41PcpMoE(config)
    assert moe.n_local_physical_experts == 48
    assert bound == [(config, moe)]


@pytest.mark.parametrize("rows", [0, 2])
def test_kernel_keeps_native_routes_and_empty_rank_collective(rows):
    from hcu_vllm_das.moe.dsv41_megamoe import MegaKernel
    calls = []
    def run(output, x, ids, weights):
        calls.append((x, ids, weights))
        output.fill_(3)
    experts = NS(quant_config=None, run=run)
    kernel = NS(prepare_finalize=MegaPrepare(), fused_experts=experts)
    x = torch.zeros(rows, 8, dtype=torch.bfloat16)
    ids = torch.zeros(rows, 6, dtype=torch.int64)
    weights = torch.full((rows, 6), .25)
    out = MegaKernel.apply(kernel, x, None, None, weights, ids, None, 384, None, False)
    assert len(calls) == 1 and calls[0][1] is ids and calls[0][2] is weights
    assert torch.equal(out, torch.full_like(x, 3))
    with pytest.raises(ValueError, match="after GEMM2"):
        MegaKernel.apply(kernel, x, None, None, weights, ids, None, 384, None, True)


def test_group_owns_successful_buffers_and_rolls_back_failed_loads(monkeypatch):
    from vllm.distributed.parallel_state import GroupCoordinator
    from hcu_vllm_das.moe import dsv41_megamoe as module

    events = []
    allocated = []

    def allocate(*args):
        index = len(allocated)
        buf = NS(destroy=lambda: events.append(("buffer", index)))
        allocated.append(buf)
        return buf

    monkeypatch.setattr(module, "make_buffer", allocate)
    monkeypatch.setattr(torch.distributed, "destroy_process_group",
                        lambda group: events.append(("group", group)))
    _, moe = mega_config()
    moe.max_num_tokens = 32768

    for generation in range(2):
        ep = object.__new__(GroupCoordinator)
        ep.device_group = generation
        ep.device_communicator = ep.mq_broadcaster = None
        first = len(allocated)
        with pytest.raises(ValueError, match="load failed"):
            with module._layer_buffer(ep, None, "cpu", moe, moe.max_num_tokens):
                raise ValueError("load failed")
        assert events[-1] == ("buffer", first)
        with module._layer_buffer(ep, None, "cpu", moe, moe.max_num_tokens) as shared:
            pass
        with pytest.raises(ValueError, match="later layer failed"):
            with module._layer_buffer(ep, None, "cpu", moe, moe.max_num_tokens) as reused:
                assert reused is shared
                raise ValueError("later layer failed")
        with module._layer_buffer(ep, None, "cpu", moe, moe.max_num_tokens) as reused:
            assert reused is shared
        assert len(allocated) == first + 2
        ep.destroy()
        ep.destroy()
        assert events[-2:] == [("buffer", first + 1), ("group", generation)]
        assert events.count(("buffer", first + 1)) == 1
        assert not ep._hcu_dsv41_mega_buffers


@pytest.mark.parametrize("pcp, worker_cls, budget, expected", [
    (4, "hcu_vllm_das.dsv41.worker.HcuDSV41PcpWorker", 32768, 8448),
    (8, "hcu_vllm_das.dsv41.worker.HcuDSV41PcpWorker", 32768, 4352),
    (8, "hcu_vllm_das.dsv41.worker.HcuDSV41PcpWorker", 32769, 4480),
    (8, "hcu_adapter.bridges.vllm_worker.Worker", 32768, 32768),
])
def test_native_pool_capacity_matches_resolved_worker(monkeypatch, pcp, worker_cls, budget, expected):
    from hcu_vllm_das.moe import dsv41_megamoe as module

    config, moe = mega_config()
    config.parallel_config.prefill_context_parallel_size = moe.pcp_size = moe.ep_size = pcp
    config.parallel_config.worker_cls = worker_cls
    config.scheduler_config = NS(max_num_batched_tokens=budget, max_num_seqs=128)
    moe.max_num_tokens = budget
    monkeypatch.setattr(module, "get_current_vllm_config", lambda: config)
    method_cls = module.HcuDSV41PCP4MegaMoEMethod if pcp == 4 else module.HcuDSV41MegaMoEMethod
    method = method_cls(None, None, moe, "experts")
    calls = []

    def allocate(group, experts, capacity, *args, **kwargs):
        calls.append(capacity)
        return NS(l1_acts=NS(shape=(128,)), l2_acts=NS(shape=(128,)), destroy=lambda: None)

    vendor = NS(get_symm_buffer_for_mega_moe=allocate)
    ep = NS(device_group=object(), destroy=lambda: None)
    with module._layer_buffer(ep, vendor, "cpu", moe, method.buffer_capacity):
        pass
    ep.destroy()
    assert calls == [expected]
