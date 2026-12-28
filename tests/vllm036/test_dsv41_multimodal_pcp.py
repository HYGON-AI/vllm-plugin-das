"""Admission tests for DeepSeek V4.1 multimodal PCP."""

from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture
def config(monkeypatch):
    from vllm import envs
    from vllm.config import CUDAGraphMode

    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", True)
    monkeypatch.setenv("VLLM_HCU_DSV41_PCP_ATTENTION", "1")
    monkeypatch.setenv("VLLM_HCU_DSV41_PCP_PROFILE_WORKER", "1")
    return NS(
        parallel_config=NS(
            prefill_context_parallel_size=8, tensor_parallel_size=1, data_parallel_size=1,
            pipeline_parallel_size=1, decode_context_parallel_size=1,
            cp_kv_cache_interleave_size=1, pcp_shard_decode_requests=False,
            enable_expert_parallel=True, all2all_backend="deepep_high_throughput",
        ),
        model_config=NS(
            hf_config=NS(model_type="deepseek_v41", kv_source_layer_ids=[0, 2]),
            hf_text_config=NS(), supports_multimodal_inputs=True, enforce_eager=True,
            use_mla=True, is_encoder_decoder=False, quantization=None,
        ),
        kernel_config=NS(moe_backend="deep_gemm"), additional_config={},
        scheduler_config=NS(max_num_seqs=4, max_num_batched_tokens=128),
        compilation_config=NS(cudagraph_mode=CUDAGraphMode.NONE),
        kv_transfer_config=None, speculative_config=None, lora_config=None,
    )


def _create_runner(config, monkeypatch, profile, split):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from hcu_vllm_das import dsa_prefill_runner as runners

    if split:
        config.additional_config["hcu_layer_split"] = {"enabled": True}
    if profile:
        config.model_config.quantization = "hcu_dsv41_ct_w4a8"

    def init(self, cfg, device):
        self.vllm_config = cfg
        self.model_config = cfg.model_config
        self.supports_mm_inputs = cfg.model_config.supports_multimodal_inputs

    monkeypatch.setattr(GPUModelRunner, "__init__", init)
    assert runners._needs_prefill_runner(config)
    device = torch.device("cpu")
    runner = runners._create(config, device)
    assert isinstance(runner, runners.LayerSplitPrefillRunnerMixin) == split
    return runner


@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_multimodal_runner_factory(config, monkeypatch, profile, split):
    from vllm.v1.worker.gpu import pcp_manager
    from hcu_vllm_das.dsv41.w4a8_profile import W4A8ProfilePCPManager

    monkeypatch.setattr(pcp_manager, "get_pcp_group", lambda: NS(rank_in_group=0))
    runner = _create_runner(config, monkeypatch, profile, split)
    device = torch.device("cpu")

    def build_manager():
        return pcp_manager.maybe_build_pcp_manager(
            config, device, runner.supports_mm_inputs, cls=runner.pcp_manager_cls,
        )

    # MRV2 creates the manager before KV cache allocation and binds tables later.
    manager = build_manager()
    assert isinstance(manager, pcp_manager.PCPManager)
    assert isinstance(manager, W4A8ProfilePCPManager) == profile
    assert manager.pcp_world_size == 8 and manager._block_tables is None
    tables = NS(cp_interleave=1, num_kv_cache_groups=2, input_block_tables=[
        torch.zeros((4, width), dtype=torch.int32) for width in (8, 4)
    ])
    manager.set_block_tables(tables)
    assert manager._block_tables is tables
    assert [tuple(t.shape) for t in manager._local_block_tables] == [(8, 8), (8, 4)]

    config.lora_config = object()
    with pytest.raises(NotImplementedError, match="LoRA"):
        build_manager()


def _pcp_model(config, monkeypatch, mode):
    from hcu_vllm_das.models.v41_pcp import HcuV41PcpForCausalLM

    monkeypatch.setenv("VLLM_HCU_DSV41_BALANCED_PCP_REPLAY", "1")
    config.model_config.hf_text_config.sliding_window = 128
    config.cache_config = NS(swa_bounded_replay=True)
    config.additional_config["hcu_dsv41_w4a8_ht_fixed_capacity"] = mode == "w4a8"
    if mode != "regular":
        config.model_config.quantization = "hcu_dsv41_ct_w4a8"
    if mode == "balanced":
        config.kernel_config.moe_backend = "deep_gemm_mega_moe"
    outer = object.__new__(HcuV41PcpForCausalLM)
    outer._hcu_pcp_config = config
    return outer


@pytest.mark.parametrize("mode", ["regular", "w4a8", "balanced"])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("tail", range(1, 9))
@pytest.mark.parametrize("crosses_boundary", [False, True])
def test_pcp_image_chunk_tail(config, monkeypatch, mode, split, tail, crosses_boundary):
    from vllm.config import CUDAGraphMode
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.utils import torch_utils
    from vllm.v1.worker.gpu import pcp_manager
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.mm import encoder_runner
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
    from hcu_vllm_das.dsv41.pcp_replay import WindowBalancedPCPManager
    from hcu_vllm_das.dsv41.w4a8_profile import W4A8ProfilePCPManager

    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    monkeypatch.setattr(encoder_runner, "PIN_MEMORY", False)
    outer = _pcp_model(config, monkeypatch, mode)
    runner = _create_runner(config, monkeypatch, mode != "regular", split)
    state = object.__new__(outer.get_model_state_cls())
    state.supports_mm_inputs = True
    state.mm_pruner = state.prompt_embeds_state = None

    device = torch.device("cpu")
    # Four remaining tokens reproduce [32497, 32771) plus one text token.
    image_end = 32768 + (max(1, tail - 1) if crosses_boundary else 0)
    batch = InputBatch.make_dummy(1, tail, InputBuffers(1, tail, device), is_padding=False)
    batch.num_computed_tokens_np[:] = batch.num_computed_prefill_tokens_np[:] = 32768
    batch.prefill_len_np[:] = 32768 + tail
    batch.has_prefill = True
    batch.is_prefilling_np[:] = True
    batch.seq_lens_cpu_upper_bound += 32768
    batch.seq_lens += 32768
    batch.positions.copy_(torch.arange(32768, 32768 + tail))
    feature = MultiModalFeatureSpec(
        data={}, modality="image", identifier="img",
        mm_position=PlaceholderRange(offset=image_end - 274, length=274),
    )
    vision = torch.arange(274, dtype=torch.float32).view(-1, 1)

    def embed(ids, multimodal_embeddings, is_multimodal):
        assert is_multimodal.numel() == len(ids)
        out = torch.full((len(ids), 1), -1.0)
        if multimodal_embeddings:
            out[is_multimodal] = torch.cat(multimodal_embeddings)
        return out

    group = NS(rank_in_group=0)
    monkeypatch.setattr(pcp_manager, "get_pcp_group", lambda: group)
    for rank in range(8):
        group.rank_in_group = rank
        manager = pcp_manager.maybe_build_pcp_manager(
            config, device, runner.supports_mm_inputs, cls=runner.pcp_manager_cls,
        )
        assert isinstance(manager, WindowBalancedPCPManager) == (mode == "balanced" and split)
        assert isinstance(manager, W4A8ProfilePCPManager) == (mode == "w4a8")
        local = manager.partition_batch(batch, NS(cg_mode=CUDAGraphMode.NONE))
        assert local.num_tokens == int(rank < tail)
        state.encoder_cache = EncoderCache()
        state.encoder_cache.add_request(batch.req_ids[0], [feature])
        state.encoder_runner = encoder_runner.EncoderRunner(
            NS(embed_input_ids=embed), tail, 1, state.encoder_cache, torch.float32, device,
        )
        state.encoder_runner.execute_mm_encoder = lambda kwargs: [vision]
        # Check both a scheduled encode and a continuation using the cached image.
        for schedule in ({batch.req_ids[0]: [0]}, {}):
            result = state.prepare_inputs_embeds(schedule, local, None)
            assert state.encoder_cache.encoder_outputs["img"] is vision
            assert result.shape == (local.num_tokens_after_padding, 1)
            assert local.req_ids == batch.req_ids and local.pcp is not None
            if rank < tail:
                pos = 32768 + rank
                expected = pos - feature.mm_position.offset if pos < image_end else -1
                assert result[0].item() == expected


@pytest.mark.parametrize("mode", ["regular", "w4a8", "balanced"])
@pytest.mark.parametrize("multimodal", [False, True])
def test_pcp_rejects_direct_prompt_embeds(config, monkeypatch, mode, multimodal):
    from vllm.v1.worker.gpu.model_states import init_model_state

    config.model_config.enable_prompt_embeds = True
    config.model_config.supports_multimodal_inputs = multimodal
    outer = _pcp_model(config, monkeypatch, mode)
    assert not outer.get_model_state_cls().supports_prompt_embeds
    with pytest.raises(ValueError, match="--enable-prompt-embeds"):
        init_model_state(config, outer, None, torch.device("cpu"))

    config.parallel_config.prefill_context_parallel_size = 1
    assert outer.get_model_state_cls().supports_prompt_embeds


def test_replicated_runner_only_matches_v41_multimodal_pcp(config):
    from hcu_vllm_das.dsa_prefill_runner import _needs_prefill_runner

    config.parallel_config.prefill_context_parallel_size = 1
    assert not _needs_prefill_runner(config)
    config.parallel_config.prefill_context_parallel_size = 8
    config.model_config.hf_config.model_type = "deepseek_v4"
    assert not _needs_prefill_runner(config)


def test_standalone_pcp4_is_text_only(config):
    from hcu_vllm_das import v41_pcp
    from hcu_vllm_das.dsa_cache_layer_split import split_config
    from hcu_vllm_das.dsa_prefill_runner import _needs_prefill_runner

    config.parallel_config.prefill_context_parallel_size = 4
    config.model_config.supports_multimodal_inputs = False
    assert not _needs_prefill_runner(config)
    config.additional_config["hcu_layer_split"] = {"enabled": True}
    assert split_config(config) == (4, (0, 2))
    config.model_config.supports_multimodal_inputs = True
    with pytest.raises(ValueError, match="PCP8"):
        split_config(config)
    config.additional_config.clear()
    with pytest.raises(ValueError, match="PCP8"):
        _needs_prefill_runner(config)
    with pytest.raises(ValueError, match="PCP8"):
        v41_pcp.validate_config(config)


def test_mooncake_producer_keeps_pcp4(config):
    from hcu_vllm_das.dsa_cache_layer_split import split_config
    from hcu_vllm_das.mooncake_layer_split import CONNECTOR, MODULE

    config.additional_config["hcu_layer_split"] = {"enabled": True}
    config.parallel_config.prefill_context_parallel_size = 4
    config.kv_transfer_config = NS(
        kv_role="kv_producer", kv_connector=CONNECTOR, kv_connector_module_path=MODULE,
    )
    assert split_config(config) == (4, (0, 2))


def test_split_producer_uses_its_own_pcp_and_transfer_validation(config, monkeypatch):
    from hcu_vllm_das import mooncake_layer_split as transfer
    from hcu_vllm_das.models import v41_pcp as model

    events = []
    monkeypatch.setattr(model.native, "_validate_pcp_config", lambda c: events.append("core"))
    monkeypatch.setattr(model, "validate_config", lambda c: events.append("pcp") or True)
    monkeypatch.setattr(transfer, "validate_config", lambda c: events.append("kv"))
    config.parallel_config.use_ubatching = False
    config.kv_transfer_config = NS(kv_role="kv_producer")
    for init in (model._BACKBONE_INIT, model._FP4_BACKBONE_INIT):
        validate = init.__globals__["_validate_pcp_config"]
        config.additional_config.clear()
        validate(config)
        config.additional_config["hcu_layer_split"] = {"enabled": True}
        validate(config)
        assert events == ["core", "pcp", "kv"]
        events.clear()
    config.parallel_config.use_ubatching = True
    with pytest.raises(ValueError, match="microbatching"):
        validate(config)
    config.parallel_config.use_ubatching = False
    config.kernel_config.moe_backend = "aiter_mega_moe"
    with pytest.raises(ValueError, match="MegaMoE"):
        validate(config)
    config.kv_transfer_config = None
    validate(config)
    assert events[-1] == "core"


@pytest.mark.parametrize("code", [1, 2, 3])
def test_private_engram_only_retries_mapped_oom(monkeypatch, code):
    from hcu_vllm_das import engram_host as host

    hip = host._HipRuntime.__new__(host._HipRuntime)
    hip._allocate = lambda ptr, size, flags: code
    monkeypatch.setattr(host, "runtime", lambda: hip)
    sizes = []
    pinned = object()
    monkeypatch.setattr(host, "allocate_registered", lambda size: sizes.append(size) or pinned)
    if code == 2:
        assert host.allocate_mapped(4096) is pinned
        assert sizes == [4096]
    else:
        with pytest.raises(RuntimeError, match=f"code={code}"):
            host.allocate_mapped(4096)
        assert not sizes


def test_multimodal_pcp_only_relaxes_the_upstream_mm_guard(monkeypatch):
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    from hcu_vllm_das.dsv41.pcp_replay import (
        MultimodalPCPManager,
        WindowBalancedPCPManager,
    )

    calls = []

    def record(config, supports_mm_inputs):
        calls.append((config, supports_mm_inputs))

    monkeypatch.setattr(PCPManager, "validate_config", staticmethod(record))

    config = object()
    WindowBalancedPCPManager.validate_config(config, True)
    MultimodalPCPManager.validate_config(config, True)

    assert calls == [(config, False), (config, False)]
