# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Unit tests for Qwen4Exp long-context PCP on vLLM 0.33."""

from __future__ import annotations

from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from hcu_vllm_das import (
    deepep_ht_sm,
    qwen4_pcp,
    qwen4_pcp_config,
    qwen4_pcp_mtp,
    qwen4_pcp_pd,
)


def _make_config(
    *,
    archs=("Qwen4ExpForConditionalGeneration",),
    pcp=4,
    tp=1,
    pp=1,
    dcp=1,
    ep=True,
    eager=True,
    use_v2=True,
    is_mm=True,
    language_model_only=True,
    indexer_n_heads=4,
    num_k_heads=16,
    num_v_heads=32,
    spec=None,
    lora=None,
    eplb=False,
    kv_transfer=None,
    additional_config=None,
):
    hf_text_config = SimpleNamespace(
        indexer_n_heads=indexer_n_heads,
        linear_num_key_heads=num_k_heads,
        linear_key_head_dim=128,
        linear_num_value_heads=num_v_heads,
        linear_value_head_dim=128,
    )
    return SimpleNamespace(
        use_v2_model_runner=use_v2,
        model_config=SimpleNamespace(
            architectures=list(archs),
            enforce_eager=eager,
            is_multimodal_model=is_mm,
            multimodal_config=SimpleNamespace(
                language_model_only=language_model_only
            ),
            hf_text_config=hf_text_config,
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp,
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            decode_context_parallel_size=dcp,
            enable_expert_parallel=ep,
            enable_eplb=eplb,
        ),
        speculative_config=spec,
        lora_config=lora,
        kv_transfer_config=kv_transfer,
        additional_config=additional_config,
    )


@pytest.mark.parametrize("master", ["0", "1"])
@pytest.mark.parametrize("env_scan", ["0", "1"])
@pytest.mark.parametrize("mode", ["head", "replicated", "prefix_scan"])
def test_pcp_master_gates_explicit_and_env_modes(monkeypatch, master, env_scan, mode):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setenv("VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN", env_scan)
    cfg = _make_config(pcp=2, additional_config={"qwen4_pcp_gdn_mode": mode})
    if master == "0":
        assert not qwen4_pcp_config.is_qwen4_pcp(cfg)
        assert qwen4_pcp_config.qwen4_gdn_mode(cfg) == "head"
        assert qwen4_pcp_config.qwen4_gdn_head_size(cfg) == 1
        with pytest.raises(ValueError, match="VLLM_HCU_USE_CUSTOM_OPS"):
            qwen4_pcp_config.validate_qwen4_pcp(cfg)
    else:
        expected = "prefix_scan" if env_scan == "1" else mode
        qwen4_pcp_config.validate_qwen4_pcp(cfg)
        assert qwen4_pcp_config.qwen4_gdn_mode(cfg) == expected
        assert cfg.additional_config["qwen4_pcp_gdn_mode"] == expected


@pytest.mark.parametrize("pcp", [2, 4])
@pytest.mark.parametrize("draft", [0, 2])
def test_mooncake_pcp_plans_full_pages_but_keeps_local_heads(pcp, draft, monkeypatch):
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpForCausalLM as model

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN", raising=False)
    qwen4_pcp._patch_qwen4_gdn_state_shape()

    def config(size, connector):
        cfg = _make_config(
            pcp=size,
            spec=SimpleNamespace(num_speculative_tokens=draft) if draft else None,
            kv_transfer=SimpleNamespace(kv_connector=connector) if connector else None,
        )
        cfg.model_config.dtype = torch.bfloat16
        cfg.cache_config = SimpleNamespace(
            mamba_cache_dtype="auto", mamba_ssm_cache_dtype="float32"
        )
        text = cfg.model_config.hf_text_config
        text.linear_conv_kernel_dim = 4
        text.ple_conv_kernel_size = 4
        text.ngram_size = 2
        text.hc_count = 1
        text.hidden_size = 2048
        return cfg

    p = config(pcp, "MooncakeConnector")
    d = config(1, "MooncakeConnector")
    full = model.get_mamba_specs_from_config(d)
    planned = model.get_mamba_specs_from_config(p)
    assert [s.page_size_bytes for s in planned] == [s.page_size_bytes for s in full]
    assert planned[0].shapes == full[0].shapes
    assert p.parallel_config.prefill_context_parallel_size == pcp
    assert p.parallel_config.tensor_parallel_size == 1
    local = model.get_gdn_mamba_state_shape_from_config(p)
    assert local[1][0] * pcp == full[0].shapes[1][0]
    for other in (None, "OtherConnector"):
        standalone = model.get_mamba_specs_from_config(config(pcp, other))
        assert standalone[0].shapes == local


def test_pcp_disabled_leaves_mooncake_and_runner_untouched(monkeypatch):
    from hcu_vllm_das import qwen4_pcp_activation
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
        mooncake_connector as mc,
        mooncake_utils as utils,
    )

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    original = mc.MooncakeConnectorWorker.receive_kv
    register = utils.MooncakeBootstrapServer.register_worker
    with monkeypatch.context() as patch:
        install = MagicMock()
        patch.setattr(qwen4_pcp, "apply_all", install)
        qwen4_pcp_activation.activate(SimpleNamespace(vllm_version="0.33.0"))
        install.assert_not_called()
    with monkeypatch.context() as patch:
        config = MagicMock()
        patch.setattr(qwen4_pcp, "apply_config_and_kv_cache", config)
        qwen4_pcp.apply_all()
        config.assert_not_called()
    assert qwen4_pcp_pd.apply_mooncake_pcp(mc, utils) is False
    assert mc.MooncakeConnectorWorker.receive_kv is original
    assert utils.MooncakeBootstrapServer.register_worker is register


def test_qwen4_pcp_config_recognition_and_validation(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN", raising=False)
    shared_extra = {}
    cfg = _make_config(additional_config=shared_extra)
    assert qwen4_pcp_config.is_qwen4_pcp(cfg)
    assert qwen4_pcp_config.qwen4_gdn_mode(cfg) == "head"
    assert qwen4_pcp_config.qwen4_gdn_head_size(cfg) == 4
    assert qwen4_pcp_config.qwen4_qsa_mode(cfg) == "local"

    qwen4_pcp_config.validate_qwen4_pcp(cfg)
    assert cfg.additional_config == {
        "qwen4_pcp_gdn_mode": "head",
        "qwen4_pcp_qsa_mode": "local",
    }
    assert shared_extra == {}  # Did not mutate shared mapping in place.

    # Recognizes Qwen4ExpMTP and Qwen4Moe architectures.
    assert qwen4_pcp_config.is_qwen4_pcp(_make_config(archs=("Qwen4ExpMTP",), pcp=2))
    assert qwen4_pcp_config.is_qwen4_pcp(
        _make_config(archs=("Qwen4MoeForCausalLM",), pcp=2)
    )
    assert not qwen4_pcp_config.is_qwen4_pcp(_make_config(pcp=1))
    assert not qwen4_pcp_config.is_qwen4_pcp(
        _make_config(archs=("DeepseekV3ForCausalLM",), pcp=4)
    )

    # Accepts valid MTP (greedy, fixed verification) and MooncakeConnector.
    cfg_mtp_pd = _make_config(
        spec=SimpleNamespace(
            method="mtp",
            draft_sample_method="greedy",
            enable_adaptive_verification=False,
        ),
        kv_transfer=SimpleNamespace(kv_connector="MooncakeConnector"),
    )
    qwen4_pcp_config.validate_qwen4_pcp(cfg_mtp_pd)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"use_v2": False}, "Model Runner V2"),
        ({"eager": False}, "enforce-eager"),
        ({"tp": 2}, "TP1"),
        ({"pp": 2}, "PP1 and DCP1"),
        ({"dcp": 2}, "PP1 and DCP1"),
        ({"ep": False}, "expert parallelism"),
        ({"language_model_only": False}, "language-model-only"),
        ({"indexer_n_heads": None}, "QSA indexer"),
        ({"num_k_heads": 6, "pcp": 4}, "divisible by PCP"),
        (
            {
                "spec": SimpleNamespace(
                    method="mtp",
                    draft_sample_method="top_p",
                    enable_adaptive_verification=False,
                )
            },
            "greedy",
        ),
        (
            {
                "spec": SimpleNamespace(
                    method="mtp",
                    draft_sample_method="greedy",
                    enable_adaptive_verification=True,
                )
            },
            "fixed verification",
        ),
        ({"lora": object()}, "LoRA or EPLB"),
        ({"eplb": True}, "LoRA or EPLB"),
        (
            {"kv_transfer": SimpleNamespace(kv_connector="NixlConnector")},
            "MooncakeConnector",
        ),
        ({"additional_config": {"qwen4_pcp_gdn_mode": "bad"}}, "qwen4_pcp_gdn_mode"),
        ({"additional_config": {"qwen4_pcp_qsa_mode": "bad"}}, "qwen4_pcp_qsa_mode"),
    ],
)
def test_qwen4_pcp_config_rejections(overrides, match, monkeypatch):
    monkeypatch.delenv("VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN", raising=False)
    cfg = _make_config(**overrides)
    with pytest.raises(ValueError, match=match):
        qwen4_pcp_config.validate_qwen4_pcp(cfg)


@pytest.mark.parametrize("ssm_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim_first", [False, True])
@pytest.mark.parametrize(
    ("source_size", "dest_size"),
    [(2, 2), (4, 4), (4, 1), (4, 2), (2, 4), (1, 4)],
)
def test_gdn_transfer_segments_reconstructs_full_page(
    dim_first, source_size, dest_size, ssm_dtype
):
    key_channels = 2048
    value_channels = 4096
    head_v = 32
    head_dim = 128
    window = 4

    rng = torch.Generator().manual_seed(42)
    full_q = torch.randn((window, key_channels), generator=rng, dtype=torch.bfloat16)
    full_k = torch.randn((window, key_channels), generator=rng, dtype=torch.bfloat16)
    full_v = torch.randn((window, value_channels), generator=rng, dtype=torch.bfloat16)
    full_ssm = torch.randn(
        (head_v, head_dim, head_dim), generator=rng, dtype=ssm_dtype
    )

    def pack_rank_page(world, rank):
        q_slice = full_q[:, rank * (key_channels // world) : (rank + 1) * (key_channels // world)]
        k_slice = full_k[:, rank * (key_channels // world) : (rank + 1) * (key_channels // world)]
        v_slice = full_v[:, rank * (value_channels // world) : (rank + 1) * (value_channels // world)]
        conv = torch.cat((q_slice, k_slice, v_slice), dim=1)
        if dim_first:
            conv = conv.transpose(0, 1).contiguous()
        else:
            conv = conv.contiguous()
        h_local = head_v // world
        ssm = full_ssm[rank * h_local : (rank + 1) * h_local].contiguous()
        conv_bytes = conv.view(torch.uint8).reshape(-1)
        ssm_bytes = ssm.view(torch.uint8).reshape(-1)
        page = torch.cat((conv_bytes, ssm_bytes), dim=0)
        layout = (
            list(conv.shape), conv.element_size(), list(ssm.shape), ssm.element_size(),
            str(conv.dtype), str(ssm.dtype),
        )
        return page, layout

    src_pages = [pack_rank_page(source_size, r) for r in range(source_size)]
    expected_dst = [pack_rank_page(dest_size, r) for r in range(dest_size)]

    for d_rank, (expected_page, dst_layout) in enumerate(expected_dst):
        actual_page = torch.zeros_like(expected_page)
        written = torch.zeros(expected_page.numel(), dtype=torch.int32)
        for s_rank, (src_page, src_layout) in enumerate(src_pages):
            segs = qwen4_pcp_pd.gdn_transfer_segments(
                src_layout,
                dst_layout,
                source_size,
                s_rank,
                dest_size,
                d_rank,
                key_channels,
                value_channels,
            )
            for s_off, d_off, nbytes in segs:
                actual_page[d_off : d_off + nbytes] = src_page[s_off : s_off + nbytes]
                written[d_off : d_off + nbytes] += 1
        assert torch.all(written == 1), "every destination byte must be written exactly once"
        assert torch.equal(actual_page, expected_page)


def test_gdn_transfer_segments_rejects_mismatches():
    # Window mismatch (MTP difference between P and D).
    src = ([3, 2048], 2, [8, 128, 128], 4, "torch.bfloat16", "torch.float32")
    dst = ([6, 8192], 2, [32, 128, 128], 4, "torch.bfloat16", "torch.float32")
    with pytest.raises(ValueError, match="conv windows differ"):
        qwen4_pcp_pd.gdn_transfer_segments(src, dst, 4, 0, 1, 0, 2048, 4096)

    # Conv orientation mismatch.
    src_df = ([2048, 4], 2, [8, 128, 128], 4, "torch.bfloat16", "torch.float32")
    dst_wf = ([4, 8192], 2, [32, 128, 128], 4, "torch.bfloat16", "torch.float32")
    with pytest.raises(ValueError, match="matching conv state layouts"):
        qwen4_pcp_pd.gdn_transfer_segments(src_df, dst_wf, 4, 0, 1, 0, 2048, 4096)


def test_mooncake_qwen4_head_transfer_regions_handles_padded_pages():
    from dataclasses import dataclass

    @dataclass
    class FakeRegion:
        layer_name: str
        base_addr: int
        block_len: int
        kv_block_len: int

    hf_cfg = SimpleNamespace(
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
    )
    src_gdn = ([4, 2048], 2, [8, 128, 128], 4, "torch.bfloat16", "torch.float32")
    dst_gdn = ([4, 8192], 2, [32, 128, 128], 4, "torch.bfloat16", "torch.float32")
    src_content = 4 * 2048 * 2 + 8 * 128 * 128 * 4
    dst_content = 4 * 8192 * 2 + 32 * 128 * 128 * 4

    local_regions = [
        FakeRegion("layer.0.qsa", 1000, 4096, 4096),
        FakeRegion("layer.1.gdn", 2000, src_content + 256, src_content + 256),
    ]
    remote_regions = [
        FakeRegion("layer.0.qsa", 9000, 4096, 4096),
        FakeRegion("layer.1.gdn", 10000, dst_content + 512, dst_content + 512),
    ]
    meta = SimpleNamespace(
        remote_tp_size=1,
        qwen4_gdn_head_size=1,
        qwen4_gdn_head_rank=0,
        qwen4_gdn_layouts_v2={"layer.1.gdn": dst_gdn},
    )

    # Rank 0 sends replicated QSA + its GDN head slice.
    worker0 = SimpleNamespace(
        tp_size=1,
        pcp_rank=0,
        _qwen4_gdn_head_size=4,
        _qwen4_gdn_layouts={"layer.1.gdn": src_gdn},
        model_config=SimpleNamespace(hf_text_config=hf_cfg),
    )
    src0, dst0 = qwen4_pcp_pd._build_qwen4_head_transfer_regions(
        worker0, meta, local_regions, remote_regions
    )
    assert src0[0].layer_name == "layer.0.qsa"
    assert len(src0) == len(dst0) > 1

    # Rank 1 skips replicated QSA and sends ONLY its GDN head slice.
    worker1 = SimpleNamespace(
        tp_size=1,
        pcp_rank=1,
        _qwen4_gdn_head_size=4,
        _qwen4_gdn_layouts={"layer.1.gdn": src_gdn},
        model_config=SimpleNamespace(hf_text_config=hf_cfg),
    )
    src1, dst1 = qwen4_pcp_pd._build_qwen4_head_transfer_regions(
        worker1, meta, local_regions, remote_regions
    )
    assert all(r.layer_name == "layer.1.gdn" for r in src1)
    assert len(src1) == len(dst1) == len(src0) - 1


def test_qwen4_pcp_batch_gather_respects_shard_decode_requests():
    restore_calls = []

    class FakeManager:
        def __init__(self, has_prefill, shard_decode):
            self.pcp_world_size = 2
            self.pcp_rank = 1
            self.shard_decode_requests = shard_decode
            self._global_batch = SimpleNamespace(num_tokens=4, has_prefill=has_prefill)
            self._padded_gather_idx = torch.tensor([0, 3, 1, 2], dtype=torch.int64)

        def restore_hidden_states(self, x):
            restore_calls.append(tuple(x.shape))
            return torch.arange(12, dtype=x.dtype).view(4, 3)

    local_batch = SimpleNamespace(num_tokens_after_padding=2)

    # Pure decode with shard_decode_requests=True MUST still gather via manager!
    mgr_sharded = FakeManager(has_prefill=False, shard_decode=True)
    with qwen4_pcp.qwen4_pcp_step_scope():
        batch = qwen4_pcp.bind_qwen4_pcp_batch(mgr_sharded, local_batch)
        assert batch.is_decode is True
        assert batch.is_replicated_decode is False
        out = batch.gather(torch.zeros((2, 3)))
        assert out.shape == (4, 3)
        assert len(restore_calls) == 1
        loc = batch.localize(out)
        assert torch.equal(loc, out.index_select(0, torch.tensor([1, 2])))

    # Pure decode with shard_decode_requests=False skips restore_hidden_states.
    restore_calls.clear()
    mgr_rep = FakeManager(has_prefill=False, shard_decode=False)
    with qwen4_pcp.qwen4_pcp_step_scope():
        batch = qwen4_pcp.bind_qwen4_pcp_batch(mgr_rep, local_batch)
        assert batch.is_replicated_decode is True
        x = torch.arange(18, dtype=torch.float32).view(6, 3)
        out = batch.gather(x)
        assert torch.equal(out, x[:4])
        assert restore_calls == []


def test_query_metadata_and_full_cache_backend():
    meta = SimpleNamespace(
        num_actual_tokens=4,
        token_to_req=torch.tensor([0, 0, 1, 1]),
        logical_positions=torch.tensor([0, 1, 0, 1]),
        visible_blocks=torch.tensor([1, 1, 2, 2]),
        block_table=torch.tensor([[10, 11], [20, 21]]),
    )
    batch = qwen4_pcp.Qwen4PCPBatch(
        manager=None,
        local_batch=None,
        indices=torch.tensor([0, 3], dtype=torch.int64),
    )
    local = qwen4_pcp.query_metadata(meta, batch)
    assert local.num_actual_tokens == 2
    assert local.token_to_req.tolist() == [0, 1]
    assert local.logical_positions.tolist() == [0, 1]
    assert local.visible_blocks.tolist() == [1, 2]
    assert torch.equal(local.block_table, meta.block_table)

    class BaseBackend:
        @classmethod
        def supports_pcp(cls):
            return False

    wrapped = qwen4_pcp.full_cache_backend(BaseBackend)
    assert wrapped.supports_pcp() is True
    assert qwen4_pcp.full_cache_backend(BaseBackend) is wrapped


def test_qwen4_pcp_mtp_sync_and_draft_scope(monkeypatch):
    broadcasts = []

    class FakeGroup:
        world_size = 2
        rank_in_group = 1

        def broadcast(self, tensor, src=0):
            broadcasts.append((src, tensor.clone()))
            # Simulate rank-0 authoritative values overwriting rank 1.
            if tensor.ndim == 1 and tensor.numel() == 2 * 3 + 2 + 2:
                # 2 requests, width 3: rank 0 accepted=[2, 1], rejected=[1, 2],
                # tokens=[[10, 11, -1], [20, -1, -1]].
                return torch.tensor(
                    [10, 11, -1, 20, -1, -1, 2, 1, 1, 2], dtype=tensor.dtype
                )
            return torch.full_like(tensor, 77)

    fake_group = FakeGroup()
    import vllm.distributed as dist_mod

    monkeypatch.setattr(dist_mod, "get_pcp_group", lambda: fake_group)

    seen_scopes = []

    class FakeSpeculator:
        def __init__(self):
            self.pcp_manager = SimpleNamespace(draft_prefill_batch=None)

        def sample_draft(self):
            return torch.tensor([1, 2], dtype=torch.int64)

        def _run_model(self):
            seen_scopes.append(qwen4_pcp.current_qwen4_pcp_batch())
            return "ok"

    spec = FakeSpeculator()
    fake_batch = SimpleNamespace(tag="step0_pcp")
    runner = SimpleNamespace(
        vllm_config=_make_config(pcp=2),
        speculator=spec,
        _qwen4_pcp_last_batch=fake_batch,
    )
    qwen4_pcp_mtp.install_qwen4_pcp_mtp(runner)

    # sample_draft broadcasts rank-0 tokens.
    assert spec.sample_draft().tolist() == [77, 77]

    # _run_model binds step-0 PCP batch ONLY when draft_prefill_batch is set.
    spec.pcp_manager.draft_prefill_batch = SimpleNamespace(num_tokens=2)
    assert spec._run_model() == "ok"
    spec.pcp_manager.draft_prefill_batch = None
    assert spec._run_model() == "ok"
    assert seen_scopes == [fake_batch, None]

    # sync_qwen4_pcp_sampler_output copies rank-0 tokens, accepted, rejected.
    tokens = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    accepted = torch.tensor([1, 2], dtype=torch.int32)
    rejected = torch.tensor([2, 1], dtype=torch.int32)
    sampler_out = SimpleNamespace(
        sampled_token_ids=tokens,
        num_sampled=accepted,
        num_rejected=rejected,
    )
    qwen4_pcp_mtp.sync_qwen4_pcp_sampler_output(
        runner, (sampler_out, accepted, rejected)
    )
    assert tokens.tolist() == [[10, 11, -1], [20, -1, -1]]
    assert accepted.tolist() == [2, 1]
    assert rejected.tolist() == [1, 2]


def test_deepep_ht_empty_sender_fix():
    mod = ModuleType(deepep_ht_sm.HT_PREPARE_MODULE)
    seen = []

    class FakePrepareAndFinalize:
        def prepare_async(
            self,
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant=False,
        ):
            seen.append(
                (
                    topk_ids.untyped_storage().data_ptr(),
                    topk_weights.untyped_storage().data_ptr(),
                    topk_ids.shape,
                )
            )
            return "dispatched"

    mod.DeepEPHTPrepareAndFinalize = FakePrepareAndFinalize
    assert deepep_ht_sm.apply_ht_empty_sender_fix_to_module(mod) is True
    assert deepep_ht_sm.apply_ht_empty_sender_fix_to_module(mod) is False

    inst = FakePrepareAndFinalize()
    # Empty slice from a non-empty backing tensor retains a non-zero storage ptr.
    backing_ids = torch.zeros((4, 8), dtype=torch.int32)
    empty_slice_ids = backing_ids[:0]
    assert empty_slice_ids.untyped_storage().data_ptr() != 0
    empty_weights = torch.empty((0, 8), dtype=torch.float32)

    res = inst.prepare_async(
        torch.empty((0, 16)),
        empty_weights,
        empty_slice_ids,
        64,
        None,
        False,
        SimpleNamespace(),
    )
    assert res == "dispatched"
    ids_ptr, weights_ptr, shape = seen[-1]
    assert shape == (0, 8)
    assert ids_ptr == weights_ptr == 0

    # Non-empty tensors pass through unchanged.
    non_empty_ids = torch.ones((2, 8), dtype=torch.int32)
    non_empty_w = torch.ones((2, 8), dtype=torch.float32)
    inst.prepare_async(
        torch.ones((2, 16)),
        non_empty_w,
        non_empty_ids,
        64,
        None,
        False,
        SimpleNamespace(),
    )
    assert seen[-1] == (
        non_empty_ids.untyped_storage().data_ptr(),
        non_empty_w.untyped_storage().data_ptr(),
        (2, 8),
    )


def _packed_pcp_moe(dp_size, use_ep=True, backend="allgather_reducescatter", sp_size=1):
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

    pcp_size = 4
    ep_size = pcp_size * dp_size if use_ep else 1
    parallel = FusedMoEParallelConfig(
        tp_size=1 if use_ep else pcp_size * dp_size,
        pcp_size=pcp_size,
        dp_size=dp_size,
        ep_size=ep_size,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=sp_size,
        use_ep=use_ep,
        all2all_backend=backend,
        enable_eplb=False,
    )
    return SimpleNamespace(
        moe_parallel_config=parallel,
        num_local_experts=512 // ep_size,
        num_experts=512,
        experts_per_token=10,
        activation="silu",
        is_act_and_mul=True,
        moe_backend="aiter",
    )


@pytest.fixture
def packed_reload_apis(monkeypatch):
    from hcu_vllm_das import slimquant_packed_aiter as packed

    def unexpected_reload(*args, **kwargs):
        pytest.fail("PCP admission and dispatch must not reload weights")

    owners = {
        "validate_weight_update": packed.FusedMoEMethodBase,
        "register_derived_buffer": packed.runtime_utils,
        "set_derived_buffer": packed.runtime_utils,
    }
    for name, owner in owners.items():
        if not callable(getattr(owner, name, None)):
            monkeypatch.setattr(owner, name, unexpected_reload, raising=False)
    return owners


@pytest.mark.parametrize(
    "missing", ["validate_weight_update", "register_derived_buffer", "set_derived_buffer"]
)
def test_slimquant_pcp_rejects_missing_reload_api(monkeypatch, packed_reload_apis, missing):
    from hcu_vllm_das.slimquant_packed_aiter import SlimQuantPackedAiterExperts

    monkeypatch.setattr(packed_reload_apis[missing], missing, None)
    with pytest.raises(ValueError, match="derived-buffer reload APIs and weight-update preflight"):
        SlimQuantPackedAiterExperts(_packed_pcp_moe(1))


@pytest.mark.usefixtures("packed_reload_apis")
@pytest.mark.parametrize(
    ("dp_size", "use_ep", "backend", "sp_size", "supported"),
    [
        (1, True, "allgather_reducescatter", 1, True),
        (2, True, "allgather_reducescatter", 1, True),
        (1, False, "allgather_reducescatter", 1, False),
        (1, True, "passthrough", 1, False),
        (2, True, "deepep_high_throughput", 1, False),
        (1, True, "allgather_reducescatter", 2, False),
    ],
)
def test_slimquant_packed_aiter_pcp_admission(
    dp_size, use_ep, backend, sp_size, supported
):
    from hcu_vllm_das.slimquant_packed_aiter import SlimQuantPackedAiterExperts

    moe = _packed_pcp_moe(dp_size, use_ep, backend, sp_size)
    if supported:
        method = SlimQuantPackedAiterExperts(moe)
        assert method._use_ep is True
    else:
        with pytest.raises(ValueError, match="Packed SlimQuant requires"):
            SlimQuantPackedAiterExperts(moe)


@pytest.mark.usefixtures("packed_reload_apis")
@pytest.mark.parametrize("dp_size", [1, 2])
def test_slimquant_pcp_dispatches_only_when_core_does_not(monkeypatch, dp_size):
    from hcu_vllm_das import slimquant_packed_aiter as packed
    from vllm import distributed

    method = packed.SlimQuantPackedAiterExperts(_packed_pcp_moe(dp_size))
    method._provider = MagicMock()
    method._prepared = (object(), object(), object())
    method._quant_type = object()
    layer = SimpleNamespace(
        _slimquant_ready=True, _slimquant_geometry=(128, 8, 4), expert_map=object()
    )
    hidden = MagicMock(is_cuda=True, dtype=torch.bfloat16, ndim=2, shape=(2, 8))
    weights = MagicMock(dtype=torch.float32, shape=(2, 10))
    ids = MagicMock(dtype=torch.int32, shape=(2, 10))
    group = MagicMock()
    gathered = (MagicMock(shape=(8, 8)), object(), object())
    group.dispatch.return_value = gathered
    remap = MagicMock()
    monkeypatch.setattr(distributed, "get_ep_group", lambda: group)
    monkeypatch.setattr(packed.lifecycle, "check_health", lambda: None)
    monkeypatch.setattr(packed, "map_packed_ep_expert_ids", remap)
    monkeypatch.setattr(packed, "prepare_packed_provider_inputs", lambda *args: args)

    result = method.apply(layer, hidden, weights, ids)
    if dp_size == 1:
        group.dispatch.assert_called_once_with(
            hidden, weights.contiguous.return_value, ids.contiguous.return_value
        )
        remap.assert_called_once_with(gathered[2], layer.expert_map)
        assert method._provider.call_args.args[0] is gathered[0]
        assert method._provider.call_args.args[3] is gathered[1]
        group.combine.assert_called_once_with(method._provider.return_value)
        assert result is group.combine.return_value
        group.dispatch.return_value = (hidden, weights, ids)
        with pytest.raises(RuntimeError, match="missed peer rows"):
            method.apply(layer, hidden, weights, ids)
        method._provider.assert_called_once()
    else:
        group.dispatch.assert_not_called()
        group.combine.assert_not_called()
        remap.assert_called_once_with(ids, layer.expert_map)
        assert result is method._provider.return_value


def test_gdn_head_linear_sharding_matches_full_linear(monkeypatch):
    from hcu_vllm_das.qwen4_gdn_cp import Qwen4HeadMergedLinear, Qwen4HeadRowLinear
    from vllm.distributed import parallel_state

    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )

    torch.manual_seed(0)
    hidden = 16
    key_dim = 8
    val_dim = 16
    x = torch.randn(5, hidden, dtype=torch.float32)

    # 1. Qwen4HeadMergedLinear: 4 shards [Q, K, V, Z] across head_size=2.
    full_weights = [
        torch.randn(key_dim, hidden),
        torch.randn(key_dim, hidden),
        torch.randn(val_dim, hidden),
        torch.randn(val_dim, hidden),
    ]
    rank_outputs = []
    for rank in range(2):
        lin = Qwen4HeadMergedLinear(
            hidden,
            [key_dim, key_dim, val_dim, val_dim],
            head_size=2,
            head_rank=rank,
            bias=False,
            params_dtype=torch.float32,
        )
        for idx, w in enumerate(full_weights):
            lin.weight.weight_loader(lin.weight, w, idx)
        out, _ = lin(x)
        rank_outputs.append(out)

    # Reconstruct Q, K, V, Z from rank 0 and rank 1 halves.
    r0_parts = rank_outputs[0].split([4, 4, 8, 8], dim=-1)
    r1_parts = rank_outputs[1].split([4, 4, 8, 8], dim=-1)
    for idx, w in enumerate(full_weights):
        reconstructed = torch.cat((r0_parts[idx], r1_parts[idx]), dim=-1)
        expected = x @ w.T
        assert torch.allclose(reconstructed, expected, atol=1e-5)

    # 2. Qwen4HeadRowLinear: sum of per-rank partial projections equals full linear.
    full_o = torch.randn(hidden, val_dim)
    y_full = torch.randn(5, val_dim)
    partial_sum = torch.zeros(5, hidden)
    for rank in range(2):
        row_lin = Qwen4HeadRowLinear(
            val_dim,
            hidden,
            head_size=2,
            head_rank=rank,
            bias=False,
            params_dtype=torch.float32,
        )
        row_lin.weight.weight_loader(row_lin.weight, full_o)
        y_local = y_full[:, rank * 8 : (rank + 1) * 8]
        part, _ = row_lin(y_local)
        partial_sum += part
    assert torch.allclose(partial_sum, y_full @ full_o.T, atol=1e-5)


def test_mooncake_pcp_bootstrap_server_registers_and_queries_json():
    """FastAPI must parse Qwen4PCPRegisterWorkerPayload from JSON body (HTTP 200, not 422)."""
    from fastapi.testclient import TestClient
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_utils

    qwen4_pcp_pd.apply_mooncake_pcp()
    server = mooncake_utils.MooncakeBootstrapServer("127.0.0.1", 0)
    client = TestClient(server.app)

    for pcp_rank in range(2):
        payload = mooncake_utils.RegisterWorkerPayload(
            engine_id="p-engine",
            dp_rank=0,
            tp_rank=pcp_rank,
            pp_rank=0,
            addr=f"tcp://10.0.0.1:{5000 + pcp_rank}",
            pcp_size=2,
            qwen4_gdn_head_sharded=True,
        )
        resp = client.post("/register", json=payload.model_dump())
        assert resp.status_code == 200, resp.text

    for overrides in (
        {"dp_rank": 1, "pcp_size": 0},
        {"dp_rank": 1, "addr": "tcp://10.0.0.1:5999"},
        {"dp_rank": 1, "engine_id": " ", "addr": "tcp://10.0.0.1:5999"},
        {"dp_rank": 1, "tp_rank": -1},
        {"dp_rank": 1, "addr": " "},
        {"pcp_size": 4},
        {"qwen4_gdn_head_sharded": False},
    ):
        resp = client.post("/register", json=payload.model_dump() | overrides)
        assert resp.status_code == 400, resp.text

    query_resp = client.get("/query")
    assert query_resp.status_code == 200, query_resp.text
    data = query_resp.json()
    assert set(data) == {"0"}
    assert data["0"]["pcp_size"] == 2
    assert data["0"]["qwen4_gdn_head_sharded"] is True
    assert set(data["0"]["worker_addr"].keys()) == {"0", "1"}


@pytest.mark.parametrize(
    "agents",
    [
        {},
        {0: {0: "p0"}},
        {0: {0: "p0"}, 2: {0: "p2"}},
        {0: {}, 1: {}},
        {0: {0: "p0"}, 1: {1: "p1"}},
        {0: {0: "p0"}, 1: {0: " "}},
        {0: {0: "tcp://p:5000"}, 1: {0: "tcp://P:05000"}},
        {0: {0: "tcp://[::1]:5000"}, 1: {0: "tcp://[0:0::1]:5000"}},
        {0: {0: "p0", 1: "p1"}, 1: {0: "p2", 1: "p0"}},
    ],
)
def test_mooncake_pcp_rejects_incomplete_worker_topology(agents):
    with pytest.raises(ValueError):
        qwen4_pcp_pd._validate_bootstrap_worker_topology(agents, 2, True)


@pytest.mark.parametrize("head_size,expected_rank", [(1, 1), (2, 2)])
def test_mooncake_pcp_registration_rank(monkeypatch, head_size, expected_rank):
    import asyncio
    import json
    from functools import partial

    import httpx
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector

    qwen4_pcp_pd.apply_mooncake_pcp()
    worker = object.__new__(mooncake_connector.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.vllm_config = _make_config(pcp=2)
    worker.engine_id = "prefill"
    worker.hostname = "127.0.0.1"
    worker.side_channel_port = 5000
    worker.dp_rank = worker.pp_rank = worker.pcp_rank = 0
    worker.tp_rank = 1
    worker.pcp_size = 2
    worker._qwen4_gdn_head_size = head_size
    monkeypatch.setattr(
        mooncake_connector, "get_mooncake_bootstrap_addr", lambda config: ("127.0.0.1", 8000)
    )
    posted = []

    def register(request):
        posted.append(json.loads(request.content))
        return httpx.Response(200)

    monkeypatch.setattr(
        httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(register))
    )
    asyncio.run(worker.register_worker_with_bootstrap())
    assert len(posted) == 1
    assert posted[0]["tp_rank"] == expected_rank
    assert posted[0]["qwen4_gdn_head_sharded"] == (head_size > 1)


def test_mooncake_pcp_bootstrap_publishes_only_complete_queries(monkeypatch):
    import asyncio
    from functools import partial

    import httpx
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector

    qwen4_pcp_pd.apply_mooncake_pcp()
    worker = object.__new__(mooncake_connector.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker._remote_agents = {}
    worker._tp_size = {}
    worker._remote_pcp_info = {}
    worker._remote_qwen4_head_sharded = {}
    worker._pending_bootstrap_queries = {}
    data = {
        "0": {"engine_id": "regular", "worker_addr": {0: {0: "p0"}}},
        "1": {
            "engine_id": "sharded",
            "worker_addr": {0: {0: "p1"}, 2: {0: "p2"}},
            "pcp_size": 2,
            "qwen4_gdn_head_sharded": True,
        },
    }
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=data))
    monkeypatch.setattr(
        httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport)
    )

    async def query():
        addr = "http://bootstrap"
        event = asyncio.Event()
        worker._pending_bootstrap_queries[addr] = event
        await worker._connect_to_prefiller_bootstrap(addr)
        assert event.is_set()
        assert addr not in worker._pending_bootstrap_queries

    asyncio.run(query())
    assert not worker._remote_agents
    assert not worker._tp_size
    assert not worker._remote_pcp_info
    assert not worker._remote_qwen4_head_sharded
    # A stale or third-party bootstrap may bypass our registration checks.
    data["1"]["worker_addr"] = {0: {0: "p1"}, 1: {0: "p1"}}
    asyncio.run(query())
    assert not worker._remote_agents and not worker._tp_size
    assert not worker._remote_pcp_info and not worker._remote_qwen4_head_sharded
    for ambiguous in (
        {"0": {"0": "p1"}, "00": {"0": "other"}, "1": {"0": "p2"}},
        {"0": {"0": "p1", "+0": "other"}, "1": {"0": "p2"}},
    ):
        data["1"]["worker_addr"] = ambiguous
        asyncio.run(query())
        assert not worker._remote_agents and not worker._tp_size
        assert not worker._remote_pcp_info and not worker._remote_qwen4_head_sharded
    data["1"]["worker_addr"] = {0: {0: "p1"}, 1: {0: "p2"}}
    asyncio.run(query())
    assert worker._tp_size == {"regular": 1, "sharded": 1}
    assert worker._remote_pcp_info == {"regular": 1, "sharded": 2}
    assert worker._remote_qwen4_head_sharded == {"regular": False, "sharded": True}
    assert worker._remote_agents["sharded"] == data["1"]["worker_addr"]


@pytest.mark.parametrize(
    "outcome", ["success", "cancel", "exception", "both_cancel", "unsettled"]
)
def test_mooncake_pcp_receive_kv_fans_out_to_all_pcp_head_owners(outcome, monkeypatch):
    """The worker must own all pending PCP pulls, even across a GC cycle."""
    import asyncio
    import gc
    import weakref
    from queue import SimpleQueue

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector

    qwen4_pcp_pd.apply_mooncake_pcp()
    log_error = MagicMock()
    monkeypatch.setattr(qwen4_pcp_pd.logger, "error", log_error)
    waiters = {}

    async def fake_recv(addr, pull_metas):
        # Keep only weak references outside the suspended coroutine.
        waiter = asyncio.get_running_loop().create_future()
        waiters[addr] = weakref.ref(waiter)
        worker._complete_pull_task(pull_metas["done"])
        await waiter
        # Core returns normally on ZMQ ContextTerminated, even when this
        # peer did not finish the entire batch.
        if outcome == "unsettled" and addr.endswith(":5001"):
            return
        worker._complete_pull_task(pull_metas["req-1"])

    worker = object.__new__(mooncake_connector.MooncakeConnectorWorker)
    worker._qwen4_pcp_pull_tasks = set()
    worker.finished_recving_reqs = set()
    worker.xfer_stats = MagicMock()
    worker._is_hma_required = False
    worker._invalid_block_ids = SimpleQueue()
    worker.shutdown = lambda: None
    worker.pp_size = 1
    worker.pp_rank = 0
    worker._tp_size = {"eng-p": 1}
    worker._remote_pcp_info = {"eng-p": 2}
    worker._remote_qwen4_head_sharded = {"eng-p": True}
    worker._remote_agents = {
        "eng-p": {0: {0: "tcp://p:5000"}, 1: {0: "tcp://p:5001"}}
    }
    worker.transfer_topo = SimpleNamespace(
        handshake_target_ranks=lambda remote_tp: [0]
    )
    worker.receive_kv_from_single_worker = fake_recv

    pull_meta = SimpleNamespace(
        pull_tasks_count=0, d_req_id="req-1", local_block_ids=[[1]], failed=False
    )
    done = SimpleNamespace(
        pull_tasks_count=0, d_req_id="done", local_block_ids=[[2]], failed=False
    )

    async def run():
        worker.receive_kv("eng-p", {"req-1": pull_meta, "done": done})
        assert pull_meta.pull_tasks_count == 2
        await asyncio.sleep(0)
        gc.collect()
        assert sorted(waiters) == ["tcp://p:5000", "tcp://p:5001"]
        first, second = (ref() for ref in waiters.values())
        assert first is not None and second is not None
        assert len(worker._qwen4_pcp_pull_tasks) == 2
        if outcome == "both_cancel":
            first.cancel()
        else:
            first.set_result(None)
        await asyncio.sleep(0)  # resume the pull
        await asyncio.sleep(0)  # run its done callback
        assert len(worker._qwen4_pcp_pull_tasks) == 1
        assert worker.finished_recving_reqs == {"done"}
        assert pull_meta.pull_tasks_count == (2 if outcome == "both_cancel" else 1)
        assert not pull_meta.failed
        if outcome in ("cancel", "both_cancel"):
            second.cancel()
        elif outcome == "exception":
            second.set_exception(RuntimeError("unexpected pull failure"))
        else:
            second.set_result(None)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not worker._qwen4_pcp_pull_tasks
        assert done.pull_tasks_count == 0 and not done.failed
        assert pull_meta.pull_tasks_count == 0
        assert worker.finished_recving_reqs == {"req-1", "done"}
        assert pull_meta.failed == (outcome != "success")
        if pull_meta.failed:
            assert worker._invalid_block_ids.get_nowait() == {1}
            worker.xfer_stats.record_failed_recv.assert_called_once()
        assert worker._invalid_block_ids.empty()
        if outcome == "exception":
            log_error.assert_called_once()
            assert isinstance(log_error.call_args.kwargs["exc_info"], RuntimeError)
        else:
            log_error.assert_not_called()

    asyncio.run(run())


def test_mooncake_pcp_producer_need_send_counts_decoder_pcp_ranks():
    """P PCP=2 -> D PCP=2 (TP=1, PP=1): producer need_send must be 2, not 1."""
    import asyncio

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector

    qwen4_pcp_pd.apply_mooncake_pcp()

    worker = object.__new__(mooncake_connector.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.pp_size = 1
    worker.use_mla = False
    worker.kv_cache_config = SimpleNamespace(has_mamba_layers=True)
    worker._producer_cache_is_replicated = lambda: False
    worker.pp_rank = 0
    worker.pcp_size = 2
    worker.pcp_rank = 0
    worker._qwen4_gdn_head_size = 2
    worker.transfer_topo = SimpleNamespace(
        handshake_target_ranks=lambda remote_tp: [0]
    )
    worker.opaque_packed_storages = set()
    worker._encoder = MagicMock(encode=lambda r: b"ok")
    worker.finished_sending_reqs = set()
    worker.reqs_need_send = {}

    send_meta = mooncake_connector.SendBlockMeta(
        p_req_id="p-req-1",
        transfer_id="xfer-1",
        local_block_ids=[[1]],
        ready=asyncio.Event(),
    )
    send_meta.ready.set()
    worker.reqs_need_send["xfer-1"] = send_meta

    async def fake_build_params(ready_reqs, meta, local_regions, remote_regions):
        return ([], [], [], [], None)

    worker._prepare_transfer_regions = lambda meta: ([], [], None)
    worker._store_peer_layout = lambda meta, local, remote: None
    worker._build_transfer_params = fake_build_params

    class _FakeSock:
        def __init__(self):
            self.sent = []

        async def send_multipart(self, parts):
            self.sent.append(parts)

    sock = _FakeSock()
    meta_cls = mooncake_connector.MooncakeXferMetadata

    def _make_meta(d_pcp_rank: int):
        return meta_cls(
            req_blocks={"d-req-1": ("xfer-1", [[1]])},
            remote_hostname="127.0.0.1",
            remote_port=5000 + d_pcp_rank,
            remote_tp_rank=0,
            remote_tp_size=1,
            remote_pp_size=1,
            kv_caches_base_addr=[0],
            block_lens=[16],
            kv_block_lens=[16],
            qwen4_gdn_head_size=2,
            qwen4_gdn_head_rank=d_pcp_rank,
            remote_pcp_size=2,
        )

    async def run():
        # Consumer D0 pulls: need_send resolves to 2, sent=1 -> record stays alive!
        await worker.send_kv_to_decode(b"d0", sock, _make_meta(0))
        assert send_meta.need_send == 2
        assert send_meta.sent == 1
        assert "xfer-1" in worker.reqs_need_send
        assert "p-req-1" not in worker.finished_sending_reqs

        # Consumer D1 pulls: sent=2 == need_send -> record popped and finished!
        await worker.send_kv_to_decode(b"d1", sock, _make_meta(1))
        assert send_meta.sent == 2
        assert "xfer-1" not in worker.reqs_need_send
        assert "p-req-1" in worker.finished_sending_reqs

    asyncio.run(run())


def test_qsa_pcp_octave_switches_to_local_positions_before_forward_qsa(monkeypatch):
    """Octave KV write uses global positions [0..7]; local QSA on rank 1 uses [2,3,4,5]."""
    import vllm.forward_context as fc

    recorded = {}

    class _FakeImpl:
        octave_fmt = "fp8_octave"
        _octave_positions = None

        def do_kv_cache_update(self, layer, k, v, kv_cache, slot_mapping):
            recorded["kv_update_pos"] = self._octave_positions.tolist()

        def forward_qsa(self, layer, query, key, value, kv_cache, main, output, token_to_req):
            recorded["forward_qsa_pos"] = self._octave_positions.tolist()

    class _FakeIndexer:
        raw_key_cache = SimpleNamespace(prefix="raw")
        compressed_key_cache = SimpleNamespace(prefix="comp")

        def project_qk(self, hidden_states, positions):
            return hidden_states, hidden_states

        def _update_and_compress(self, full_k, global_positions, raw, compressed):
            pass

        def _select(self, q, local_compressed, topk_buf):
            pass

    class _FakeBatch:
        def __init__(self):
            self.positions = torch.arange(8, dtype=torch.int64)
            self.local_index = torch.tensor([2, 3, 4, 5], dtype=torch.int64)
            self.num_tokens = 4
            self.global_batch = SimpleNamespace(num_tokens=8, positions=self.positions)

        def gather(self, x):
            return torch.cat([x, x], dim=0)

    layer = SimpleNamespace(
        layer_name="qsa.0",
        impl=_FakeImpl(),
        indexer=_FakeIndexer(),
        kv_cache=torch.zeros(1),
        topk_indices_buffer=torch.zeros((8, 4), dtype=torch.int32),
    )
    comp_meta = SimpleNamespace(
        token_to_req=torch.zeros(8, dtype=torch.int32),
        num_actual_tokens=8,
    )
    main_meta = SimpleNamespace(
        slot_mapping=torch.arange(8, dtype=torch.int64),
        num_actual_tokens=8,
    )
    monkeypatch.setattr(
        fc,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"raw": SimpleNamespace(), "comp": comp_meta, "qsa.0": main_meta}
        ),
    )
    monkeypatch.setattr(
        qwen4_pcp,
        "query_metadata",
        lambda compressed, batch: SimpleNamespace(token_to_req=torch.zeros(4, dtype=torch.int32)),
    )

    hidden = torch.zeros(4, 8)
    local_positions = torch.tensor([2, 3, 4, 5], dtype=torch.int64)
    q = torch.zeros(4, 8)
    k = torch.zeros(4, 8)
    v = torch.zeros(4, 8)
    out = torch.zeros(4, 8)

    tok = qwen4_pcp._BATCH.set(_FakeBatch())
    try:
        qwen4_pcp._run_qsa(layer, hidden, local_positions, q, k, v, out)
    finally:
        qwen4_pcp._BATCH.reset(tok)
    assert recorded["kv_update_pos"] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert recorded["forward_qsa_pos"] == [2, 3, 4, 5]


@pytest.mark.parametrize(
    ("pcp_size", "head_sharded", "tp_rank"),
    [(1, False, 0), (2, True, 0), (2, True, 1)],
)
def test_mooncake_pcp_bootstrap_rejects_conflicting_worker_addr(
    pcp_size, head_sharded, tp_rank
):
    from fastapi.testclient import TestClient
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_utils

    qwen4_pcp_pd.apply_mooncake_pcp()
    server = mooncake_utils.MooncakeBootstrapServer("127.0.0.1", 0)
    client = TestClient(server.app)

    base = mooncake_utils.RegisterWorkerPayload(
        engine_id="p-engine",
        dp_rank=0,
        tp_rank=tp_rank,
        pp_rank=0,
        addr="tcp://10.0.0.1:5000",
        pcp_size=pcp_size,
        qwen4_gdn_head_sharded=head_sharded,
    ).model_dump()

    # Initial registration succeeds; identical retry is idempotent (HTTP 200).
    assert client.post("/register", json=base).status_code == 200
    assert client.post("/register", json=base).status_code == 200

    if head_sharded:
        before = client.get("/query").json()
        for other in ({"tp_rank": 1 - tp_rank}, {"pp_rank": 1}):
            assert client.post("/register", json=base | other).status_code == 400
            assert client.get("/query").json() == before
        assert client.post("/register", json=base).status_code == 200

    # Conflicting address for the same slot is rejected without mutating table.
    conflict = base | {"addr": "tcp://10.0.0.1:5001"}
    resp = client.post("/register", json=conflict)
    assert resp.status_code == 400, resp.text

    query = client.get("/query").json()
    assert query["0"]["worker_addr"][str(tp_rank)]["0"] == "tcp://10.0.0.1:5000"


@pytest.mark.parametrize("agents", [
    {0: {0: "tcp://p:5000"}, 1: {0: "tcp://p:5000"}},
    {0: {0: "p0"}, 1: {}},
    {0: {0: "p0"}},
    {0: {0: "p0"}, 1: {1: "p1"}},
    {0: {0: "p0"}, 1: {0: "p1", 1: "p2"}},
    {0: {0: "p0"}, 1: {0: "p1"}, 2: {0: "p2"}, 3: {0: "p3"}},
])
def test_pcp_invalid_cached_peer_fails_before_scheduling(agents):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector

    qwen4_pcp_pd.apply_mooncake_pcp()
    worker = object.__new__(mooncake_connector.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker._tp_size = {"p": 1}
    worker._remote_pcp_info = {"p": 2}
    worker._remote_qwen4_head_sharded = {"p": True}
    worker.pp_size, worker.pp_rank = 1, 0
    worker.transfer_topo = SimpleNamespace(handshake_target_ranks=lambda tp: [0])
    worker._remote_agents = {"p": agents}
    worker.receive_kv_from_single_worker = MagicMock()
    worker._handle_failed_recv = MagicMock()
    meta = SimpleNamespace(pull_tasks_count=0)
    worker.receive_kv("p", {"req": meta})
    worker.receive_kv_from_single_worker.assert_not_called()
    worker._handle_failed_recv.assert_called_once()
    assert worker._handle_failed_recv.call_args.args[1] == ["req"]
    assert meta.pull_tasks_count == 0


def _make_gdn_worker():
    from collections import OrderedDict

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
        mooncake_connector,
    )

    qwen4_pcp_pd.apply_mooncake_pcp()
    worker = object.__new__(mooncake_connector.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.tp_size = 1
    worker.pp_size = 1
    worker.pcp_rank = 0
    worker._qwen4_gdn_head_size = 2
    worker._qwen4_gdn_layouts = {
        "layer.0": ([4, 4096], 2, [16, 128, 128], 4, "torch.bfloat16", "torch.float32"),
    }
    worker.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            linear_num_key_heads=16,
            linear_key_head_dim=128,
            linear_num_value_heads=32,
            linear_value_head_dim=128,
        )
    )
    worker.kv_caches_base_addr = [0x100000]
    worker.block_len_per_layer = [1081344]
    worker.kv_block_len_per_layer = [1081344]
    worker.registered_layer_names = ["layer.0"]
    worker.registered_layer_indices = [0]
    worker.registered_group_indices = [0]
    worker.region_shared_groups = [(0,)]
    worker.region_row_offsets = [0]
    worker._prepared_transfer_regions = {}
    worker._layout_by_peer = OrderedDict()
    return worker


@pytest.mark.parametrize("compat_first", [True, False])
def test_mooncake_pcp_transfer_region_cache_isolates_gdn_layouts(compat_first):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
        mooncake_connector,
    )

    worker = _make_gdn_worker()
    remembered = []
    worker._remember_peer_layout = lambda meta, prepared: remembered.append(
        (getattr(meta, "layout_id", 0), prepared[2])
    )

    meta_cls = mooncake_connector.MooncakeXferMetadata

    def _make_meta(conv_shape, layout_id):
        return meta_cls(
            req_blocks={},
            remote_hostname="127.0.0.1",
            remote_port=5000,
            remote_tp_rank=0,
            remote_tp_size=1,
            remote_pp_size=1,
            kv_caches_base_addr=[0x200000],
            block_lens=[2162688],
            kv_block_lens=[2162688],
            registered_layer_names=["layer.0"],
            registered_layer_indices=[0],
            registered_group_indices=[0],
            registered_shared_group_ids=[(0,)],
            registered_row_offsets=[0],
            layout_id=layout_id,
            qwen4_gdn_head_size=1,
            qwen4_gdn_head_rank=0,
            qwen4_gdn_layouts_v2={
                "layer.0": (
                    conv_shape, 2, [32, 128, 128], 4, "torch.bfloat16", "torch.float32"
                )
            },
        )

    compat_meta = _make_meta([4, 8192], 1)
    incompat_meta = _make_meta([8192, 4], 2)

    if compat_first:
        local1, remote1, err1 = worker._prepare_transfer_regions(compat_meta)
        assert err1 is None and len(local1) == 13 and len(remote1) == 13
        local2, remote2, err2 = worker._prepare_transfer_regions(incompat_meta)
        assert err2 is not None and "matching conv state layouts" in err2
        assert local2 == [] and remote2 == []
    else:
        local1, remote1, err1 = worker._prepare_transfer_regions(incompat_meta)
        assert err1 is not None and "matching conv state layouts" in err1
        assert local1 == [] and remote1 == []
        local2, remote2, err2 = worker._prepare_transfer_regions(compat_meta)
        assert err2 is None and len(local2) == 13 and len(remote2) == 13

    # Re-calling incompatible layout hits error cache without remembering layout.
    prev_remembered = len(remembered)
    _, _, err_again = worker._prepare_transfer_regions(incompat_meta)
    assert err_again is not None and "matching conv state layouts" in err_again
    assert len(remembered) == prev_remembered

    # Re-calling compatible layout with layout_id=0 reuses cached 13 regions.
    compat_legacy = _make_meta([4, 8192], 0)
    local3, remote3, err3 = worker._prepare_transfer_regions(compat_legacy)
    assert err3 is None and len(local3) == 13 and len(remote3) == 13
    assert len(worker._prepared_transfer_regions) == 2


@pytest.mark.parametrize("state", ["conv", "SSM"])
@pytest.mark.parametrize("dtype,other", [("bfloat16", "float16"), ("float16", "bfloat16")])
@pytest.mark.parametrize(
    "mode,p_pcp,d_pcp",
    [
        ("head", 2, 1),
        ("prefix_scan", 2, 1),
        ("replicated", 2, 1),
        ("prefix_scan", 1, 2),
        ("replicated", 1, 2),
        ("replicated", 2, 2),
    ],
)
def test_gdn_dtype_change_rejects_cached_and_legacy_pulls(
    state, dtype, other, mode, p_pcp, d_pcp, monkeypatch
):
    import asyncio
    from unittest.mock import AsyncMock, Mock

    import msgspec
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
        mooncake_connector as mc,
    )

    monkeypatch.delenv("VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN", raising=False)
    config = _make_config(pcp=p_pcp, additional_config={"qwen4_pcp_gdn_mode": mode})
    producer = _make_gdn_worker()
    producer.pcp_size = p_pcp
    producer.model_config = config.model_config
    heads = qwen4_pcp_config.qwen4_gdn_head_size(config)
    producer._qwen4_gdn_head_size = heads
    producer.use_mla = False
    producer.kv_cache_config = SimpleNamespace(has_mamba_layers=True)
    producer.block_len_per_layer = producer.kv_block_len_per_layer = [2162688 // heads]
    producer._encoder = msgspec.msgpack.Encoder()
    producer.transfer_topo = SimpleNamespace(
        handshake_target_ranks=lambda size: [0], local_replicates_kv_cache=False
    )
    producer.opaque_packed_storages = set()
    producer._send_blocks = Mock()
    consumer = _make_gdn_worker()
    consumer.pcp_size = d_pcp
    consumer._qwen4_gdn_head_size = 1
    consumer.hostname = "127.0.0.1"
    consumer.rpc_port = 5000
    consumer.tp_rank = 0
    consumer._kv_layout_id = 17
    consumer.kv_caches_base_addr = [0x200000]
    consumer.block_len_per_layer = consumer.kv_block_len_per_layer = [2162688]

    def layouts(size, name):
        conv = name if state == "conv" else "bfloat16"
        ssm = name if state == "SSM" else "bfloat16"
        return {
            "layer.0": (
                [4, 8192 // size], 2, [32 // size, 128, 128], 2,
                f"torch.{conv}", f"torch.{ssm}",
            )
        }

    def pull(name, *, legacy=False):
        consumer._qwen4_gdn_layouts = layouts(1, name)
        meta = consumer._build_pull_metadata({}, include_layout=True)
        wire = msgspec.msgpack.encode(meta)
        if legacy:
            fields = msgspec.msgpack.decode(wire)
            typed = fields.pop("qwen4_gdn_layouts_v2")
            fields["qwen4_gdn_layouts"] = {"layer.0": typed["layer.0"][:4]}
            wire = msgspec.msgpack.encode(fields)
        return msgspec.msgpack.decode(wire, type=type(meta))

    producer._qwen4_gdn_layouts = layouts(heads, dtype)
    compact = consumer._build_pull_metadata({}, include_layout=False)
    good = pull(dtype)
    bad = pull(other)
    invalid_cases = [
        (bad, f"{state} dtype mismatch"),
        (pull(dtype, legacy=True), "dtype metadata"),
    ]
    bad_stride = pull(dtype)
    bad_stride.block_lens = [128]
    short_layout = pull(dtype)
    short_layout.block_lens = []
    overrun = pull(dtype)
    overrun.registered_row_offsets = [1]
    invalid_cases.extend([
        (bad_stride, "stride"),
        (short_layout, "metadata length"),
        (overrun, "stride"),
    ])
    if heads == 1:
        # Shape changes with identical byte counts bypass length-only checks.
        wrong_shape = pull(dtype)
        layout = wrong_shape.qwen4_gdn_layouts_v2["layer.0"]
        layout[0 if state == "conv" else 2].reverse()
        invalid_cases.append((wrong_shape, "shape"))
    for invalid, reason in invalid_cases:
        local, remote, err = producer._prepare_transfer_regions(good)
        assert err is None and len(local) == len(remote) == (13 if heads > 1 else 1)
        assert producer._lookup_peer_layout(compact) == (local, remote)
        src, dst, error = producer._prepare_transfer_regions(invalid)
        assert src == dst == [] and reason in error
        assert producer._lookup_peer_layout(compact) is None

        # Re-establish the ACK and exercise the actual send path, including
        # failure cache hits, before any block can be scheduled for copying.
        assert producer._prepare_transfer_regions(good)[2] is None
        invalid.req_blocks = {"req": ("transfer", [[0]])}
        sock = SimpleNamespace(send_multipart=AsyncMock())
        asyncio.run(producer.send_kv_to_decode(b"peer", sock, invalid))
        sock.send_multipart.assert_awaited_once()
        _, raw = sock.send_multipart.await_args.args[0]
        response = msgspec.msgpack.decode(raw, type=mc.MooncakeXferResponse)
        assert response.status == mc.MooncakeXferResponseStatus.ERROR
        assert reason in response.err_msg
        producer._send_blocks.assert_not_called()
        assert producer._lookup_peer_layout(compact) is None

    # Same remote metadata, but the local state dtype changed.
    producer._qwen4_gdn_layouts = layouts(heads, other)
    local, remote, err = producer._prepare_transfer_regions(good)
    assert local == remote == [] and f"{state} dtype mismatch" in err

    if heads == 1:
        # Ordinary PCP1 -> PCP1 continues to use the unmodified Core policy.
        producer.pcp_size = 1
        consumer.pcp_size = 1
        ordinary = pull(dtype)
        local, remote, err = producer._prepare_transfer_regions(ordinary)
        assert err is None and len(local) == len(remote) == 1
        if d_pcp > 1:
            assert producer._lookup_peer_layout(compact) is None
