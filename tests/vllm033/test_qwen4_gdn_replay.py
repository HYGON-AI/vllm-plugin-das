# SPDX-License-Identifier: Apache-2.0
"""Qwen4 v0.33 ReplaySSM admission and V2 lifecycle contracts."""

from types import SimpleNamespace as NS

import pytest
import torch
from hcu_vllm_das import qwen4_gdn_replay as ops


@pytest.fixture(autouse=True)
def defaults(monkeypatch, tmp_path):
    for key in (
        "VLLM_HCU_USE_CUSTOM_OPS",
        "VLLM_HCU_GDN_DECODE_BACKEND",
        "VLLM_GDN_DECODE_KERNEL",
    ):
        monkeypatch.delenv(key, raising=False)
    lib = tmp_path / "lib.so"
    lib.write_bytes(b"test")
    monkeypatch.setattr(ops, "_LIBRARY", lib)


def _replay_config():
    return NS(
        model_config=NS(dtype=torch.bfloat16),
        speculative_config=NS(method="mtp", num_speculative_tokens=3),
        parallel_config=NS(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
        ),
        cache_config=NS(
            enable_prefix_caching=True,
            replayssm_buffer_len=16,
            use_replayssm=True,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="float32",
        ),
        use_v2_model_runner=True,
        kv_transfer_config=None,
        scheduler_config=NS(max_num_seqs=64),
        additional_config={"existing": True},
    )


@pytest.fixture
def patched(monkeypatch):
    from vllm.config.speculative import SpeculativeConfig
    from vllm.model_executor.models.config import (
        Qwen4ExpForConditionalGenerationConfig as Config,
    )

    def original(cfg):
        if cfg.speculative_config.method == "dflash":
            raise ValueError("Core verifier rejected draft")

    monkeypatch.setattr(Config, "verify_and_update_config", staticmethod(original))
    monkeypatch.setattr(SpeculativeConfig, "compute_hash", lambda self: "base")
    ops._install_config()
    ops._install_config()
    return Config.verify_and_update_config, SpeculativeConfig.compute_hash


def test_off_preserves_core_and_needs_no_library(patched):
    verify, compute = patched
    ops._LIBRARY.unlink()
    cfg = _replay_config()
    cfg.cache_config.use_replayssm = False
    verify(cfg)
    assert compute(cfg.speculative_config) == "base"
    cfg.cache_config.use_replayssm = True
    with pytest.raises(ValueError, match="HCU_BUILD"):
        verify(cfg)
    cfg.speculative_config.method = "dflash"
    with pytest.raises(ValueError, match="Core verifier"):
        verify(cfg)


@pytest.mark.parametrize(
    "name,value",
    [
        ("VLLM_HCU_USE_CUSTOM_OPS", "0"),
        ("VLLM_HCU_GDN_DECODE_BACKEND", "triton"),
        ("VLLM_HCU_GDN_DECODE_BACKEND", "hcu-boltops"),
        ("VLLM_GDN_DECODE_KERNEL", "triton"),
    ],
)
def test_replay_respects_explicit_backend_and_master_switch(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="hcu-aiter"):
        ops.configure(_replay_config())


@pytest.mark.parametrize("opaque", [True, False])
def test_replay_owns_state_and_separates_compile_key(patched, opaque):
    verify, compute = patched
    cfg = _replay_config()
    if opaque:
        cfg.additional_config = NS(compute_hash=lambda: "opaque")
    original = cfg.additional_config
    before = compute(cfg.speculative_config)
    verify(cfg)
    assert not cfg.cache_config.use_replayssm
    assert cfg.additional_config is original
    assert compute(cfg.speculative_config) != before
    assert not opaque or original.compute_hash() == "opaque"


@pytest.mark.parametrize(
    "conv,ssm",
    [
        ("auto", "auto"),
        ("bfloat16", "auto"),
        ("float32", "auto"),
        ("float32", "float32"),
        ("float16", "float32"),
    ],
)
def test_replay_rejects_effective_dtype_before_mutation(conv, ssm):
    from hcu_vllm_das.qwen4_gdn_replay import configure

    cfg = _replay_config()
    cfg.cache_config.mamba_cache_dtype = conv
    cfg.cache_config.mamba_ssm_cache_dtype = ssm
    before = [vars(x).copy() for x in (cfg.cache_config, cfg.speculative_config)]
    with pytest.raises(ValueError, match="BF16.*FP32"):
        configure(cfg)
    assert before == [vars(x) for x in (cfg.cache_config, cfg.speculative_config)]
    assert cfg.additional_config == {"existing": True}


@pytest.mark.parametrize(
    "part,key,value",
    [
        ("parallel_config", "tensor_parallel_size", 2),
        ("parallel_config", "data_parallel_size", 2),
        ("parallel_config", "enable_dbo", True),
        ("cache_config", "enable_prefix_caching", False),
        ("cache_config", "replayssm_buffer_len", 8),
        ("cache_config", "kv_offloading_size", 8),
        ("cache_config", "mamba_ssm_cache_dtype", "bfloat16"),
        ("speculative_config", "num_speculative_tokens", 5),
        ("speculative_config", "method", "ngram"),
        ("scheduler_config", "max_num_seqs", 128),
        (None, "use_v2_model_runner", False),
        (None, "kv_transfer_config", object()),
    ],
)
def test_replay_rejects_unsupported_configs_without_mutation(part, key, value):
    from hcu_vllm_das.qwen4_gdn_replay import configure

    cfg = _replay_config()
    setattr(getattr(cfg, part) if part else cfg, key, value)
    with pytest.raises(ValueError, match="Qwen4"):
        configure(cfg)
    assert cfg.additional_config == {"existing": True}
    assert cfg.cache_config.use_replayssm


def test_replay_layout_and_padded_graph():
    from hcu_vllm_das.qwen4_gdn_replay import _Replay, validate_buffers

    replay = _Replay.__new__(_Replay)
    replay.rows = torch.ones(1, 8, 5, dtype=torch.int64)
    replay.begin(_batch(4, [3] * 4))
    assert not replay.active
    replay.begin(_batch(8, [3] * 7))
    assert replay.active and not replay.rows.any()
    rows = replay.rows[0]
    hist = torch.empty(8, 4, 32, 260)
    state = torch.empty(1, 32, 128, 128)
    validate_buffers(rows, hist, state, 8)
    for args in [
        (rows, hist, state, 9),
        (rows, hist[..., :259], state, 8),
        (rows, hist, state.transpose(2, 3), 8),
        (rows.int(), hist, state, 8),
    ]:
        with pytest.raises(ValueError):
            validate_buffers(*args)


def _batch(padded, drafts, *, eligible=True, prefill=False):
    import numpy as np

    return NS(
        num_reqs_after_padding=padded,
        num_reqs=len(drafts),
        num_draft_tokens=sum(drafts),
        num_draft_tokens_per_req=np.asarray(drafts) if sum(drafts) else None,
        has_prefill=prefill,
        decode_graph_eligible=eligible,
    )


def test_replay_no_empty_commit_and_no_stale_rows(monkeypatch):
    from hcu_vllm_das.qwen4_gdn_replay import _Replay

    replay = _Replay.__new__(_Replay)
    replay.rows = torch.ones(30, 64, 5, dtype=torch.int64)
    replay.history = torch.empty(1)
    calls = []
    replay.commit = lambda *args: calls.append(args[5:9]) or 0
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: NS(cuda_stream=0))
    for batch, active in [
        (_batch(8, [3] * 7), True),
        (_batch(64, [0] * 64, eligible=False, prefill=True), False),
        (_batch(64, [0] + [3] * 63, eligible=False, prefill=True), False),
        (_batch(16, [2] * 16), False),
        (_batch(16, [0] * 16), False),
        (_batch(8, [3, 1, 0, 0, 0, 0, 0], prefill=True), True),
    ]:
        replay.begin(batch)
        assert replay.active is active
        if active:
            assert not replay.rows.any()
            replay.rows.fill_(1)
        n = batch.num_reqs
        replay.finish(
            torch.arange(n),
            torch.zeros(n, dtype=torch.int32),
            torch.zeros(64, dtype=torch.int32),
            2176,
        )
    assert calls == [(64, 30, 7, 2176)] * 2


def test_only_bound_oot_layer_enters_replay(monkeypatch):
    from hcu_vllm_das import gdn_decode
    from tests.vllm033.test_gdn_decode import _make_fake_core

    qwen, modules = _make_fake_core([])
    _, cls, parent = gdn_decode._prepare_decode_attention_oot(qwen, modules.__getitem__)
    monkeypatch.setattr(gdn_decode, "gdn_core_fused_mtp_allowed", lambda: False)
    calls = []
    monkeypatch.setattr(
        parent,
        "_forward_core_fused_norm",
        lambda self, qkv, *rest: calls.append(qkv.is_contiguous()),
        raising=False,
    )
    plain, bound = cls(None, None), cls(None, None)
    hits = []
    bound._hcu_gdn_replay = NS(decode=lambda *args: hits.append(args[0]) or True)
    assert not plain.enable_fused_gdn_spec_decode
    assert bound.enable_fused_gdn_spec_decode
    qkv = torch.zeros(2, 4)[:, :2]
    for layer in (plain, bound):
        layer._forward_core_fused_norm(qkv, None, None, None, None)
    assert hits == [bound] and calls == [False]
    bound._hcu_gdn_replay.decode = lambda *args: False
    bound._forward_core_fused_norm(qkv, None, None, None, None)
    assert calls == [False, True]
