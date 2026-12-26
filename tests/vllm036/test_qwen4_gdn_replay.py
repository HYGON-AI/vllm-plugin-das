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
    monkeypatch.setattr(SpeculativeConfig, "compile_factors", lambda self: {"base": True})
    ops._install_config()
    ops._install_config()
    return Config.verify_and_update_config, SpeculativeConfig.compile_factors


def test_off_preserves_core_and_needs_no_library(patched):
    verify, compute = patched
    ops._LIBRARY.unlink()
    cfg = _replay_config()
    cfg.cache_config.use_replayssm = False
    verify(cfg)
    assert compute(cfg.speculative_config) == {"base": True}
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
    assert compute(cfg.speculative_config) == {
        **before, "hcu_qwen4_gdn_replay_v2": cfg.speculative_config._hcu_qwen4_replay,
    }
    assert before == {"base": True}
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


@pytest.mark.parametrize(
    "prefills,decodes,spec",
    [(1, 0, 0), (1, 0, 8), (0, 1, 0), (0, 0, 7)],
)
def test_replay_fallback_passes_original_qkv_view(monkeypatch, prefills, decodes, spec):
    import vllm.forward_context as context
    from hcu_vllm_das import gdn_decode
    from tests.vllm036.test_gdn_decode import _make_fake_core

    qwen, modules = _make_fake_core([])
    qwen.causal_conv1d_update = lambda *args: pytest.fail("unexpected replay")
    _, cls, parent = gdn_decode._prepare_decode_attention_oot(qwen, modules.__getitem__)
    monkeypatch.setattr(gdn_decode, "gdn_core_fused_mtp_allowed", lambda: False)
    m = NS(
        num_prefills=prefills,
        num_decodes=decodes,
        num_spec_decodes=spec,
        spec_sequence_masks=True if spec else None,
    )
    monkeypatch.setattr(
        context, "get_forward_context", lambda: NS(attn_metadata={"l": m})
    )
    calls = []
    monkeypatch.setattr(
        parent, "_forward_core", lambda self, *args: calls.append(args), raising=False
    )
    layer = cls(None, None)
    layer.prefix = "l"
    layer._hcu_gdn_replay = ops._Layer.__new__(ops._Layer)
    assert not layer.enable_fused_gdn_spec_decode
    qkv = torch.zeros(32, 12288)[:, :8192]
    assert not qkv.is_contiguous()
    layer._forward_core(qkv, None, None, None)
    assert len(calls) == 1 and calls[0][0] is qkv


def test_replay_consumes_native_bf16_convolution(monkeypatch):
    import vllm.forward_context as context
    from vllm.model_executor.layers.mamba import mamba_utils

    slots = torch.arange(1, 33, dtype=torch.int32).view(8, 4)
    cu = torch.arange(0, 33, 4, dtype=torch.int32)
    accepted = torch.ones(8, dtype=torch.int32)
    m = NS(
        num_prefills=0,
        num_decodes=0,
        spec_sequence_masks=True,
        num_spec_decodes=8,
        num_actual_tokens=32,
        spec_state_indices_tensor=slots,
        spec_query_start_loc=cu,
        num_accepted_tokens=accepted,
    )
    monkeypatch.setattr(
        context, "get_forward_context", lambda: NS(attn_metadata={"l": m})
    )
    monkeypatch.setattr(mamba_utils, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: NS(cuda_stream=0))
    dtype = torch.bfloat16
    raw = torch.zeros(32, 12288, dtype=dtype)[:, :8192]
    conv = torch.zeros(33, 8192, 6, dtype=dtype)
    weights = torch.zeros(8192, 1, 4, dtype=dtype)
    conv[1, 2048, :2] = torch.tensor([1.0078125, -1.4453125])
    weights[2048, 0, :2] = torch.tensor([1.4375, 1.0])
    layer = NS(
        prefix="l",
        kv_cache=(conv, torch.empty(33, 32, 128, 128)),
        conv1d=NS(weight=weights, bias=None),
        activation="silu",
        dt_bias=torch.zeros(32),
        A_log=torch.zeros(32),
    )
    projected = torch.zeros(32, 8192, dtype=dtype)
    calls = []

    def native(x, cache, w, bias, activation, **kwargs):
        assert x.data_ptr() == raw.data_ptr() and x.stride() == raw.stride()
        assert cache is conv and bias is None and activation == "silu"
        assert torch.equal(kwargs["conv_state_indices"], slots[:, 0])
        assert torch.equal(kwargs["num_accepted_tokens"], accepted)
        assert torch.equal(kwargs["query_start_loc"], cu)
        assert kwargs["max_query_len"] == 4 and not kwargs["validate_data"]
        # The previous kernel widened the products before cancellation.
        key = cache[1, 2048, :2]
        weight = w[2048, :2]
        native_sum = (key * weight).float().sum()
        wide_sum = (key.float() * weight.float()).sum()
        y = torch.nn.functional.silu(wide_sum).bfloat16().float()
        assert (y / torch.sqrt(y * y + 1e-6)).item() == pytest.approx(0.86309837)
        assert native_sum.item() == 0
        projected[0, 2048] = torch.nn.functional.silu(native_sum)
        calls.append("conv")
        return projected

    def verify(*args):
        assert args[0] == projected.data_ptr()
        assert args[15] == projected.stride(0)
        assert len(args) == 22
        calls.append("verify")
        return 0

    runner = ops._Layer(
        verify,
        torch.zeros(8, 5, dtype=torch.int64),
        torch.empty(8, 4, 32, 260),
        torch.empty(2, 32, 16, 128),
    )
    ab = torch.zeros(32, 32, dtype=dtype)
    assert runner.decode(
        layer, raw, ab, ab, torch.empty(32, 32, 128, dtype=dtype), native
    )
    assert calls == ["conv", "verify"]
