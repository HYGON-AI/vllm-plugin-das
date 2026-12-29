# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Routing and fallback contracts for the optional FP8 short-query path."""

from itertools import accumulate
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_hcu.model_executor.layers.shaobo_qwen35 import binding, scope
from vllm_hcu.v1.attention.backends import q27_fp8 as fp


@pytest.mark.parametrize("left", [True, False])
def test_mixed_edges(left):
    lens = [4] * 16
    lens = lens + [142, 4096] if left else [142, 4096] + lens
    starts = list(accumulate(lens, initial=0))
    plan = fp.mixed_plan(starts, sum(lens), 4096)
    assert len(plan) == 2
    for i, j, start, end, mx in plan:
        assert start == starts[i] and end == starts[j]
        assert mx == max(lens[i:j])
        assert (j - i) == (16 if mx == 4 else 2)
    assert plan[0][1] == plan[1][0]


@pytest.mark.parametrize(
    "lens",
    [
        [4096, 4, 4, 4],
        [4] * 16,
        [4] * 16 + [0, 100],
        [200] + [4] * 16 + [400],
        [4] * 16 + [500] + [4] * 16,
        [4] * 64 + [4096],
        [4] * 16 + [4096] * 4,
    ],
)
def test_unsupported_plans(lens):
    assert not fp.mixed_plan(list(accumulate(lens, initial=0)), sum(lens), max(lens))


def test_capture_uses_static_path(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    starts = NS(device=NS(type="cpu"))
    assert not fp.prepare("mixed", starts, 17, 4160, 4096)
    assert not fp.prepare("1", starts, 17, 4160, 4096)


def test_opt_in(monkeypatch):
    text = NS(intermediate_size=17408, head_dim=256, num_key_value_heads=4)
    config = NS(model_config=NS(hf_text_config=text))
    props = NS(gcnArchName="gfx946:sramecc+", multi_processor_count=96)
    monkeypatch.setattr(binding, "_eligible", lambda cfg: cfg is config)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    flags = [
        "VLLM_HCU_Q27_FP8_SEGMENT",
        "VLLM_HCU_SHAOBO_QWEN35_TUNED",
        "VLLM_HCU_SHAOBO_QWEN35_FP8",
    ]
    for flag in flags:
        monkeypatch.setenv(flag, "1")
    for flag in flags:
        monkeypatch.delenv(flag)
        assert not fp.mode_for(config)
        monkeypatch.setenv(flag, "1")
    assert fp.mode_for(config) == "1"
    monkeypatch.setenv(flags[0], "mixed")
    assert fp.mode_for(config) == "mixed"
    assert not fp.mode_for(None)
    text.head_dim = 128
    assert not fp.mode_for(config)
    text.head_dim = 256
    props.gcnArchName = "gfx942"
    assert not fp.mode_for(config)
    props.gcnArchName = "gfx946"
    props.multi_processor_count = 128
    assert not fp.mode_for(config)


def test_dispatch_and_fallback(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_Q27_FP8_NATIVE", raising=False)
    device = torch.device("cuda:0")

    def tensor(shape, dtype, stride=None):
        return NS(
            shape=shape,
            dtype=dtype,
            device=device,
            ndim=len(shape),
            is_cuda=True,
            stride=lambda i=None: stride if i is None else stride[i],
            numel=lambda: shape[0],
            is_contiguous=lambda: True,
        )

    fp8 = torch.float8_e4m3fn
    q = tensor((64, 24, 256), fp8)
    kv = tensor((1000, 128, 4, 256), fp8, (262144, 256, 32768, 1))
    scale = tensor((16, 4), torch.float32, (0, 0))
    scale.as_strided = Mock(return_value=scale)
    args = {
        "q": q,
        "k": kv,
        "v": kv,
        "out": tensor(q.shape, torch.bfloat16),
        "causal": True,
        "window_size": [-1, 0],
        "block_table": tensor((16, 40), torch.int32, (40, 1)),
        "seqused_k": tensor((16,), torch.int32),
        "cu_seqlens_q": tensor((17,), torch.int32),
        "max_seqlen_q": 4,
        "softmax_scale": 0.0625,
        "q_descale": scale,
        "k_descale": scale,
        "v_descale": scale,
    }
    launch = Mock()
    fallback = Mock()
    monkeypatch.setattr(fp, "launch", launch)
    assert fp.invoke("mixed", (), fallback, **args) is fallback.return_value
    invoke = scope.scoped(fp.invoke, device)
    assert invoke("mixed", (), fallback, **args) is args["out"]
    for change in [
        {"causal": False},
        {"window_size": [128, 0]},
        {"max_seqlen_q": 1},
        {"k_descale": tensor((16, 4), torch.float32, (4, 1))},
        {"softcap": 1},
    ]:
        assert invoke("mixed", (), fallback, **(args | change)) is fallback.return_value
    launch.assert_called_once()
    assert fallback.call_count == 6


def test_compat_plans_do_not_modify_the_original_table():
    from vllm_hcu.model_executor.layers.shaobo_qwen35.tuned import config, runtime

    plans = runtime._compat_plans(config.MM)
    assert plans[(4096, 5120, 17408)] == [(4608, 26633), (512, 26592)]
    assert plans[(16384, 16384, 5120)] == [(16384, 26592)]
    assert plans[(4, 14336, 5120)] == [(14336, 26655)]
    assert plans[(256, 14336, 5120)] == [(14336, 26577)]
    assert config.MM[(16384, 16384, 5120)] == [(16384, 26634)]
    for shape, stripes in config.MM.items():
        assert [w for w, _ in plans[shape]] == [w for w, _ in stripes]
        for (_, new), (_, old) in zip(plans[shape], stripes):
            assert new != 26634
            if old != 26634:
                assert new == old


def test_native_route_is_explicit_and_maps_interleaved_pages(monkeypatch):
    import sys

    vendor = Mock()
    fallback = Mock()
    monkeypatch.delenv("VLLM_HCU_Q27_FP8_NATIVE", raising=False)
    monkeypatch.setattr(fp, "_native_vendor", lambda: vendor)
    pages = torch.empty((3, 2, 4, 128, 256), dtype=torch.uint8)
    k, v = pages.unbind(1)
    table = torch.tensor([[0, 2, 1]], dtype=torch.int32)
    a = {
        "q": torch.empty((1, 24, 256)),
        "k": k.transpose(1, 2),
        "v": v.transpose(1, 2),
        "seqused_k": torch.tensor([340]),
        "cu_seqlens_q": torch.tensor([0, 1]),
        "block_table": table,
        "max_seqlen_k": 340,
        "max_seqlen_q": 1,
        "softmax_scale": 0.0625,
        "out": torch.empty((1, 24, 256), dtype=torch.bfloat16),
    }
    scales = {
        s: torch.tensor([float(i)])
        for i, s in enumerate(("q_descale", "k_descale", "v_descale"), 1)
    }
    assert fp._other_shapes(fallback, a, scales) is fallback.return_value
    vendor.assert_not_called()
    monkeypatch.setenv("VLLM_HCU_Q27_FP8_NATIVE", "1")
    view = Mock(side_effect=[(k, 2), (v, 2), (k, 1), (v, 1)])
    monkeypatch.setitem(sys.modules, fp.__package__ + ".fa_utils", NS(_page_view=view))
    assert fp._other_shapes(fallback, a, scales) is a["out"]
    kw = vendor.call_args.kwargs
    assert kw["layout"] == "bhsd" and kw["k"] is k and kw["v"] is v
    assert torch.equal(kw["block_table"], torch.tensor([[0, 4, 2]], dtype=torch.int32))
    assert all(kw[s] is scales[s] for s in scales)
    assert fp._other_shapes(fallback, a, scales) is fallback.return_value
    vendor.assert_called_once()
    monkeypatch.setattr(fp, "_native_vendor", lambda: None)
    assert fp._other_shapes(fallback, a, scales) is fallback.return_value


def test_page_scope_lifetime():
    table = torch.tensor([[11, 42]], dtype=torch.int32)

    @scope.page_scope
    def run():
        first, hit = scope.remap_pages(table)
        assert not hit
        second, hit = scope.remap_pages(table)
        assert hit and second is first
        assert not scope.remap_pages(table.clone())[1]
        return first

    assert run().tolist() == [[22, 84]]
    table.add_(1)
    assert run().tolist() == [[24, 86]]
    assert not scope.remap_pages(table)[1]


def test_fused_norm_consumer_lifetime(monkeypatch):
    from vllm_hcu.model_executor.layers.shaobo_qwen35.tuned import fusions

    monkeypatch.setattr(fusions, "norm_quant8", {(4,): Mock()})
    x = torch.randn(4, 5120, dtype=torch.bfloat16)
    w = x[0].clone()
    residual = x.clone()
    consumer = object()

    @fusions.decoder_scope
    def run():
        for t, c in [(x, object()), (x.clone(), consumer), (x.view_as(x), consumer)]:
            assert fusions.norm_pair(x, residual, w, consumer)
            pair = fusions.consume(t, c)
            assert (pair is not None) == (
                c is consumer and t.data_ptr() == x.data_ptr()
            )
            assert fusions.consume(x, consumer) is None
        assert fusions.norm_pair(x, residual, w, consumer)
        raise ValueError("test scope")

    with pytest.raises(ValueError, match="test scope"):
        run()
    assert fusions.consume(x, consumer) is None
    assert not fusions.norm_pair(x, residual, w, consumer)


@pytest.mark.parametrize("short_first", [True, False])
def test_hybrid_native_offsets(monkeypatch, short_first):
    lens = [4] * 16 + [128, 35]
    if not short_first:
        lens = lens[::-1]
    starts = list(accumulate(lens, initial=0))
    plan = fp.mixed_plan(starts, sum(lens), 128)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    q = torch.empty((sum(lens), 24, 256), dtype=torch.float8_e4m3fn)
    kv = torch.empty_strided((1, 128, 4, 256), (262144, 256, 32768, 1), dtype=q.dtype)
    table = torch.arange(18, dtype=torch.int32)[:, None]
    cu = torch.tensor(starts, dtype=torch.int32)
    d = torch.ones(1)
    a = {
        "q": q,
        "k": kv,
        "v": kv,
        "out": torch.empty_like(q, dtype=torch.bfloat16),
        "causal": True,
        "cu_seqlens_q": cu,
        "softmax_scale": 0.0625,
        "seqused_k": cu[1:],
        "block_table": table,
        "max_seqlen_q": 128,
        "max_seqlen_k": 512,
        "q_descale": d,
        "k_descale": d,
        "v_descale": d,
    }
    launch = Mock()
    vendor = Mock()
    fallback = Mock()
    monkeypatch.setattr(fp, "launch", launch)
    monkeypatch.setattr(fp, "_native_inputs", lambda a: None)
    invoke = scope.scoped(fp.invoke, q.device)
    assert invoke("hybrid", plan, fallback, **a) is fallback.return_value
    launch.assert_not_called()
    monkeypatch.setattr(fp, "_native_inputs", lambda a: (vendor, kv, kv, table * 2))
    assert invoke("hybrid", plan, fallback, **a) is a["out"]
    kw = vendor.call_args.kwargs
    assert kw["q"].shape[0] == 163 and kw["q"].dtype == q.dtype
    assert kw["cu_seqlens_q"].tolist() == (
        [0, 128, 163] if short_first else [0, 35, 163]
    )
    assert kw["block_table"].flatten().tolist() == ([32, 34] if short_first else [0, 2])
    assert launch.call_args.args[6].tolist() == list(range(0, 65, 4))
    assert launch.call_args.args[0].shape[0] == 64
    vendor.side_effect = RuntimeError("launch")
    with pytest.raises(RuntimeError, match="launch"):
        invoke("hybrid", plan, fallback, **a)
    fallback.assert_called_once()


@pytest.mark.parametrize("pages", [8192, 8193])
@pytest.mark.parametrize("lens", [[1], [4096], [4] * 16 + [4096]])
def test_native_virtual_page_span(monkeypatch, pages, lens):
    """Use real page views without allocating a multi-GiB cache."""
    from tests.fixtures.flash_attention import stub_flash_attn_extensions

    stub_flash_attn_extensions(monkeypatch)
    monkeypatch.setenv("VLLM_HCU_Q27_FP8_NATIVE", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    vendor, fallback, launch = Mock(), Mock(), Mock()
    monkeypatch.setattr(fp, "_native_vendor", lambda: vendor)
    monkeypatch.setattr(fp, "launch", launch)
    remap = Mock(wraps=scope.remap_pages)
    monkeypatch.setattr(scope, "remap_pages", remap)
    starts = list(accumulate(lens, initial=0))
    plan = fp.mixed_plan(starts, sum(lens), max(lens))
    with torch.device("meta"):
        q = torch.empty((sum(lens), 24, 256), dtype=torch.float8_e4m3fn)
        cache = torch.empty((pages, 2, 4, 128, 256), dtype=q.dtype)
        k, v = cache.unbind(1)
        table = torch.full((len(lens), 32), pages - 1, dtype=torch.int32)
        scale = torch.ones(1)
        out = torch.empty_like(q, dtype=torch.bfloat16)
        args = {
            "q": q,
            "k": k.transpose(1, 2),
            "v": v.transpose(1, 2),
            "out": out,
            "block_table": table,
            "cu_seqlens_q": torch.tensor(starts, dtype=torch.int32),
            "seqused_k": torch.tensor(lens, dtype=torch.int32),
            "max_seqlen_q": max(lens),
            "max_seqlen_k": max(lens),
            "q_descale": scale,
            "k_descale": scale,
            "v_descale": scale,
            "softmax_scale": 0.0625,
            "causal": True,
        }
    result = scope.scoped(fp.invoke, q.device)("hybrid", plan, fallback, **args)
    if pages == 8192:
        assert result is out
        vendor.assert_called_once()
        assert vendor.call_args.kwargs["k"].shape[0] == 2 * pages - 1
        assert launch.call_count == int(bool(plan))
        fallback.assert_not_called()
    else:
        assert result is fallback.return_value
        fallback.assert_called_once_with(**args)
        remap.assert_not_called()
        vendor.assert_not_called()
        launch.assert_not_called()
