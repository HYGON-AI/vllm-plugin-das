"""CPU boundary checks for the legacy Qwen3-VL E4M3 provider."""

import hashlib
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.v1.attention.backends import qwen3_vl_e4m3 as provider


def metadata(width, lengths, *, prefilling):
    common = SimpleNamespace(
        num_reqs=len(lengths), seq_lens_cpu_upper_bound=torch.tensor(lengths),
        query_start_loc_cpu=torch.arange(0, len(lengths) * width + 1, width),
        is_prefilling=torch.tensor(prefilling),
    )
    instance = SimpleNamespace(num_actual_tokens=len(lengths) * width,
                               max_query_len=width, max_seq_len=max(lengths),
                               use_cascade=False, causal=True)
    return instance, common


@pytest.mark.parametrize(("width", "lookahead", "expected"), (
    (4, True, (("lookahead", 0, 2, 0, 8, 4, 8192),)),
    (4, False, ()),
    (5, True, ()),
    (6, True, ()),
))
def test_capture_uses_model_limit_without_promoting_dummy_prefill(width, lookahead, expected):
    values = metadata(width, [width, width], prefilling=[False, False])
    assert provider.plan(*values, capture=True, model_limit=8192, lookahead=lookahead) == expected
    values[1].is_prefilling[0] = True
    assert not provider.plan(*values, capture=True, model_limit=8192, lookahead=lookahead)


def test_eager_split_reuses_fresh_projection_and_keeps_cached_kv():
    values = metadata(4, [127, 4, 89], prefilling=[False, True, True])
    runs = provider.plan(*values, capture=False, model_limit=8192, lookahead=True)
    assert tuple(run[0] for run in runs) == ("lookahead", "fresh", "extend")
    assert tuple(run[-1] for run in runs) == (127, 4, 89)


@pytest.mark.parametrize(("batch", "verified", "width"),
                         ((64, True, 2), (63, True, 1), (64, False, 1)))
def test_padded_width_applies_only_to_qualified_shape(batch, verified, width):
    query = torch.randn(batch, 32, 128, dtype=torch.bfloat16)
    output = torch.empty_like(query)
    kwargs = dict(q=query, out=output, max_seqlen_q=1, cu_seqlens_q=torch.arange(batch + 1))
    seen = []

    def paged(vendor, arguments, *, allow_large_e4m3):
        seen.append((arguments["max_seqlen_q"], allow_large_e4m3))
        arguments["out"].copy_(arguments["q"])
        return arguments["out"]

    provider.dispatch(None, paged, kwargs, None, None, (), padding={64}, verified=verified)
    assert seen == [(width, verified)]
    torch.testing.assert_close(output, query, atol=0, rtol=0)


def test_large_address_policy_needs_matching_already_loaded_binary(monkeypatch, tmp_path):
    monkeypatch.setenv("HCU_VLLM_QWEN3_VL_E4M3_64BIT_PA_BINARY", "wrong")
    assert not provider.native_binary()
    binary = tmp_path / "provider.so"
    binary.write_bytes(b"provider")
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    monkeypatch.delitem(sys.modules, "flash_attn_2_cuda", raising=False)
    monkeypatch.setenv("HCU_VLLM_QWEN3_VL_E4M3_64BIT_PA_BINARY", digest)
    assert not provider.native_binary()
    provider._binary_digest.cache_clear()
    monkeypatch.setitem(sys.modules, "flash_attn_2_cuda", SimpleNamespace(__file__=str(binary)))
    assert provider.native_binary()
    monkeypatch.setenv("HCU_VLLM_QWEN3_VL_E4M3_64BIT_PA_BINARY", "f" * 64)
    assert not provider.native_binary()
    provider._binary_digest.cache_clear()


def test_64bit_opt_in_does_not_admit_padding(monkeypatch):
    digest = "a" * 64
    monkeypatch.setattr(provider, "_native_binary_matches", lambda expected: expected == digest)
    monkeypatch.setenv("HCU_VLLM_QWEN3_VL_E4M3_64BIT_PA_BINARY", digest)
    monkeypatch.setenv("HCU_VLLM_QWEN3_VL_PADDED_DECODE", "1")
    assert provider.native_binary()
    assert not provider.padded_batches()
    monkeypatch.setenv("HCU_VLLM_QWEN3_VL_PADDED_DECODE_BINARY", digest)
    assert provider.padded_batches() == {64}



def test_paged_dispatch_preserves_caller_output_when_native_returns_copy():
    query = torch.randn(1, 32, 128, dtype=torch.bfloat16)
    output = torch.empty_like(query)
    kwargs = dict(q=query, out=output, max_seqlen_q=1, cu_seqlens_q=torch.tensor([0, 1]))

    def paged(vendor, arguments, *, allow_large_e4m3):
        return arguments["q"].clone()

    provider.dispatch(None, paged, kwargs, None, None, (), padding=(), verified=False)
    torch.testing.assert_close(output, query, atol=0, rtol=0)



@pytest.mark.parametrize(("requested", "early"), (
    ("HND", True), ("LBHNC", True), ("NHD", False), (None, False),
))
def test_hnd_opt_in_waits_for_resolved_layout_before_dispatch(monkeypatch, requested, early):
    from vllm_hcu.v1.attention.kv_cache_layout import is_hnd_layout

    if requested is None:
        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    else:
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", requested)
    resolved = SimpleNamespace(layer_view_order=(0, 2, 1, 3))
    config = SimpleNamespace(
        kv_cache_layout=None, get_resolved_kv_cache_layout=lambda: resolved,
    )
    assert is_hnd_layout(config, allow_requested=True) is early
    assert not is_hnd_layout(config)
    config.kv_cache_layout = "LBNHC"
    assert not is_hnd_layout(config, allow_requested=True)
    config.kv_cache_layout = "LBHNC"
    resolved.layer_view_order = (0, 1, 2, 3)
    assert is_hnd_layout(config)



def test_compile_policy_separates_the_bf16_query_path(monkeypatch):
    registry = dict(provider.envs.environment_variables)
    registry.pop(provider._COMPILE_FACTOR, None)
    monkeypatch.setattr(provider.envs, "environment_variables", registry)
    provider.register_compile_policy()
    provider.register_compile_policy()
    assert provider.envs.compile_factors()[provider._COMPILE_FACTOR] == "legacy-hnd-bf16-query-v1"



@pytest.mark.parametrize("fast", [False, True])
def test_q2_rounding_mode_dispatch_and_compile_key(monkeypatch, fast):
    monkeypatch.setenv("VLLM_HCU_QWEN3_VL_NGRAM_V2", "1")
    monkeypatch.setenv("HCU_VLLM_QWEN3_VL_FAST_CAUSAL_Q2", "1" if fast else "0")
    expected = "legacy-hnd-bf16-fast-causal-q2-v1" if fast else "legacy-hnd-bf16-q1-probability-v1"
    assert provider._compile_policy() == expected
    query = torch.randn(2, 32, 128, dtype=torch.bfloat16)
    output = torch.empty_like(query)
    unit_descale = torch.tensor(1.0)
    arguments = dict(q=query, out=output, max_seqlen_q=2, cu_seqlens_q=torch.tensor([0, 2]),
                     seqused_k=torch.tensor([4737]), block_table=torch.zeros((1, 75), dtype=torch.int32),
                     causal=True)

    def paged(vendor, args, *, allow_large_e4m3, q1_descale=None):
        assert allow_large_e4m3 and args["causal"]
        assert q1_descale is (None if fast else unit_descale)
        args["out"].copy_(args["q"])
        return args["out"]

    runs = (("lookahead", 0, 1, 0, 2, 2, 4737),)
    provider.dispatch(None, paged, arguments, None, None, runs, padding=(), verified=True,
                      q1_descale=unit_descale)
    torch.testing.assert_close(output, query, atol=0, rtol=0)


def test_q2_repairs_only_earlier_positions_that_cross_residual_threshold():
    lengths = torch.tensor([0, 128, 129, 130, 512, 513, 641, 4737], dtype=torch.int32)
    query = torch.arange(2 * len(lengths) * 3).reshape(2 * len(lengths), 1, 3)
    output = query.clone()

    def native(**arguments):
        assert arguments["q_descale"] is None
        assert arguments["max_seqlen_q"] == 1
        assert arguments["seqused_k"].tolist() == [0, 0, 128, 0, 0, 0, 640, 4736]
        assert arguments["q"].is_contiguous()
        return -arguments["q"]

    provider.repair_q2_residual_boundary(native, {"q": query, "seqused_k": lengths}, output)
    expected = query.clone()
    expected[torch.tensor([2, 6, 7]) * 2] *= -1
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("width,padding,expected_width", ((1, {2}, 2), (4, (), 4)))
def test_gfx946_keeps_native_pages_scales_and_output(width, padding, expected_width):
    from vllm_hcu.v1.attention.backends import qwen3_vl_gfx946 as gfx946

    query = torch.ones((2 * width, 32, 128)).to(gfx946.FP8)
    cache = torch.zeros((3, 8, 128, 128)).to(gfx946.FP8)
    out = torch.empty_like(query, dtype=torch.bfloat16)
    scale = torch.tensor([0.75])
    table = torch.tensor([[2], [1]], dtype=torch.int32)
    args = dict(q=query, k=cache, v=cache, out=out, layout="bhsd",
                max_seqlen_q=width, max_seqlen_k=128, block_table=table,
                cu_seqlens_q=torch.arange(3) * width, seqused_k=torch.tensor([128, 113]),
                causal=True, q_descale=scale, k_descale=scale, v_descale=scale)

    def vendor(**call):
        assert call["causal"] and call["max_seqlen_q"] == expected_width
        assert call["block_table"] is table and call["k"] is call["v"] is cache
        assert call["q_descale"] is call["k_descale"] is call["v_descale"] is scale
        shape = call["q"].shape
        return torch.arange(shape[0], dtype=out.dtype)[:, None, None].expand(shape).contiguous()

    gfx946.dispatch(vendor, args, None, None, (), padding=padding)
    assert out[:, 0, 0].tolist() == ([1, 3] if width == 1 else list(range(8)))


def test_gfx946_cached_prefill_gathers_valid_pages_and_fresh_skips_cache():
    from vllm_hcu.v1.attention.backends import qwen3_vl_gfx946 as gfx946

    q = torch.ones((34, 32, 128)).to(gfx946.FP8)
    k = torch.zeros((3, 8, 128, 128)).to(gfx946.FP8)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    fresh = torch.ones((34, 8, 128), dtype=torch.bfloat16)
    scale = torch.tensor([0.5])
    args = dict(q=q, k=k, v=k, out=out, block_table=torch.tensor([[2, 9], [0, 1]]),
                layout="bhsd", max_seqlen_q=17, max_seqlen_k=129, cu_seqlens_q=torch.tensor([0, 17, 34]),
                seqused_k=torch.tensor([17, 129]), q_descale=scale, k_descale=scale, v_descale=scale)
    seen = []

    def vendor(**call):
        seen.append(call["block_table"])
        assert call["layout"] == "bshd"
        assert call["k"].is_contiguous()
        if call["block_table"] is None:
            assert call["k"].dtype is gfx946.FP8
            assert call["k"][0, 0, 0].item() == 2.0
        return torch.ones_like(call["out"])

    # The padded page ID 9 is outside the allocation and must never be read.
    gfx946.dispatch(vendor, args, fresh, fresh, (), padding=())
    assert seen.pop().tolist() == [[0, 1], [2, 3]]
    runs = (("fresh", 0, 1, 0, 17, 17, 17), ("extend", 1, 2, 17, 34, 17, 129))
    gfx946.dispatch(vendor, args, fresh, fresh, runs, padding=())
    assert seen[0] is None and seen[1].tolist() == [[0, 1]]
    assert out.eq(1).all()
