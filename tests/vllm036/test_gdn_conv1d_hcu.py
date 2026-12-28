# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Qwen3.5 GDN causal conv1d provider: ownership, gating and numerics.

Use Core's CPU implementation as the independent reference for both the
optional provider and the large-stride fallback. Some HCU builds have
returned all zeros from Triton, so a device-to-device comparison is insufficient.
"""

from __future__ import annotations

import pytest


pytestmark = pytest.mark.hcu

SUPPORTED_LIVE_ARCHITECTURES = frozenset({"gfx936", "gfx938"})


def _provider_and_module(monkeypatch: pytest.MonkeyPatch, enabled: bool):
    """Import the provider with a fresh install state for this process."""

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv(
        "VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D", "1" if enabled else "0"
    )

    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    import hcu_vllm_das.gdn_conv1d as provider

    # Extension activation may already have installed it; reset so the switch
    # under test actually decides.
    from importlib import import_module
    original = import_module(provider._CANONICAL).causal_conv1d_fn
    monkeypatch.setattr(gdn, "causal_conv1d_fn", original)
    monkeypatch.setattr(provider, "_installed", None)
    monkeypatch.setattr(provider, "_installing", False)
    monkeypatch.setattr(provider, "_failure", None)
    monkeypatch.setattr(provider, "_kernel", None)
    monkeypatch.setattr(provider, "_resolving", False)
    return provider, gdn


def _replace_official(monkeypatch, provider, gdn, function):
    from functools import wraps
    from importlib import import_module
    canonical = import_module(provider._CANONICAL)
    function = wraps(canonical.causal_conv1d_fn)(function)
    monkeypatch.setattr(canonical, "causal_conv1d_fn", function)
    monkeypatch.setattr(gdn, "causal_conv1d_fn", function)


def _track_native(monkeypatch, provider):
    from functools import wraps
    native = provider._hcu_conv1d_fn()
    calls = []
    @wraps(native)
    def tracked(*args, **kwargs):
        calls.append(kwargs.get("seq_lens_cpu"))
        return native(*args, **kwargs)
    monkeypatch.setattr(provider, "_hcu_conv1d_fn", lambda: tracked)
    return calls


def test_large_blnhc_state_uses_core_without_wrapping(monkeypatch):
    import torch
    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
        causal_conv1d_fn_cpu,
    )

    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("requires an 8 GiB strided BF16 state view")
    monkeypatch.setattr(provider, "_hcu_conv1d_fn",
                        lambda: pytest.fail("unsafe HCU offset"))
    assert provider.install()
    torch.manual_seed(318)
    # Qwen Flash-Next BLNHC. Slot 210 crosses 2**32 BF16 elements.
    stride = 20_471_808
    dim = 10_240
    x = torch.randn(90, dim, dtype=torch.bfloat16).T
    weight = torch.randn(dim, 4, dtype=x.dtype) * 0.25
    lengths = torch.tensor([0, 26, 90], dtype=torch.int32)
    initial = torch.tensor([False, True])
    slots = torch.tensor([209, 210], dtype=torch.int32)
    states = torch.empty_strided(
        (211, dim, 3), (stride, 1, dim), device="cuda", dtype=x.dtype
    )
    reference = torch.randn(3, 3, dim, dtype=x.dtype).transpose(1, 2)
    states[209:].copy_(reference[1:])
    expected = causal_conv1d_fn_cpu(
        x, weight, None, conv_states=reference, query_start_loc=lengths,
        cache_indices=torch.tensor([1, 2], dtype=torch.int32),
        has_initial_state=initial, activation="silu",
    )
    actual = gdn.causal_conv1d_fn(
        x.cuda(), weight.cuda(), None, states, lengths.cuda(),
        cache_indices=slots.cuda(), has_initial_state=initial.cuda(),
        activation="silu",
    )
    torch.testing.assert_close(actual.cpu().float(), expected.float(),
                               rtol=4e-2, atol=4e-2)
    assert torch.equal(states[209:].cpu(), reference[1:])


def test_disabled_switch_leaves_core_symbol_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, gdn = _provider_and_module(monkeypatch, enabled=False)
    original = gdn.causal_conv1d_fn

    assert provider.install() is False
    assert gdn.causal_conv1d_fn is original
    assert provider.check_owned() is False
    provider.check_health()


def test_enabled_switch_installs_once_and_keeps_official_as_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    original = gdn.causal_conv1d_fn

    assert provider.install() is True
    bound = gdn.causal_conv1d_fn
    assert bound is not original
    # The production fallback must remain reachable, not a copied body.
    assert bound.__wrapped__ is original
    assert provider.check_owned() is True
    provider.check_health()

    # A second install is a no-op; it must not rewrap or lose the original.
    assert provider.install() is True
    assert gdn.causal_conv1d_fn is bound
    assert gdn.causal_conv1d_fn.__wrapped__ is original

    # Replacing the rebound symbol must be detected by check_health().
    monkeypatch.setattr(gdn, "causal_conv1d_fn", original)
    assert provider.check_owned() is False
    with pytest.raises(RuntimeError, match="no longer owned"):
        provider.check_health()


def test_seq_lens_derivation_matches_core_metadata_free_path() -> None:
    import torch

    from hcu_vllm_das.gdn_conv1d import _seq_lens_cpu

    query_start_loc = torch.tensor([0, 7, 15, 22], dtype=torch.int32)
    assert _seq_lens_cpu(query_start_loc).tolist() == [7, 8, 7]


@pytest.mark.parametrize("width", [2, 3, 4])
def test_installed_hcu_conv1d_matches_core_cpu_oracle(
    monkeypatch: pytest.MonkeyPatch,
    record_property,
    width,
) -> None:
    import torch

    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
        causal_conv1d_fn_cpu,
    )
    from vllm.platforms import current_platform

    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    calls = _track_native(monkeypatch, provider)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D", raising=False)

    assert current_platform.__class__.__module__ == "hcu_adapter.bridges.vllm"
    properties = torch.cuda.get_device_properties(0)
    architecture = properties.gcnArchName.split(":", 1)[0]
    assert architecture in SUPPORTED_LIVE_ARCHITECTURES
    assert provider.install() is True

    torch.manual_seed(20261204)
    dim = 128
    seqlens = [7, 8, 7]
    query_start_loc = torch.tensor(
        [0, 7, 15, 22], dtype=torch.int32, device="cuda"
    )
    total = int(query_start_loc[-1])
    batch = len(seqlens)

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        # Cover both contiguous (dim, total) and Qwen3.5's transposed
        # channel-last layout (total, dim).T with SD-transposed conv_states,
        # plus boolean activation normalization (True -> "silu", False -> None).
        for transposed, activation in (
            (False, "silu"),
            (True, "silu"),
            (True, True),
            (True, False),
        ):
            if transposed:
                x = torch.randn((total, dim), device="cuda", dtype=dtype).transpose(0, 1)
                states_raw = torch.randn(
                    (batch + 2, width - 1, dim), device="cuda", dtype=dtype
                )
                states = states_raw.transpose(-1, -2)
            else:
                x = torch.randn((dim, total), device="cuda", dtype=dtype)
                states = torch.randn(
                    (batch + 2, dim, width - 1), device="cuda", dtype=dtype
                )
            weight = torch.randn((dim, width), device="cuda", dtype=dtype) * 0.3
            bias = torch.randn((dim,), device="cuda", dtype=dtype) * 0.1
            # Real vLLM v1 block IDs start at 1; block 0 is NULL_BLOCK_ID.
            cache_indices = torch.arange(1, batch + 1, dtype=torch.int32, device="cuda")
            has_initial_state = torch.tensor([True, False, True], device="cuda")

            expected_states = states.cpu().clone()
            expected = causal_conv1d_fn_cpu(
                x.cpu(),
                weight.cpu(),
                bias.cpu(),
                conv_states=expected_states,
                query_start_loc=query_start_loc.cpu(),
                cache_indices=cache_indices.cpu(),
                has_initial_state=has_initial_state.cpu(),
                activation=activation,
            ).to("cuda")

            got_states = (
                states_raw.clone().transpose(-1, -2) if transposed else states.clone()
            )
            got = gdn.causal_conv1d_fn(
                x,
                weight,
                bias,
                got_states,
                query_start_loc,
                cache_indices=cache_indices,
                has_initial_state=has_initial_state,
                activation=activation,
            )
            torch.cuda.synchronize()

            assert got.shape == expected.shape
            torch.testing.assert_close(
                got.float(), expected.float(), rtol=4e-2, atol=4e-2
            )
            torch.testing.assert_close(
                got_states.cpu().float(), expected_states.float(), rtol=4e-2, atol=4e-2
            )
    assert len(calls) == 12
    record_property("conv1d_native_calls", len(calls))


def test_mtp3_two_prompt_build_and_update_match_cpu(monkeypatch):
    from types import SimpleNamespace

    import torch
    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import causal_conv1d_fn_cpu
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder

    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    calls = _track_native(monkeypatch, provider)
    assert provider.install()
    builder = GDNAttentionMetadataBuilder.__new__(GDNAttentionMetadataBuilder)
    builder.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(mamba_cache_mode="none", enable_prefix_caching=False))
    builder.kv_cache_spec = None
    builder.num_spec = 3
    builder.num_speculative_blocks = 3
    builder.use_replayssm = False
    builder.use_spec_decode = True
    builder.use_full_cuda_graph = False
    builder.gdn_prefill_backend = "triton"
    builder.checkpoint_builder = SimpleNamespace(build=lambda *args: None)
    table = torch.arange(1, 9, device="cuda", dtype=torch.int32).reshape(2, 4)
    updated = table.clone()
    updated[0, 0] = 0
    updated[1, 0] = 6
    originals = (table.clone(), updated.clone())
    offsets = torch.tensor([0, 7, 15], dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=offsets.cuda(), query_start_loc_cpu=offsets,
        seq_lens=offsets.diff().cuda(), seq_lens_cpu_upper_bound=offsets.diff(),
        is_prefilling=torch.ones(2, dtype=torch.bool), num_reqs=2,
        num_actual_tokens=15, max_query_len=8, max_seq_len=8,
        block_table_tensor=table, slot_mapping=torch.arange(15, device="cuda"),
    )
    built = builder.build(0, common, num_decode_draft_tokens_cpu=torch.tensor([-1, -1]))
    refreshed = builder.update_block_table(built, updated, common.slot_mapping)
    inputs = torch.randn(15, 128, device="cuda", dtype=torch.bfloat16).T
    weight = torch.randn(128, 4, device="cuda", dtype=torch.bfloat16) * 0.3
    for metadata, original, start in zip((built, refreshed), originals, (0, 7)):
        indices = metadata.non_spec_state_indices_tensor
        assert metadata.num_prefills == 2 and metadata.num_spec_decodes == 0
        assert indices.stride() == (4,)
        assert torch.equal(indices, original[:, 0])
        states = torch.randn(9, 3, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        expected_states = states.cpu().contiguous()
        reference_indices = original[:, 0].cpu().contiguous()
        expected = causal_conv1d_fn_cpu(
            inputs.cpu(), weight.cpu(), None, conv_states=expected_states,
            query_start_loc=offsets, cache_indices=reference_indices.masked_fill(
                reference_indices == 0, -1), has_initial_state=metadata.has_initial_state.cpu(),
            activation="silu", pad_slot_id=-1,
        )
        actual = gdn.causal_conv1d_fn(
            inputs, weight, None, states, common.query_start_loc,
            cache_indices=indices, has_initial_state=metadata.has_initial_state,
        )
        torch.testing.assert_close(actual[:, start:].cpu(), expected[:, start:], rtol=4e-2, atol=4e-2)
        torch.testing.assert_close(states.cpu(), expected_states, rtol=4e-2, atol=4e-2)
        assert torch.equal(table, originals[0]) and torch.equal(updated, originals[1])
    assert len(calls) == 2


@pytest.mark.parametrize("null_id", (None, 0, 5))
def test_hcu_conv1d_preserves_reserved_null_block_without_mutating_indices(
    monkeypatch: pytest.MonkeyPatch, null_id: int | None,
) -> None:
    """Default NULL_BLOCK_ID (0) and explicit null_block_id skip reserved rows."""
    import torch

    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
        causal_conv1d_fn_cpu,
    )

    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    assert provider.install() is True

    torch.manual_seed(20261205)
    dim, width = 128, 4
    query_start_loc = torch.tensor([0, 7, 15, 22], dtype=torch.int32, device="cuda")
    x = torch.randn((22, dim), device="cuda", dtype=torch.bfloat16).transpose(0, 1)
    weight = torch.randn((dim, width), device="cuda", dtype=torch.bfloat16) * 0.3
    bias = torch.randn((dim,), device="cuda", dtype=torch.bfloat16) * 0.1
    states = torch.randn((6, dim, width - 1), device="cuda", dtype=torch.bfloat16)
    before = states.clone()
    reserved = 0 if null_id is None else null_id
    cache_indices = torch.tensor([reserved, 2, 3], dtype=torch.int32, device="cuda")
    indices_before = cache_indices.clone()
    has_initial_state = torch.tensor([True, False, True], device="cuda")

    call_kwargs = dict(
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        activation="silu",
    )
    if null_id is not None:
        call_kwargs["null_block_id"] = null_id

    got = gdn.causal_conv1d_fn(
        x, weight, bias, states, query_start_loc, **call_kwargs
    )
    torch.cuda.synchronize()

    # Reserved null row and last slot (-1) must remain untouched; caller indices unchanged.
    assert torch.equal(states[reserved], before[reserved])
    assert torch.equal(states[-1], before[-1])
    assert torch.equal(cache_indices, indices_before)

    # Active rows (indices 2 and 3) must match Core's CPU oracle.
    expected_states = before.cpu().clone()
    cpu_indices = cache_indices.cpu().masked_fill(cache_indices.cpu() == reserved, -1)
    expected = causal_conv1d_fn_cpu(
        x.cpu(),
        weight.cpu(),
        bias.cpu(),
        conv_states=expected_states,
        query_start_loc=query_start_loc.cpu(),
        cache_indices=cpu_indices,
        has_initial_state=has_initial_state.cpu(),
        activation="silu",
        pad_slot_id=-1,
    )
    torch.testing.assert_close(
        got[:, 7:].cpu().float(), expected[:, 7:].float(), rtol=4e-2, atol=4e-2
    )
    torch.testing.assert_close(
        states[2:4].cpu().float(), expected_states[2:4].float(), rtol=4e-2, atol=4e-2
    )


def test_disabled_fallback_preserves_core_default_null_block_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When disabled after install, omitted null_block_id keeps Core default 0."""
    import torch
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    calls = []
    sentinel = object()

    def official(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    _replace_official(monkeypatch, provider, gdn, official)
    assert provider.install() is True
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D", "0")

    x = torch.zeros((2, 4), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((2, 4), device="cuda", dtype=torch.bfloat16)
    states = torch.zeros((3, 2, 3), device="cuda", dtype=torch.bfloat16)
    loc = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    assert gdn.causal_conv1d_fn(x, weight, None, states, loc) is sentinel
    assert len(calls) == 1
    assert calls[0][1]["pad_slot_id"] == PAD_SLOT_ID
    assert calls[0][1]["null_block_id"] == NULL_BLOCK_ID


@pytest.mark.parametrize(
    "reason",
    (
        "disabled",
        "dtype",
        "layout",
        "activation",
        "int_activation",
        "cpu_tensor",
        "mixed_state_dtype",
        "mixed_weight_dtype",
        "mixed_bias_dtype",
        "empty_batch",
        "none_cache_indices_distinct_null",
    ),
)
def test_unclaimed_call_preserves_all_official_arguments(monkeypatch, reason):
    import torch

    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    calls = []
    sentinel = object()

    def official(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    _replace_official(monkeypatch, provider, gdn, official)
    assert provider.install()
    if reason == "disabled":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D", "0")

    dev = "cpu" if reason == "cpu_tensor" else "cuda"
    x_dtype = torch.float64 if reason == "dtype" else torch.bfloat16
    x = torch.zeros((2, 4), device=dev, dtype=x_dtype)
    if reason == "layout":
        x = x.unsqueeze(0)
    weight = torch.zeros(
        (2, 4),
        device=dev,
        dtype=torch.float32 if reason == "mixed_weight_dtype" else x_dtype,
    )
    bias = torch.zeros(
        (2,),
        device=dev,
        dtype=torch.float32 if reason == "mixed_bias_dtype" else x_dtype,
    )
    conv_states = torch.zeros(
        (4, 2, 3),
        device=dev,
        dtype=torch.float32 if reason == "mixed_state_dtype" else x_dtype,
    )
    query_start_loc = (
        torch.tensor([0], device=dev, dtype=torch.int32)
        if reason == "empty_batch"
        else torch.tensor([0, 4], device=dev, dtype=torch.int32)
    )
    cache_indices = (
        None
        if reason == "none_cache_indices_distinct_null"
        else torch.tensor([1], device=dev, dtype=torch.int32)
    )
    has_initial_state = torch.tensor([False], device=dev)
    if reason == "activation":
        activation = "relu"
    elif reason == "int_activation":
        activation = 1
    else:
        activation = "silu"

    metadata = object()
    args = (x, weight, bias, conv_states, query_start_loc)
    kwargs = dict(
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        activation=activation,
        pad_slot_id=-7,
        null_block_id=-9,
        metadata=metadata,
        validate_data=True,
    )
    assert gdn.causal_conv1d_fn(*args, **kwargs) is sentinel
    assert calls == [(args, kwargs)]


def test_compiled_gdn_refuses_instead_of_using_official(monkeypatch):
    import torch

    provider, gdn = _provider_and_module(monkeypatch, enabled=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("compiled GDN must not silently fall back")

    _replace_official(monkeypatch, provider, gdn, forbidden)
    assert provider.install()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(RuntimeError, match="use --enforce-eager"):
        gdn.causal_conv1d_fn(torch.zeros(2, 4), None, None, None, None)


def test_real_dynamo_gdn_trace_cannot_reach_official(monkeypatch):
    import torch

    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    calls = []

    def official(*args, **kwargs):
        calls.append(True)
        return args[0]

    _replace_official(monkeypatch, provider, gdn, official)
    assert provider.install()

    def forward(x):
        return gdn.causal_conv1d_fn(x, None, None, None, None)

    # Dynamo reports a traced raise as Unsupported in fullgraph mode.
    from torch._dynamo.exc import Unsupported

    with pytest.raises((Unsupported, RuntimeError)):
        torch.compile(forward, backend="eager", fullgraph=True)(torch.zeros(2, 4))
    assert calls == []


@pytest.mark.parametrize("transposed_state", [False, True])
def test_conv1d_changed_metadata_graph_replay_matches_cpu_oracle(
    monkeypatch, transposed_state, record_property,
):
    import torch
    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import causal_conv1d_fn_cpu
    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    calls = _track_native(monkeypatch, provider)
    assert provider.install()
    torch.manual_seed(20261208)
    x = torch.randn((22, 128), device="cuda", dtype=torch.bfloat16).T
    weight = torch.randn((128, 4), device="cuda", dtype=x.dtype) * 0.3
    bias = torch.randn((128,), device="cuda", dtype=x.dtype) * 0.1
    shape = (5, 3, 128) if transposed_state else (5, 128, 3)
    state = torch.randn(shape, device="cuda", dtype=x.dtype)
    if transposed_state:
        state = state.transpose(1, 2)
    state[0].fill_(3.75)
    loc = torch.tensor([0, 3, 19, 22], device="cuda", dtype=torch.int32)
    indices = torch.tensor([0, 2, 3], device="cuda", dtype=torch.int32)
    indices_before = indices.clone()
    initial = torch.tensor([True, False, True], device="cuda")
    graph_x, graph_state, graph_loc = x.clone(), state.clone(), loc.clone()
    def run():
        return gdn.causal_conv1d_fn(
            graph_x, weight, bias, graph_state, graph_loc,
            cache_indices=indices, has_initial_state=initial, activation="silu",
        )
    run()
    torch.cuda.synchronize()
    graph_state.copy_(state)
    graph = torch.cuda.CUDAGraph()
    with monkeypatch.context() as capture:
        capture.setattr(provider, "_seq_lens_cpu", lambda _: (_ for _ in ()).throw(
            AssertionError("capture must not copy GPU lengths to the host")))
        with torch.cuda.graph(graph):
            output = run()
    new_x = torch.randn_like(x) * 1.5
    new_loc = torch.tensor([0, 8, 15, 22], device="cuda", dtype=torch.int32)
    graph_x.copy_(new_x)
    graph_loc.copy_(new_loc)
    graph_state.copy_(state)
    graph.replay()
    torch.cuda.synchronize()
    expected_state = state.cpu().clone()
    expected = causal_conv1d_fn_cpu(
        new_x.cpu(), weight.cpu(), bias.cpu(), expected_state, new_loc.cpu(),
        cache_indices=indices.cpu().masked_fill(indices.cpu() == 0, -1),
        has_initial_state=initial.cpu(), activation="silu", pad_slot_id=-1,
    )
    torch.testing.assert_close(output[:, 8:].cpu(), expected[:, 8:], rtol=4e-2, atol=4e-2)
    torch.testing.assert_close(graph_state.cpu(), expected_state, rtol=4e-2, atol=4e-2)
    torch.testing.assert_close(graph_state[0], state[0], rtol=0, atol=0)
    torch.testing.assert_close(indices, indices_before, rtol=0, atol=0)
    assert calls and calls[-1] == [22]
    provider.check_health()
    record_property("conv1d_native_calls", len(calls))
