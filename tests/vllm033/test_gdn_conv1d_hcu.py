# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Qwen3.5 GDN causal conv1d provider: ownership, gating and numerics.

Core's Triton ``causal_conv1d_fn`` returns all zeros on this platform, so the
provider is a correctness requirement rather than an optimization. The live
case therefore compares against Core's own CPU implementation, which is the
only independent reference that agrees with a plain PyTorch derivation.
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
    original = gdn.causal_conv1d_fn
    while hasattr(original, "__wrapped__"):
        original = original.__wrapped__
    monkeypatch.setattr(gdn, "causal_conv1d_fn", original)
    monkeypatch.setattr(provider, "_installed", None)
    return provider, gdn


def test_disabled_switch_leaves_core_symbol_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, gdn = _provider_and_module(monkeypatch, enabled=False)
    original = gdn.causal_conv1d_fn

    assert provider.install() is False
    assert gdn.causal_conv1d_fn is original
    assert provider.check_owned() is False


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

    # A second install is a no-op; it must not rewrap or lose the original.
    assert provider.install() is True
    assert gdn.causal_conv1d_fn is bound
    assert gdn.causal_conv1d_fn.__wrapped__ is original


def test_seq_lens_derivation_matches_core_metadata_free_path() -> None:
    import torch

    from hcu_vllm_das.gdn_conv1d import _seq_lens_cpu

    query_start_loc = torch.tensor([0, 7, 15, 22], dtype=torch.int32)
    assert _seq_lens_cpu(query_start_loc).tolist() == [7, 8, 7]


def test_installed_hcu_conv1d_matches_core_cpu_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
        causal_conv1d_fn_cpu,
    )
    from vllm.platforms import current_platform

    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D", raising=False)


    assert current_platform.__class__.__module__ == "hcu_adapter.bridges.vllm"
    properties = torch.cuda.get_device_properties(0)
    architecture = properties.gcnArchName.split(":", 1)[0]
    assert architecture in SUPPORTED_LIVE_ARCHITECTURES
    assert provider.install() is True

    torch.manual_seed(20261204)
    dim, width = 128, 4
    seqlens = [7, 8, 7]
    query_start_loc = torch.tensor(
        [0, 7, 15, 22], dtype=torch.int32, device="cuda"
    )
    total = int(query_start_loc[-1])
    batch = len(seqlens)

    for dtype in (torch.bfloat16, torch.float16):
        x = torch.randn((dim, total), device="cuda", dtype=dtype)
        weight = torch.randn((dim, width), device="cuda", dtype=dtype) * 0.3
        bias = torch.randn((dim,), device="cuda", dtype=dtype) * 0.1
        states = torch.randn((batch + 2, dim, width - 1), device="cuda", dtype=dtype)
        cache_indices = torch.arange(batch, dtype=torch.int32, device="cuda")
        has_initial_state = torch.tensor([True, False, True], device="cuda")

        expected = causal_conv1d_fn_cpu(
            x.cpu(), weight.cpu(), bias.cpu(),
            conv_states=states.cpu(),
            query_start_loc=query_start_loc.cpu(),
            cache_indices=cache_indices.cpu(),
            has_initial_state=has_initial_state.cpu(),
            activation="silu",
        ).to("cuda")

        got = gdn.causal_conv1d_fn(
            x, weight, bias, states.clone(), query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation="silu",
        )
        torch.cuda.synchronize()

        assert got.shape == expected.shape
        torch.testing.assert_close(
            got.float(), expected.float(), rtol=4e-2, atol=4e-2
        )


@pytest.mark.parametrize("reason", ("disabled", "dtype", "layout", "activation"))
def test_unclaimed_call_preserves_all_official_arguments(monkeypatch, reason):
    import torch

    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    calls = []
    sentinel = object()

    def official(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(gdn, "causal_conv1d_fn", official)
    assert provider.install()
    if reason == "disabled":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D", "0")
    x = torch.zeros((2, 4), dtype=torch.float64 if reason == "dtype" else torch.float32)
    if reason == "layout":
        x = x.unsqueeze(0)
    activation = "relu" if reason == "activation" else "silu"
    metadata = object()
    args = (x, object(), object(), object(), object())
    kwargs = dict(cache_indices=object(), has_initial_state=object(),
                  activation=activation, pad_slot_id=-7, null_block_id=-9,
                  metadata=metadata, validate_data=True)
    assert gdn.causal_conv1d_fn(*args, **kwargs) is sentinel
    assert calls == [(args, kwargs)]


@pytest.mark.parametrize("null_id", (0, 5))
def test_distinct_null_block_delegates_without_touching_state(monkeypatch, null_id):
    import torch
    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    calls = []
    sentinel = object()
    def official(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel
    monkeypatch.setattr(gdn, "causal_conv1d_fn", official)
    assert provider.install()
    def forbidden():
        raise AssertionError("vendor cannot represent distinct null blocks")
    monkeypatch.setattr(provider, "_hcu_conv1d_fn", forbidden)
    states = torch.randn(6, 2, 3)
    before = states.clone()
    args = (torch.zeros(2, 4), torch.zeros(2, 4), None, states,
            torch.tensor([0, 2, 4], dtype=torch.int32))
    kwargs = dict(cache_indices=torch.tensor([null_id, 2]),
                  has_initial_state=torch.tensor([True, True]),
                  activation="silu", metadata=None, pad_slot_id=-1,
                  null_block_id=null_id, validate_data=True)
    assert gdn.causal_conv1d_fn(*args, **kwargs) is sentinel
    assert calls == [(args, kwargs)]
    torch.testing.assert_close(states, before)


def test_compiled_gdn_refuses_instead_of_using_official(monkeypatch):
    import torch
    provider, gdn = _provider_and_module(monkeypatch, enabled=True)
    def forbidden(*args, **kwargs):
        raise AssertionError("compiled GDN must not silently fall back")
    monkeypatch.setattr(gdn, "causal_conv1d_fn", forbidden)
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
    monkeypatch.setattr(gdn, "causal_conv1d_fn", official)
    assert provider.install()
    def forward(x):
        return gdn.causal_conv1d_fn(x, None, None, None, None)
    # Dynamo reports a traced raise as Unsupported in fullgraph mode.
    from torch._dynamo.exc import Unsupported
    with pytest.raises((Unsupported, RuntimeError)):
        torch.compile(forward, backend="eager", fullgraph=True)(torch.zeros(2, 4))
    assert calls == []
