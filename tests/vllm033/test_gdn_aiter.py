# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Unit tests for the vLLM 0.33 HCU AITER GDN extension."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das import gdn_aiter, gdn_aiter_activation


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    gdn_aiter.reset_state()
    for var in (
        "VLLM_HCU_GDN_PREFILL_BACKEND",
        "VLLM_HCU_GDN_BACKEND",
        "VLLM_HCU_GDN_DECODE_BACKEND",
    ):
        monkeypatch.delenv(var, raising=False)
    yield
    gdn_aiter.reset_state()


def test_extension_spec_contract():
    spec = gdn_aiter_activation.extension_spec()
    assert spec.name == "das-hcu-gdn-aiter"
    assert spec.api_version == 1
    assert "hcu-gdn-aiter" in spec.capabilities
    assert callable(spec.activate)


def test_patch_engine_args_adds_hcu_aiter_choice_and_maps_to_triton():
    class FakeEngineArgs:
        def __init__(self, gdn_prefill_backend=None, additional_config=None):
            self.gdn_prefill_backend = gdn_prefill_backend
            self.additional_config = (
                dict(additional_config) if additional_config is not None else {}
            )

        @staticmethod
        def add_cli_args(parser):
            parser.add_argument(
                "--gdn-prefill-backend",
                dest="gdn_prefill_backend",
                choices=["flashinfer", "triton", "cutedsl", "aiter_flydsl", "sycl"],
                default=None,
            )
            return parser

        def create_engine_config(self):
            if self.gdn_prefill_backend is not None:
                self.additional_config["gdn_prefill_backend"] = (
                    self.gdn_prefill_backend
                )
            return SimpleNamespace(additional_config=self.additional_config)

    fake_mod = SimpleNamespace(EngineArgs=FakeEngineArgs)
    assert gdn_aiter.patch_engine_args(fake_mod) is True
    assert gdn_aiter.patch_engine_args(fake_mod) is False  # idempotent

    parser = FakeEngineArgs.add_cli_args(argparse.ArgumentParser())
    ns = parser.parse_args(["--gdn-prefill-backend", "hcu-aiter"])
    assert ns.gdn_prefill_backend == "hcu-aiter"

    args = FakeEngineArgs(gdn_prefill_backend=ns.gdn_prefill_backend)
    cfg = args.create_engine_config()
    assert args.gdn_prefill_backend == "triton"
    assert cfg.additional_config["gdn_prefill_backend"] == "triton"
    assert cfg.additional_config[gdn_aiter.ADDITIONAL_CONFIG_KEY] == "hcu-aiter"


def test_patch_engine_args_adds_hcu_ck_choice_and_maps_to_triton():
    class FakeEngineArgs:
        def __init__(self, gdn_prefill_backend=None, additional_config=None):
            self.gdn_prefill_backend = gdn_prefill_backend
            self.additional_config = (
                dict(additional_config) if additional_config is not None else {}
            )

        @staticmethod
        def add_cli_args(parser):
            parser.add_argument(
                "--gdn-prefill-backend",
                dest="gdn_prefill_backend",
                choices=["flashinfer", "triton", "cutedsl", "aiter_flydsl", "sycl"],
                default=None,
            )
            return parser

        def create_engine_config(self):
            if self.gdn_prefill_backend is not None:
                self.additional_config["gdn_prefill_backend"] = (
                    self.gdn_prefill_backend
                )
            return SimpleNamespace(additional_config=self.additional_config)

    fake_mod = SimpleNamespace(EngineArgs=FakeEngineArgs)
    assert gdn_aiter.patch_engine_args(fake_mod) is True

    parser = FakeEngineArgs.add_cli_args(argparse.ArgumentParser())
    ns = parser.parse_args(["--gdn-prefill-backend", "hcu-ck"])
    assert ns.gdn_prefill_backend == "hcu-ck"

    args = FakeEngineArgs(gdn_prefill_backend=ns.gdn_prefill_backend)
    cfg = args.create_engine_config()
    assert args.gdn_prefill_backend == "triton"
    assert cfg.additional_config["gdn_prefill_backend"] == "triton"
    assert cfg.additional_config[gdn_aiter.ADDITIONAL_CONFIG_KEY] == "hcu-ck"

    gdn_aiter.record_prefill_backend(SimpleNamespace(additional_config=cfg.additional_config))
    assert gdn_aiter.requested_prefill_backend() == "hcu-ck"
    assert gdn_aiter.aiter_prefill_selected() is True
    assert gdn_aiter.requested_decode_backend() == "hcu-aiter"


def test_record_prefill_backend_precedence(monkeypatch):
    # Defaults to hcu-aiter when unset.
    assert gdn_aiter.requested_prefill_backend() == "hcu-aiter"
    assert gdn_aiter.requested_decode_backend() == "hcu-aiter"

    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "triton")
    assert gdn_aiter.requested_prefill_backend() == "triton"

    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "hcu-aiter")
    assert gdn_aiter.requested_prefill_backend() == "hcu-aiter"

    # Explicit triton in additional_config overrides env var.
    gdn_aiter.record_prefill_backend(
        SimpleNamespace(additional_config={"gdn_prefill_backend": "triton"})
    )
    assert gdn_aiter.requested_prefill_backend() == "triton"

    # hcu_gdn_prefill_backend selects hcu-aiter even when gdn_prefill_backend is triton.
    gdn_aiter.record_prefill_backend(
        SimpleNamespace(
            additional_config={
                "gdn_prefill_backend": "triton",
                gdn_aiter.ADDITIONAL_CONFIG_KEY: "hcu-aiter",
            }
        )
    )
    assert gdn_aiter.requested_prefill_backend() == "hcu-aiter"


def test_patch_fla_prefill_dispatches_and_falls_back(monkeypatch):
    calls = []

    def orig_fwd_h(
        k,
        w,
        u,
        g=None,
        gk=None,
        initial_state=None,
        output_final_state=False,
        chunk_size=64,
        save_new_value=True,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_offsets=None,
        use_exp2=False,
    ):
        calls.append(("orig_fwd_h", chunk_offsets))
        return "orig_h"

    def orig_fwd_o(
        q,
        k,
        v,
        h,
        g=None,
        scale=None,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=64,
        core_attn_out=None,
    ):
        calls.append(("orig_fwd_o",))
        return "orig_o"

    def fake_aiter_fwd_h(**kwargs):
        calls.append(("aiter_fwd_h", kwargs["chunk_offsets"].dtype))
        return "aiter_h"

    def fake_aiter_fwd_o(**kwargs):
        calls.append(("aiter_fwd_o",))
        return torch.ones_like(kwargs["v"])

    fake_chunk = SimpleNamespace(
        FLA_CHUNK_SIZE=64,
        chunk_gated_delta_rule_fwd_h=orig_fwd_h,
        chunk_fwd_o=orig_fwd_o,
    )
    assert gdn_aiter.patch_fla_prefill(fake_chunk) is True
    assert gdn_aiter.patch_fla_prefill(fake_chunk) is False

    # CPU tensors trigger graceful fallback to original Triton kernel.
    k = torch.zeros(1, 64, 4, 128, dtype=torch.bfloat16)
    u = torch.zeros(1, 64, 8, 128, dtype=torch.bfloat16)
    offsets = torch.tensor([0, 1], dtype=torch.int32)

    gdn_aiter.record_prefill_backend(
        SimpleNamespace(
            additional_config={gdn_aiter.ADDITIONAL_CONFIG_KEY: "hcu-aiter"}
        )
    )
    monkeypatch.setattr(
        gdn_aiter,
        "_resolve_aiter_kernel",
        lambda name: fake_aiter_fwd_h if "fwd_h" in name or "blockdim64" in name and "fwd_o" not in name else fake_aiter_fwd_o,
    )
    assert fake_chunk.chunk_gated_delta_rule_fwd_h(k, k, u, chunk_offsets=offsets) == "orig_h"

    # Bypass CUDA check to verify AITER dispatch + int64 chunk_offsets + core_attn_out copy.
    monkeypatch.setattr(gdn_aiter, "_aiter_fwd_h_unsupported", lambda *a: None)
    monkeypatch.setattr(gdn_aiter, "_aiter_fwd_o_unsupported", lambda *a: None)
    assert fake_chunk.chunk_gated_delta_rule_fwd_h(k, k, u, chunk_offsets=offsets) == "aiter_h"
    assert calls[-1] == ("aiter_fwd_h", torch.int64)

    out_buf = torch.zeros(1, 64, 8, 128, dtype=torch.bfloat16)
    res = fake_chunk.chunk_fwd_o(k, k, u, k, core_attn_out=out_buf.view(-1))
    assert calls[-1] == ("aiter_fwd_o",)
    assert torch.all(res == 1)


def test_patch_gdn_module_decode_remaps_null_state_indices(monkeypatch):
    seen = {}

    def orig_sigmoid(
        A_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        beta=1.0,
        threshold=20.0,
        scale=None,
        initial_state=None,
        inplace_final_state=True,
        cu_seqlens=None,
        ssm_state_indices=None,
        num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=False,
        is_kda=False,
    ):
        seen["orig_sigmoid"] = ssm_state_indices
        return "orig_sigmoid"

    def orig_packed(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        scale,
        initial_state,
        out,
        ssm_state_indices,
        use_qk_l2norm_in_kernel=False,
    ):
        seen["orig_packed"] = ssm_state_indices
        return "orig_packed"

    def fake_aiter_packed(*args, **kwargs):
        # ssm_state_indices is arg index 8
        seen["aiter_packed_indices"] = args[8]
        return "aiter_packed"

    fake_gdn = SimpleNamespace(
        _resolve_gdn_prefill_backend=lambda cfg: ("triton", "triton"),
        _log_gdn_backend_decision=lambda cfg, req, act: None,
        fused_sigmoid_gating_delta_rule_update=orig_sigmoid,
        fused_recurrent_gated_delta_rule_packed_decode=orig_packed,
        logger=SimpleNamespace(info_once=lambda *a, **kw: None),
    )
    assert gdn_aiter.patch_gdn_module(fake_gdn) is True
    assert gdn_aiter.patch_gdn_module(fake_gdn) is False

    idx = torch.tensor([0, 3, 0, 5], dtype=torch.int32)
    dummy = torch.zeros(4, 128, dtype=torch.bfloat16)

    # Default (hcu-aiter): remaps 0 -> -1 and calls aiter.
    monkeypatch.setattr(gdn_aiter, "_aiter_packed_decode_unsupported", lambda *a: None)
    monkeypatch.setattr(gdn_aiter, "_resolve_aiter_kernel", lambda name: fake_aiter_packed)
    assert fake_gdn.fused_recurrent_gated_delta_rule_packed_decode(
        dummy, dummy, dummy, dummy, dummy, 1.0, dummy, dummy, idx
    ) == "aiter_packed"
    assert seen["aiter_packed_indices"].tolist() == [-1, 3, -1, 5]

    # Explicit VLLM_HCU_GDN_DECODE_BACKEND=triton falls back to original.
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", "triton")
    assert fake_gdn.fused_recurrent_gated_delta_rule_packed_decode(
        dummy, dummy, dummy, dummy, dummy, 1.0, dummy, dummy, idx
    ) == "orig_packed"
