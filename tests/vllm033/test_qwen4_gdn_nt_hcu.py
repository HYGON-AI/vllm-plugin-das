# SPDX-License-Identifier: Apache-2.0
"""Replay a small GDN graph after growing the eager NT workspace."""

import os
from pathlib import Path

import pytest
import torch


@pytest.mark.hcu
@pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="requires HCU")
def test_gdn_nt_graph_survives_workspace_growth(monkeypatch, tmp_path):
    from hcu_vllm_das import qwen4_new_kernels as kernels
    from hcu_vllm_das.build_qwen4_gfx936 import build_library

    assert torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936")
    library = Path(kernels.__file__).parent / "_gfx936/libgdn_conv_ssm_mtp_nt_v1.so"
    if not os.getenv("VLLM_HCU_GDN_NT_SSM_LIB"):
        if not library.is_file():
            library = tmp_path / library.name
            build_library("gdn_conv_ssm_mtp_nt", library)
        monkeypatch.setenv("VLLM_HCU_GDN_NT_SSM_LIB", str(library))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_GDN_NT_SSM", "1")
    monkeypatch.setattr(kernels, "_GDN_NT_WS_CACHE", {})
    run = kernels._load_gdn_conv_ssm_mtp_nt()
    assert run is not None
    device = torch.device("cuda", torch.cuda.current_device())
    hk, hv = 2, 4
    width = (2 * hk + hv) * 128

    def batch(rows):
        def rand(*shape):
            return torch.randn(*shape, device=device, dtype=torch.bfloat16)

        slots = torch.arange(rows, dtype=torch.int32, device=device)
        return dict(
            raw_qkv=rand(rows, width),
            conv_state=rand(rows, width, 6),
            conv_weight=rand(width, 4),
            a=rand(rows, hv),
            b=rand(rows, hv),
            A_log=torch.zeros(hv, device=device),
            dt_bias=torch.zeros(hv, device=device),
            state_indices=slots.view(-1, 4),
            cu_seqlens=torch.arange(0, rows + 1, 4, device=device, dtype=torch.int32),
            num_accepted_tokens=torch.ones(rows // 4, device=device, dtype=torch.int32),
            ssm_state=torch.zeros(rows, hv, 128, 128, device=device),
            output_gate=rand(rows, hv, 128),
            norm_weight=torch.ones(128, device=device),
            out=rand(rows, hv, 128),
        )

    def pointers():
        return tuple(t.data_ptr() for t in kernels._get_gdn_nt_workspace(device, 32, hk))

    small = batch(32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(**small)
    torch.cuda.current_stream().wait_stream(stream)
    before = pointers()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run(**small)
    for rows in (32, 516):
        run(**batch(rows))
        assert pointers() == before
        small["raw_qkv"].normal_()
        expected = {key: value.clone() for key, value in small.items()}
        run(**expected)
        graph.replay()
        for key in ("out", "conv_state", "ssm_state"):
            torch.testing.assert_close(small[key], expected[key], rtol=0, atol=0)


@pytest.mark.hcu
@pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="requires HCU")
def test_gdn_replay_accepted_and_prefix_slots(monkeypatch, tmp_path):
    from types import SimpleNamespace as NS

    import numpy as np
    from hcu_vllm_das import qwen4_new_kernels as kernels
    from hcu_vllm_das.build_qwen4_gfx936 import build_library
    from hcu_vllm_das.qwen4_gdn_replay import _Replay

    library = Path(kernels.__file__).parent / "_gfx936/libgdn_conv_ssm_mtp_nt_v1.so"
    if not library.is_file():
        library = tmp_path / library.name
        build_library("gdn_conv_ssm_mtp_nt", library)
    monkeypatch.setenv("VLLM_HCU_GDN_NT_SSM_LIB", str(library))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_GDN_NT_SSM", "1")
    run = kernels._load_gdn_conv_ssm_mtp_nt()
    monkeypatch.setattr(kernels, "_selected_gdn_decode", lambda: run)
    layer = NS(
        _hcu_fused_gdn_mtp_enabled=True,
        num_k_heads=16,
        num_v_heads=32,
        tp_size=1,
        conv1d=NS(bias=None),
        activation="silu",
    )
    device = torch.device("cuda", torch.cuda.current_device())
    replay = _Replay(NS(modules=lambda: [layer]), 8, device)
    batch = NS(
        num_reqs_after_padding=8,
        num_tokens_after_padding=32,
        decode_graph_eligible=True,
        num_draft_tokens=24,
        num_draft_tokens_per_req=np.full(8, 3),
    )

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    slots = torch.arange(1, 33, dtype=torch.int32, device=device).view(8, 4)
    counts = torch.arange(8, dtype=torch.int32, device=device) % 4 + 1
    mapping = torch.arange(7, -1, -1, device=device)
    computed = torch.arange(2176, 2184, device=device, dtype=torch.int32)
    inputs = {
        "raw_qkv": rand(32, 8192),
        "conv_state": rand(33, 8192, 6),
        "conv_weight": rand(8192, 4),
        "a": rand(32, 32),
        "b": rand(32, 32),
        "A_log": torch.zeros(32, device=device),
        "dt_bias": torch.zeros(32, device=device),
        "state_indices": slots,
        "num_accepted_tokens": counts.flip(0),
        "cu_seqlens": torch.arange(0, 33, 4, device=device, dtype=torch.int32),
        "ssm_state": torch.randn(33, 32, 128, 128, device=device),
        "output_gate": rand(32, 32, 128),
        "norm_weight": torch.ones(128, device=device),
        "out": rand(32, 32, 128),
    }
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(**inputs, replay=layer._hcu_gdn_replay)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run(**inputs, replay=layer._hcu_gdn_replay)

    for offset in range(4):
        inputs["raw_qkv"].normal_()
        computed.add_(1)
        if offset == 3:
            # Padded last row, short penultimate row (direct stores).
            inputs["cu_seqlens"][-2:].fill_(27)
            counts[-2] = 3
        direct = {k: v.clone() for k, v in inputs.items()}
        original = inputs["ssm_state"].clone()
        run(**direct)
        replay.begin(batch)
        graph.replay()
        recorded = replay.rows[0, :, 0] != 0
        assert recorded.sum().item() == (6 if offset == 3 else 8)
        torch.testing.assert_close(
            inputs["ssm_state"][:25], original[:25], rtol=0, atol=0
        )
        replay.finish(mapping, counts, computed, 2176)
        for key in ("out", "conv_state"):
            torch.testing.assert_close(inputs[key], direct[key], rtol=0, atol=0)
        boundary = counts - 1 - computed[mapping] % 2176
        for i in range(7 if offset == 3 else 8):
            for pos in {counts[i].item() - 1, boundary[i].item()}:
                if pos >= 0:
                    slot = slots[i, pos]
                    torch.testing.assert_close(
                        inputs["ssm_state"][slot],
                        direct["ssm_state"][slot],
                        rtol=0,
                        atol=0,
                    )
        # An intervening prefill must not consume the previous graph's rows.
        replay.begin(NS(num_reqs_after_padding=8, decode_graph_eligible=False))
        assert not replay.active
        replay.finish(mapping, torch.zeros_like(counts), computed, 2176)
        replay.begin(batch)
        assert not replay.rows.any()
