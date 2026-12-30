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


def _gdn_replay_graph(monkeypatch, tmp_path, replay_cls):
    from types import SimpleNamespace as NS

    from hcu_vllm_das import qwen4_new_kernels as kernels
    from hcu_vllm_das.build_qwen4_gfx936 import build_library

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
    replay = replay_cls(NS(modules=lambda: [layer]), 8, device)

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    slots = torch.arange(1, 33, dtype=torch.int32, device=device).view(8, 4)
    counts = torch.arange(8, dtype=torch.int32, device=device) % 4 + 1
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
    return run, replay, inputs, graph


@pytest.mark.hcu
@pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="requires HCU")
def test_gdn_replay_accepted_and_prefix_slots(monkeypatch, tmp_path):
    from types import SimpleNamespace as NS

    import numpy as np
    from hcu_vllm_das.qwen4_gdn_replay import _Replay

    run, replay, inputs, graph = _gdn_replay_graph(monkeypatch, tmp_path, _Replay)
    slots = inputs["state_indices"]
    device = slots.device
    counts = torch.arange(8, dtype=torch.int32, device=device) % 4 + 1
    mapping = torch.arange(7, -1, -1, device=device)
    computed = torch.arange(2176, 2184, device=device, dtype=torch.int32)
    batch = NS(
        num_reqs_after_padding=8,
        num_tokens_after_padding=32,
        decode_graph_eligible=True,
        num_draft_tokens=24,
        num_draft_tokens_per_req=np.full(8, 3),
    )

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


@pytest.mark.hcu
@pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="requires HCU")
def test_gdn_replay_dp2_continuation_and_padding(monkeypatch, tmp_path):
    from types import SimpleNamespace as NS

    import numpy as np
    from hcu_vllm_das.qwen4_gdn_replay import _RankLocalReplay

    run, replay, inputs, graph = _gdn_replay_graph(monkeypatch, tmp_path, _RankLocalReplay)
    device = replay.rows.device
    # Keep *independent* states between steps. The next verification must
    # read the page accepted on the previous step, even after crossing B.
    direct = {k: v.clone() for k, v in inputs.items()}
    ids = np.array([7, 2, 6, 1, 5, 0, 4, 3])
    block = 2176
    base = np.array([1, 2, 3, 4, 4, 4, 2, 3])
    positions = block + np.array([-1, 0, 1, 2, 3, 0, 1, 2]) - base
    for step in range(5):
        lengths = [4] * 8
        counts = np.roll(base, step)
        extension = None
        n = 8
        if step == 4:
            # A dummy step has no post hook. Leave a stale pointer table,
            # then switch to a smaller batch in the same captured graph.
            replay.rows.fill_(1)
            lengths = [4, 4, 4, 4, 1, 2, 3, 0]
            counts = np.array([0, 0, 3, 4, 1, 2, 3, 0])
            n = 7
            extension = np.arange(n) == 1
        sampled = torch.tensor(counts[:n], device=device, dtype=torch.int32)
        if extension is not None:
            counts[1] = 1
        positions += counts
        mapping = torch.tensor(ids[:n], device=device)
        computed = torch.empty(8, device=device, dtype=torch.int32)
        computed[mapping] = torch.tensor(positions[:n], device=device, dtype=torch.int32)
        inputs["cu_seqlens"][1:].copy_(torch.tensor(np.cumsum(lengths), device=device))
        inputs["raw_qkv"].normal_()
        for key in ("raw_qkv", "cu_seqlens", "num_accepted_tokens"):
            direct[key].copy_(inputs[key])
        run(**direct)
        expected = inputs["ssm_state"].clone()
        replay.begin(NS(num_reqs=n, idx_mapping_np=ids[:n], prefill_runs_as_decode_np=extension))
        assert not replay.rows.any()
        graph.replay()
        assert (replay.rows[0, :, 0] != 0).tolist() == [q == 4 for q in lengths]
        replay.finish(mapping, sampled, computed, block)
        for key in ("out", "conv_state"):
            torch.testing.assert_close(inputs[key], direct[key], rtol=0, atol=0)
        # Check the full page pool. Unaccepted slots and padding retain
        # their previous values. Short rows still use direct stores.
        for i, qlen in enumerate(lengths):
            for t in range(qlen):
                last = counts[i] - 1
                if qlen < 4 or t == last or t == last - positions[i] % block:
                    slot = 1 + 4 * i + t
                    expected[slot].copy_(direct["ssm_state"][slot])
        torch.testing.assert_close(inputs["ssm_state"], expected, rtol=0, atol=0)
        inputs["num_accepted_tokens"].copy_(torch.tensor(counts, device=device))


@pytest.mark.hcu
@pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="requires HCU")
def test_dspine_replay7_graph_and_prefix(monkeypatch, tmp_path):
    from types import SimpleNamespace as NS

    from hcu_vllm_das import qwen4_new_kernels as kernels
    from hcu_vllm_das.build_qwen4_gfx936 import build_library
    from hcu_vllm_das.qwen4_replay7 import CompactReplay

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
    replay = CompactReplay(NS(modules=lambda: [layer]), 8, device)

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    slots = torch.arange(1, 65, dtype=torch.int32, device=device).view(8, 8)
    counts = torch.arange(1, 9, dtype=torch.int32, device=device)
    mapping = torch.arange(7, -1, -1, device=device)
    table = torch.zeros(8, 3, device=device, dtype=torch.int32)
    table[mapping, 0] = torch.arange(9, 17, device=device, dtype=torch.int32)
    active = counts[:, None].expand(-1, 8).contiguous()
    state = torch.randn(17, 32, 128, 128, device=device)
    tables = torch.tensor(
        [[table.data_ptr(), state.data_ptr(), state.stride(0)]],
        dtype=torch.int64,
        device=device,
    )
    replay.extra = (tables.data_ptr(), table.stride(0))
    inputs = {
        "raw_qkv": rand(64, 8192),
        "conv_state": rand(17, 8192, 10),
        "conv_weight": rand(8192, 4),
        "a": rand(64, 32),
        "b": rand(64, 32),
        "A_log": torch.zeros(32, device=device),
        "dt_bias": torch.zeros(32, device=device),
        "state_indices": active,
        "num_accepted_tokens": counts.flip(0),
        "cu_seqlens": torch.arange(0, 65, 8, device=device, dtype=torch.int32),
        "ssm_state": state,
        "output_gate": rand(64, 32, 128),
        "norm_weight": torch.ones(128, device=device),
        "out": rand(64, 32, 128),
    }
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(**inputs, replay=layer._hcu_gdn_replay)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run(**inputs, replay=layer._hcu_gdn_replay)
    for offset in range(10):
        inputs["raw_qkv"].normal_()
        direct = inputs.copy()
        direct["out"] = inputs["out"].clone()
        direct["state_indices"] = slots
        direct["ssm_state"] = state.new_zeros((65, 32, 128, 128))
        direct["ssm_state"][
            slots.gather(1, counts.flip(0)[:, None].long() - 1).flatten()
        ] = state[1:9]
        direct["conv_state"] = inputs["conv_state"].new_zeros((65, 8192, 10))
        direct["conv_state"][slots[:, 0]] = inputs["conv_state"][1:9]
        if offset == 8:
            # The last two verification sequences are short and padded.
            inputs["cu_seqlens"][-2:].fill_(51)
        if offset == 9:
            # One real intermediate prompt token and one padding row.
            inputs["cu_seqlens"][-2:].fill_(49)
        run(**direct)
        original = state.clone()
        flags = torch.zeros(8, dtype=torch.bool)
        flags[6] = offset == 9
        replay.begin(NS(prefill_runs_as_decode_np=flags.numpy()))
        graph.replay()
        torch.testing.assert_close(state, original, rtol=0, atol=0)
        used = counts.clone()
        if offset == 8:
            used[-2:] = torch.tensor([3, 0], device=device)
        if offset == 9:
            used[-2:] = 0
            offset = 0  # The intermediate token also crosses a checkpoint.
        computed = torch.full_like(counts, 2304 + offset)
        replay.record(NS(num_spec_decodes=8, num_prefills=0))
        replay.finish(mapping, used, computed, 2304)
        if flags[6]:
            assert used[6].item() == 0
            used[6] = 1
        torch.testing.assert_close(inputs["out"], direct["out"], rtol=0, atol=0)
        torch.testing.assert_close(
            inputs["conv_state"][1:9], direct["conv_state"][slots[:, 0]], rtol=0, atol=0
        )
        expected = original.clone()
        for i, n in enumerate(used.tolist()):
            if n:
                expected[i + 1] = direct["ssm_state"][1 + i * 8 + n - 1]
            if n > offset:
                expected[i + 9] = direct["ssm_state"][1 + i * 8 + n - 1 - offset]
        torch.testing.assert_close(state, expected, rtol=0, atol=0)
