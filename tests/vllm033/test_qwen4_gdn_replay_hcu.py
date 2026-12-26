# SPDX-License-Identifier: Apache-2.0
"""Compare accepted and checkpoint states against direct stores on gfx936."""

import os
from pathlib import Path

import pytest
import torch


pytestmark = pytest.mark.hcu

@pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="requires HCU")
def test_gdn_replay_accepted_and_prefix_slots(monkeypatch, tmp_path):
    import subprocess
    from types import SimpleNamespace as NS

    import numpy as np
    import vllm.forward_context as context
    from hcu_vllm_das import qwen4_gdn_replay as ops
    from vllm.model_executor.layers.mamba import mamba_utils
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        causal_conv1d_update,
    )

    library = ops._LIBRARY
    if not library.is_file():
        source = Path(ops.__file__).parent / "csrc/qwen4_gdn_replay.hip"
        library = tmp_path / library.name
        subprocess.run(
            [
                "hipcc",
                "-x",
                "hip",
                "--offload-arch=gfx936",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(source),
                "-o",
                str(library),
            ],
            check=True,
        )
        monkeypatch.setattr(ops, "_LIBRARY", library)

    metadata = NS(
        num_prefills=0,
        num_decodes=0,
        spec_sequence_masks=True,
        num_spec_decodes=8,
        num_actual_tokens=32,
    )
    monkeypatch.setattr(mamba_utils, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(
        context, "get_forward_context", lambda: NS(attn_metadata={"l0": metadata})
    )
    layer = NS(
        _hcu_gdn_decode_owner=True,
        prefix="l0",
        gqa_interleaved_layout=False,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        num_k_heads=16,
        num_v_heads=32,
        tp_size=1,
        conv1d=NS(bias=None),
        activation="silu",
    )
    device = torch.device("cuda", torch.cuda.current_device())
    replay = ops._Replay(NS(modules=lambda: [layer]), 8, device)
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
        "out": rand(32, 32, 128),
    }

    def run(values, *, direct=False):
        metadata.spec_state_indices_tensor = values["state_indices"]
        metadata.spec_query_start_loc = values["cu_seqlens"]
        metadata.num_accepted_tokens = values["num_accepted_tokens"]
        layer.kv_cache = (values["conv_state"], values["ssm_state"])
        layer.conv1d.weight = values["conv_weight"].unsqueeze(1)
        layer.dt_bias = values["dt_bias"]
        layer.A_log = values["A_log"]
        runner = layer._hcu_gdn_replay
        if direct:
            # Null replay pointers select direct per-token state stores.
            from copy import copy

            runner = copy(runner)
            runner.launch = lambda *args: replay.launch(*args[:-2], 0, 0)
        assert runner.decode(
            layer,
            values["raw_qkv"],
            values["b"],
            values["a"],
            values["out"],
            causal_conv1d_update,
        )

    # Cancellation in head 0 distinguishes a widened convolution from
    # the installed Core provider. Compare its actual K, independently of
    # the direct-store mode of our verification kernel.
    probe = {k: v.clone() for k, v in inputs.items()}
    probe["num_accepted_tokens"].fill_(1)
    probe["raw_qkv"] = rand(32, 12288)[:, :8192]
    probe["conv_weight"][2048:2176].zero_()
    probe["conv_weight"][2048, 0] = 1.4375
    probe["conv_weight"][2048, 1] = 1.0
    probe["conv_state"][1, 2048, 0] = 1.0078125
    probe["conv_state"][1, 2048, 1] = -1.4453125
    reference = causal_conv1d_update(
        probe["raw_qkv"].clone(),
        probe["conv_state"].clone(),
        probe["conv_weight"],
        None,
        "silu",
        conv_state_indices=slots[:, 0],
        num_accepted_tokens=probe["num_accepted_tokens"],
        query_start_loc=probe["cu_seqlens"],
        max_query_len=4,
        validate_data=False,
    )
    key = reference[0, 2048:2176].float()
    run(probe)
    torch.testing.assert_close(
        layer._hcu_gdn_replay.k[0, 0],
        key * torch.rsqrt(key.square().sum() + 1e-6),
        rtol=1e-5,
        atol=1e-6,
    )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(inputs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run(inputs)

    for offset in range(4):
        inputs["raw_qkv"].normal_()
        computed.add_(1)
        if offset == 3:
            # Padded last row, short penultimate row (direct stores).
            inputs["cu_seqlens"][-2:].fill_(27)
            counts[-2] = 3
        direct = {k: v.clone() for k, v in inputs.items()}
        original = inputs["ssm_state"].clone()
        run(direct, direct=True)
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

    _check_decay_against_aiter(inputs, graph, replay, batch)


def _check_decay_against_aiter(inputs, graph, replay, batch):
    """Isolate decay with zero Q/K/V, then chain 544 four-token commits."""
    from aiter.ops.fla import vllm_fused_sigmoid_gating_delta_rule_update

    state = inputs["ssm_state"]
    device = state.device
    slots = inputs["state_indices"]
    accepted = inputs["num_accepted_tokens"]
    cu = inputs["cu_seqlens"]
    # Reuse the captured addresses, including the last two padded rows.
    cu.copy_(torch.arange(0, 33, 4, dtype=cu.dtype, device=device))
    accepted.fill_(4)
    inputs["raw_qkv"].zero_()
    inputs["conv_state"].zero_()
    inputs["conv_weight"].zero_()
    inputs["A_log"].fill_(4)
    inputs["a"].fill_(-16)
    inputs["a"][:, 1] = -15
    inputs["dt_bias"].fill_(-1)
    inputs["b"].zero_()
    state.fill_(1)

    # x=-17 rounds 1 + exp(x) to 1 in FP32. Head 1 uses x=-16 as a
    # positive control so a skipped update cannot pass the comparison.
    native = state.clone()
    q = torch.zeros(1, 32, 16, 128, dtype=torch.bfloat16, device=device)
    k = torch.zeros_like(q)
    v = torch.zeros(1, 32, 32, 128, dtype=q.dtype, device=device)
    dt_bias = inputs["dt_bias"].bfloat16()
    mapping = torch.arange(8, device=device)
    computed = torch.zeros_like(accepted)
    # Each request reads its previous fourth slot (accepted=4) and writes
    # four new states. Carry both independent state pools through the full
    # checkpoint interval. Only the fourth slot is committed by both paths.
    for step in range(2176 // 4):
        vllm_fused_sigmoid_gating_delta_rule_update(
            A_log=inputs["A_log"],
            a=inputs["a"],
            b=inputs["b"],
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            initial_state=native,
            inplace_final_state=True,
            cu_seqlens=cu,
            ssm_state_indices=slots,
            num_accepted_tokens=accepted,
            use_qk_l2norm_in_kernel=True,
        )
        replay.begin(batch)
        graph.replay()
        computed.add_(4)
        replay.finish(mapping, accepted, computed, 2176)
        if step == 0:
            assert native[4, 0, 0, 0].item() == 1
            assert native[4, 1, 0, 0].item() < 1
            torch.testing.assert_close(
                state[4::4, :2], native[4::4, :2], rtol=0, atol=0
            )

    # Guard against a stalled reference as well as a missed replay commit.
    assert native[4, 0, 0, 0].item() == 1
    assert 0.985 < native[4, 1, 0, 0].item() < 0.986
    torch.testing.assert_close(state[4::4], native[4::4], rtol=0, atol=0)
