# SPDX-License-Identifier: Apache-2.0
"""Verify the GLM-5.3 DP8 packed collective and native fallback contract."""

from types import SimpleNamespace

import torch
from vllm.config.compilation import CUDAGraphMode

from hcu_vllm_das.quantization import glm53_packed_ag as packed


def test_glm53_packed_dispatch_preserves_native_payload_layout(monkeypatch):
    activations = torch.empty((4, 4096), dtype=torch.bfloat16)
    quantized = torch.arange(4 * 4096).reshape(4, 4096).to(torch.int8)
    scales = torch.tensor([[0.125], [0.25], [0.5], [1.0]])
    weights = torch.arange(32, dtype=torch.float32).reshape(4, 8) / 32
    ids = torch.arange(32, dtype=torch.int32).reshape(4, 8)
    sizes = [4] * 8
    calls = []

    def all_gatherv(payload, dim, sizes):
        calls.append((tuple(payload.shape), dim, tuple(sizes)))
        return payload.repeat(8, 1)

    config = SimpleNamespace(
        quant_dtype=torch.int8, per_act_token_quant=True, block_shape=None,
    )
    context = SimpleNamespace(
        dp_metadata=SimpleNamespace(get_chunk_sizes_across_dp_rank=lambda: sizes),
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    monkeypatch.setattr(packed, "_quantize_and_setup_dispatch",
                        lambda *_: (quantized, [scales], scales))
    monkeypatch.setattr(packed, "get_dp_group",
                        lambda: SimpleNamespace(world_size=8, all_gatherv=all_gatherv))
    monkeypatch.setattr(packed, "get_forward_context", lambda: context)
    monkeypatch.setattr(packed, "is_forward_context_available", lambda: True)
    fallback = object()
    monkeypatch.setattr(packed.MoEPrepareAndFinalizeNaiveDPEPModular, "prepare",
                        lambda *_: fallback)

    prepare = packed.Glm53PackedAgPrepare(num_dispatchers=8)
    x, scale, metadata, routed_ids, routed_weights = prepare.prepare(
        activations, weights, ids, 256, None, False, config,
    )
    assert calls == [((4, 1041), 0, (4,) * 8)]
    assert metadata is None
    for actual, expected in ((x, quantized), (scale, scales), (routed_ids, ids),
                             (routed_weights, weights)):
        assert actual.is_contiguous()
        assert torch.equal(actual, expected.repeat(8, 1))

    assert prepare.prepare(activations[:1], weights[:1], ids[:1], 256,
                           None, False, config) is fallback
    sizes[2] = 3
    assert prepare.prepare(activations, weights, ids, 256,
                           None, False, config) is fallback
    assert len(calls) == 1
