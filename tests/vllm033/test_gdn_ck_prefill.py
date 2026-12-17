import inspect
import os
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das import gdn_ck


def test_missing_library_prelaunch_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_HCU_GDN_CK_LIBRARY", str(tmp_path / "missing.so"))
    gdn_ck._kernel.cache_clear()
    try:
        assert gdn_ck._kernel() is None
    finally:
        gdn_ck._kernel.cache_clear()


@pytest.mark.hcu
@pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="needs gfx936 and built CK library")
def test_real_qwen_core_prefill_checkpoint_and_fallback(monkeypatch):
    from hcu_vllm_das import mamba_prefill_checkpoint as provider
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as module
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices, prepare_chunk_offsets

    class TestLayer(module.QwenGatedDeltaNetAttention):
        pass

    monkeypatch.setattr(module, "QwenGatedDeltaNetAttention", TestLayer)
    monkeypatch.setattr(TestLayer, "_forward_core", inspect.unwrap(TestLayer._forward_core))
    monkeypatch.setattr(module, "_hcu_ck_prefill_dispatch", None, raising=False)
    monkeypatch.setattr(module, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(module, "causal_conv1d_fn", lambda inputs, *args, **kwargs: inputs)
    monkeypatch.setattr(module, "fla_chunk_gated_delta_rule", module.fla_chunk_gated_delta_rule)
    monkeypatch.setenv("VLLM_HCU_MAMBA_PREFILL_CHECKPOINT", "1")
    monkeypatch.delenv("VLLM_HCU_GDN_CHECKPOINT_BACKEND", raising=False)
    monkeypatch.setattr(gdn_ck, "requested_prefill_backend", lambda: "hcu-ck")
    gdn_ck.install()
    assert getattr(TestLayer._forward_core, "_hcu_ck_prefill", False)
    assert provider.patch_gdn(module)
    assert gdn_ck.prebuilt(torch.device("cuda"), "ck_gdn", "ck_gdn_prefill_slot",
                           "gdn_ck", "VLLM_HCU_GDN_CK_LIBRARY") or gdn_ck._kernel() is not None

    torch.manual_seed(1210)
    device = "cuda"
    def index(values):
        return torch.tensor(values, dtype=torch.int32, device=device)
    def inputs(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16) * 0.1
    seq = index([0, 193, 322])
    live = index([3, 1])
    history = torch.tensor([True, False], device=device)
    checkpoint = MambaPrefillCheckpointMetadata(index([128, 64]), index([4, 2]))
    metadata = module.GDNAttentionMetadata(
        num_prefills=2, num_prefill_tokens=322, num_decodes=0, num_decode_tokens=0,
        num_spec_decodes=0, num_spec_decode_tokens=0, num_actual_tokens=322, checkpoint=checkpoint,
        has_initial_state=history, non_spec_query_start_loc=seq, non_spec_state_indices_tensor=live,
        prefill_state_indices=live, prefill_query_start_loc=seq, prefill_has_initial_state=history,
        chunk_indices=prepare_chunk_indices(seq, 64), chunk_offsets=prepare_chunk_offsets(seq, 64))
    monkeypatch.setattr(module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"gdn": metadata}))
    pool = torch.empty_strided((6, 32, 128, 128), (32 * 16384 + 3, 16384, 128, 1), device=device)
    pool.normal_(0, .1)
    initial = pool.clone()
    guards = pool.as_strided((5, 3), (pool.stride(0), 1), 32 * 16384)
    guards.fill_(17)
    conv = inputs(6, 8192, 3)
    packed, gate_a, gate_b = inputs(322, 8192), inputs(322, 32), inputs(322, 32)
    layer = SimpleNamespace(
        prefix="gdn", tp_size=1, gdn_prefill_backend="triton", enable_packed_recurrent_decode=False,
        kv_cache=(conv, pool), conv_kernel_size=4, conv1d=SimpleNamespace(weight=inputs(8192, 1, 4), bias=None),
        activation="silu", rearrange_mixed_qkv=lambda _: (None, None, None), num_k_heads=16, head_k_dim=128,
        head_v_dim=128, A_log=torch.zeros(32, device=device), dt_bias=torch.zeros(32, device=device))
    fallback_calls = []
    def fallback(**kwargs):
        fallback_calls.append(True)
        kwargs.pop("aiter_prefill_metadata")
        return module.fla_chunk_gated_delta_rule(**kwargs)
    layer.chunk_gated_delta_rule = fallback
    def forward():
        out = inputs(322, 32, 128)
        TestLayer._forward_core(layer, packed, gate_b, gate_a, out)
        return out
    with torch.inference_mode():
        with monkeypatch.context() as patch:
            patch.setattr(module, "_hcu_ck_prefill_dispatch", lambda *args: None)
            expected = forward()
        assert len(fallback_calls) == 1
        expected_pool = pool.clone()
        pool.copy_(initial)
        conv.zero_()
        actual = forward()
        assert len(fallback_calls) == 1
        assert torch.equal(conv[4], packed[125:128].T)
        assert torch.equal(conv[2], packed[254:257].T)
        for observed, target in ((actual, expected), (pool[live], expected_pool[live]),
                                 (pool[index([2, 4])], expected_pool[index([2, 4])])):
            assert (observed.float() - target.float()).norm() < .02 * target.float().norm()
        assert torch.equal(pool[::5], initial[::5]) and (guards == 17).all().item()
        metadata.checkpoint = None
        pool.copy_(initial)
        assert torch.equal(forward(), actual)
        assert torch.equal(pool[index([2, 4])], initial[index([2, 4])])
        assert len(fallback_calls) == 1
        with monkeypatch.context() as patch:
            patch.setattr(gdn_ck, "requested_prefill_backend", lambda: "triton")
            forward()
        assert len(fallback_calls) == 2
        with monkeypatch.context() as patch:
            patch.setattr(gdn_ck, "requested_prefill_backend", lambda: "hcu-aiter")
            forward()
        assert len(fallback_calls) == 3
        with monkeypatch.context() as patch:
            patch.setenv("VLLM_HCU_GDN_CK_PREFILL", "0")
            forward()
        assert len(fallback_calls) == 4
        # A failed launch may already have mutated the live state. Never retry.
        def failed_slot(*args, **kwargs):
            raise RuntimeError("slot launch failed")

        with monkeypatch.context() as patch:
            patch.setattr(gdn_ck, "prebuilt", lambda *args: failed_slot)
            with pytest.raises(RuntimeError, match="slot launch failed"):
                forward()
        assert len(fallback_calls) == 4


@pytest.mark.hcu
@pytest.mark.skipif(os.getenv("VLLM033_CK_LARGE_TEST") != "1", reason="needs gfx936 and >10 GiB free")
def test_graph_replay_changes_slots_in_large_shared_pool():
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices, prepare_chunk_offsets

    torch.manual_seed(12)
    def index(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")
    def meta(lengths, live):
        seq = index([0, lengths[0], sum(lengths)])
        return SimpleNamespace(prefill_query_start_loc=seq, prefill_state_indices=index(live),
                               prefill_has_initial_state=torch.tensor([True, False], device="cuda"),
                               chunk_indices=prepare_chunk_indices(seq, 64), chunk_offsets=prepare_chunk_offsets(seq, 64))
    def part(data, lengths, prefix):
        return [torch.cat([row[:, :cut] if prefix else row[:, cut:] for row, cut in
                           zip(tensor.split(384, dim=1), lengths)], dim=1) for tensor in data]
    pool = torch.empty_strided((9, 32, 128, 128), (2**28 + 3, 16384, 128, 1), device="cuda")
    pool.normal_(0, .1)
    initial = pool.clone()
    live, destinations = [7, 1], [8, 4]
    cuts = [128, 192]
    metadata = meta([384, 384], [3, 5])
    cp = SimpleNamespace(checkpoint_offsets=index(cuts), state_indices=index([6, 2]))
    q, k, v = (torch.randn(1, 768, heads, 128, device="cuda", dtype=torch.bfloat16) * .05 for heads in (16, 16, 32))
    g = -torch.rand(1, 768, 32, device="cuda") * .08
    data = q, k, v, g, torch.rand_like(g)
    assert gdn_ck.run(metadata, pool, *data, cp) is not None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = gdn_ck.run(metadata, pool, *data, cp)
    pool.copy_(initial)
    prefix_meta = meta(cuts, live)
    assert gdn_ck.run(prefix_meta, pool, *part(data, cuts, True)) is not None
    expected = pool[live].clone()
    pool.copy_(initial)
    metadata.prefill_state_indices.copy_(index(live))
    cp.state_indices.copy_(index(destinations))
    graph.replay()
    assert torch.equal(pool[destinations], expected)
    assert not torch.equal(expected, expected.bfloat16().float())
    assert torch.equal(pool[[0, 2, 3, 5, 6]], initial[[0, 2, 3, 5, 6]])
    final = pool[live].clone()
    pool[live] = pool[destinations]
    suffix = meta([384-cut for cut in cuts], live)
    suffix.prefill_has_initial_state.fill_(True)
    resumed = gdn_ck.run(suffix, pool, *part(data, cuts, False))
    assert torch.equal(resumed, part([output], cuts, False)[0])
    assert torch.equal(pool[live], final)
