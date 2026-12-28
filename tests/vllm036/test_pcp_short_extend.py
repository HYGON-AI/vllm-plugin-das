import inspect
from types import SimpleNamespace

import pytest
import torch
from hcu_adapter.kernels import pcp_fork
from vllm import distributed


def _short_extend_layer(monkeypatch, count, route, calls):
    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

    cls = pcp_fork.build_classes()["attention"]
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.swa_cache_layer = SimpleNamespace(prefix="swa", kv_cache=torch.zeros(1, 64, 584, dtype=torch.uint8))
    layer.rotary_emb = SimpleNamespace(is_neox_style=False, cos_sin_cache=torch.ones(count, 64))
    layer.use_pcp = True
    layer.kv_mxfp8 = False
    layer.kv_cache_torch_dtype = torch.uint8
    layer.n_local_heads = layer.padded_heads = 64
    layer.rope_head_dim = 64
    layer._initialize_q_rope = None
    layer._pcp_short_extends_are_prefill = lambda _: route not in ("no_plan", "replay")
    monkeypatch.setattr(cls, "accepts_unnormed_unroped_query", property(lambda instance: False))
    monkeypatch.setattr(DeepseekV41ROCMAiterMLAAttention, "_fused_qnorm_rope_kv_insert",
                        lambda *args: calls.append("native"))
    monkeypatch.setattr(distributed, "get_pcp_group", lambda: SimpleNamespace(
        all_gather=lambda tensor, dim: calls.append("gather") or tensor))
    monkeypatch.setattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert",
                        lambda *args: calls.append("insert"), raising=False)

    return layer


@pytest.mark.parametrize("route", [
    "mixed", "no_provider", "true_decode", "no_plan", "boundary", "padding",
    "unsupported", "replay", "plain", "too_many_rows", "bad_extent",
])
def test_short_extend(monkeypatch, route):
    count = 256 if route == "boundary" else 257
    query = torch.zeros(count, 64, 512, dtype=torch.bfloat16)
    latent = torch.zeros(count, 512, dtype=query.dtype)
    positions = torch.arange(count)
    calls = []
    layer = _short_extend_layer(monkeypatch, count, route, calls)

    def prepare(*args):
        return None if route == "unsupported" else lambda: calls.append("plain")

    def mixed(tensor, pos, table):
        assert tensor is query and pos is positions and table is layer.rotary_emb.cos_sin_cache
        calls.append("mixed")

    if route != "no_provider":
        prepare.short_extend = mixed
    layer._prepare_q_rope = prepare
    layer._packed_query = lambda tensor, *args: calls.append(tensor.shape[0]) or tensor
    prefill = {"true_decode": 0, "plain": count, "padding": 247,
               "bad_extent": count}.get(route, count - 6)
    decode = 0 if route == "plain" else 6
    swa = SimpleNamespace(num_prefill_tokens=prefill, num_decode_tokens=decode,
                          cache_slot_mapping=positions, cache_positions=positions, block_size=64)
    if route == "too_many_rows":
        query = query[:1].expand(32769, -1, -1)
        latent = latent[:1].expand(32769, -1)
        positions = torch.arange(32769)
    if route == "padding":
        positions[prefill + decode:] = -1
    result = layer._fused_qnorm_rope_kv_insert(query, latent, positions, {"swa": swa})
    if route in ("true_decode", "no_plan", "replay", "boundary", "unsupported"):
        assert calls == ["native"]
        return
    assert result is query
    assert calls[:2] == ["gather", "insert"]
    supports_short_extend = "short_extend" in inspect.getsource(type(layer)._fused_qnorm_rope_kv_insert)
    if route in ("no_provider", "bad_extent", "too_many_rows", "padding") or not supports_short_extend:
        assert calls[2:] == [256] * (query.shape[0] // 256) + [1]
    else:
        assert calls[2:] == ["plain" if route == "plain" else "mixed"]
    assert (swa.num_prefill_tokens, swa.num_decode_tokens) == (prefill, decode)


def _fake_cuda_cos_sin(rows=4):
    class FakeCudaTable:
        def __init__(self):
            self.device = torch.device("cuda:0")
            self.dtype = torch.float32
            self.ndim = 2
            self.shape = (rows, 64)
            self.is_cuda = True
            self._backing = torch.ones((rows, 64), dtype=torch.float32)

        def is_contiguous(self):
            return True

        def clone(self, **kwargs):
            return self._backing.clone(**kwargs)

    return FakeCudaTable()


@pytest.mark.parametrize("master", [None, "0", "1", " off "])
@pytest.mark.parametrize("exact", [None, "0", "1"])
@torch.inference_mode()
def test_short_extend_switches_preserve_tiled_pcp(monkeypatch, master, exact):
    from unittest.mock import Mock
    from hcu_vllm_das import pcp_q_rope

    if master is None:
        monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    else:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    if exact is None:
        monkeypatch.delenv("AX_TRA160_EXACT_ROPE", raising=False)
    else:
        monkeypatch.setenv("AX_TRA160_EXACT_ROPE", exact)
    enabled = exact != "0" and master in (None, "1")
    probe = Mock(return_value=True)
    monkeypatch.setattr(pcp_q_rope, "_supports_table", lambda _: True)
    monkeypatch.setattr(pcp_q_rope, "load_operator", lambda: lambda *args: None)
    monkeypatch.setattr(pcp_q_rope, "_qualify_short_extend", probe)

    calls = []
    layer = _short_extend_layer(monkeypatch, 257, "mixed", calls)
    table = layer.rotary_emb.cos_sin_cache = _fake_cuda_cos_sin(257)
    positions = torch.arange(257)
    query = torch.zeros(257, 64, 512, dtype=torch.bfloat16)
    kv = positions[:, None].expand(-1, 512).to(query.dtype).contiguous()
    inserted = torch.empty_like(kv)
    swa = SimpleNamespace(num_prefill_tokens=251, num_decode_tokens=6,
                          cache_slot_mapping=positions, cache_positions=positions, block_size=64)

    def insert(gathered, *args):
        calls.append("insert")
        inserted.copy_(gathered)

    def rotate(q, pos):
        # Use identical row markers for both simulated kernels, including the tail.
        q[..., -64:].copy_(pos[:, None, None])
        return q

    def tile(q, latent, pos, meta):
        calls.append(len(q))
        return rotate(q, pos)

    packed = Mock(side_effect=lambda q, pos, cache: rotate(q, pos))
    monkeypatch.setattr(pcp_q_rope, "_packed_forward", packed)
    monkeypatch.setattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert", insert)
    layer._packed_query = tile
    try:
        prepare = layer._prepare_q_rope = pcp_q_rope.initialize(table)
        assert prepare is not None and hasattr(prepare, "short_extend") == enabled
        assert probe.call_count == int(enabled)
        result = layer._fused_qnorm_rope_kv_insert(query, kv, positions, {"swa": swa})
        supported = "short_extend" in inspect.getsource(type(layer)._fused_qnorm_rope_kv_insert)
        assert packed.call_count == int(enabled and supported)
        assert calls == ["gather", "insert"] + ([] if enabled and supported else [256, 1])
        assert torch.equal(inserted, kv)
        assert torch.equal(result[..., -64:], positions[:, None, None].expand(-1, 64, 64))
        assert not torch.count_nonzero(result[..., :-64])
        if enabled:
            monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
            assert not hasattr(pcp_q_rope.initialize(table), "short_extend")
            assert probe.call_count == 1
    finally:
        pcp_q_rope.initialize.cache_clear()


def test_pcp_q_rope_initialize_degrades_on_recoverable_probe_error(monkeypatch, caplog):
    from contextlib import nullcontext
    from hcu_vllm_das import pcp_q_rope

    pcp_q_rope.initialize.cache_clear()
    pcp_q_rope._matches_packed_forward.cache_clear()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("AX_TRA160_EXACT_ROPE", "1")
    monkeypatch.setattr(pcp_q_rope, "_supports_table", lambda cache: True)
    monkeypatch.setattr(pcp_q_rope, "load_operator", lambda: lambda *a, **kw: None)
    monkeypatch.setattr(pcp_q_rope, "_probe_device", lambda dev: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    probes = {"count": 0}

    def broken_insert(*args, **kwargs):
        probes["count"] += 1
        raise RuntimeError("triton JIT kernel failed")

    monkeypatch.setattr(
        torch.ops._C,
        "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
        broken_insert,
        raising=False,
    )
    cos_sin_a = _fake_cuda_cos_sin()
    cos_sin_b = _fake_cuda_cos_sin()
    try:
        with caplog.at_level("WARNING"):
            prep_a = pcp_q_rope.initialize(cos_sin_a)
            prep_b = pcp_q_rope.initialize(cos_sin_b)
        assert prep_a is not None and prep_b is not None
        assert getattr(prep_a, "short_extend", None) is None
        assert getattr(prep_b, "short_extend", None) is None
        assert probes["count"] == 1
        assert "Disabling PCP short-extend Q RoPE" in caplog.text
    finally:
        pcp_q_rope.initialize.cache_clear()
        pcp_q_rope._matches_packed_forward.cache_clear()


def test_rope_probe_without_optional_triton_error(monkeypatch):
    import importlib.util
    import sys
    from hcu_vllm_das import pcp_q_rope

    # Load a separate copy so the simulated old Triton cannot leak into later tests.
    spec = importlib.util.spec_from_file_location(pcp_q_rope.__name__, pcp_q_rope.__file__)
    probe = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as isolated:
        isolated.setitem(sys.modules, "triton.errors", None)
        spec.loader.exec_module(probe)

    for exc in (RuntimeError("optional kernel unavailable"), torch.OutOfMemoryError("OOM")):
        def fail(*args, error=exc, **kwargs):
            raise error

        probe._matches_packed_forward.cache_clear()
        monkeypatch.setattr(torch, "zeros", fail)
        if isinstance(exc, torch.OutOfMemoryError):
            with pytest.raises(torch.OutOfMemoryError) as caught:
                probe._matches_packed_forward("cpu")
            assert caught.value is exc
        else:
            assert probe._matches_packed_forward("cpu") is False


def test_pcp_q_rope_initialize_skips_capture_without_poisoning_and_propagates_oom(monkeypatch):
    from contextlib import nullcontext
    from hcu_vllm_das import pcp_q_rope

    pcp_q_rope.initialize.cache_clear()
    pcp_q_rope._matches_packed_forward.cache_clear()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("AX_TRA160_EXACT_ROPE", "1")
    monkeypatch.setattr(pcp_q_rope, "_supports_table", lambda cache: True)
    monkeypatch.setattr(pcp_q_rope, "load_operator", lambda: lambda *a, **kw: None)
    monkeypatch.setattr(pcp_q_rope, "_probe_device", lambda dev: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())

    state = {"capturing": True, "mode": "match", "probes": 0}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state["capturing"])

    def fake_insert(query, *args, **kwargs):
        state["probes"] += 1
        if state["mode"] == "oom":
            raise torch.OutOfMemoryError("HIP out of memory")
        return query.clone()

    def fake_packed(query, positions, table):
        return None

    monkeypatch.setattr(
        torch.ops._C,
        "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
        fake_insert,
        raising=False,
    )
    monkeypatch.setattr(pcp_q_rope, "_packed_forward", fake_packed)
    try:
        table = _fake_cuda_cos_sin()
        during_capture = pcp_q_rope.initialize(table)
        assert during_capture is not None
        assert getattr(during_capture, "short_extend", None) is None
        assert state["probes"] == 0

        state["capturing"] = False
        eager = pcp_q_rope.initialize(table)
        assert eager is not None
        assert getattr(eager, "short_extend", None) is fake_packed
        assert pcp_q_rope.initialize(table) is eager
        assert state["probes"] == 1

        state["capturing"] = True
        assert not hasattr(pcp_q_rope.initialize(table), "short_extend")
        assert state["probes"] == 1
        state["capturing"] = False

        pcp_q_rope._matches_packed_forward.cache_clear()
        state["mode"] = "oom"
        with pytest.raises(torch.OutOfMemoryError, match="out of memory"):
            pcp_q_rope.initialize(_fake_cuda_cos_sin())
    finally:
        pcp_q_rope.initialize.cache_clear()
        pcp_q_rope._matches_packed_forward.cache_clear()


@pytest.mark.hcu
@pytest.mark.gfx938
@pytest.mark.parametrize("rows", [257, 511, 512, 513, 4095, 4096, 4097, 4102, 4128, 32767, 32768])
@torch.inference_mode()
def test_short_extend_gfx938_bitwise_against_native_tiles(rows):
    from hcu_vllm_das import pcp_q_rope

    if not torch.cuda.is_available() or not pcp_q_rope._supported_device(torch.device("cuda")):
        pytest.skip("requires gfx938 and the packed native operator")
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(172)
    angles = torch.rand((524288, 32), device=device, generator=generator) * 6.28
    table = torch.cat((angles.cos(), angles.sin()), dim=1)
    del angles
    positions = torch.arange(rows, device=device, dtype=torch.long) + 524288 - rows
    positions[::7] = 32767
    positions[:5] = torch.tensor([0, 32767, 32768, 524287, 32767], device=device)
    table[0, :32] = table[0, 32:] = 0.70710677
    original_table = table.clone()
    cache = torch.empty((1, 64 * 584), device=device, dtype=torch.uint8)
    query = torch.empty((rows, 64, 512), device=device, dtype=torch.bfloat16)

    def original_tile(start):
        generator.manual_seed(172 + start)
        tile = torch.randn((min(256, rows - start), 64, 512), dtype=query.dtype,
                           device=device, generator=generator)
        if start == 0:
            tile[0, :, 448::2] = 1.0
            tile[0, :, 449::2] = 1.0
        return tile

    for start in range(0, rows, 256):
        query[start:start + 256].copy_(original_tile(start))
    pcp_q_rope._packed_forward(query, positions, table)
    # Regenerate a single input tile instead of keeping a second 2 GiB query.
    for start in range(0, rows, 256):
        original = original_tile(start)
        kv = original[:, 0].contiguous().clone()
        expected = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            original, kv, cache, positions[:0], positions[start:start + 256],
            table, 64, 1e-6, 64, False, False, True, False)
        actual = query[start:start + 256]
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), start
        assert torch.equal(actual[..., :448].view(torch.int16), original[..., :448].view(torch.int16))
        assert torch.equal(kv.view(torch.int16), original[:, 0].view(torch.int16))
    assert torch.equal(table.view(torch.int32), original_table.view(torch.int32))
