# SPDX-License-Identifier: Apache-2.0
"""D576 sparse attention with discontiguous pages and an empty attention bank."""
from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = pytest.mark.hcu


@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "fp8_ds_mla"])
def test_platform_auto_and_explicit_sparse_mla_agree(dtype):
    """Verify real platform dispatch before allocating model weights."""
    from vllm.plugins import load_general_plugins
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from hcu_adapter.bridges import vllm_sparse_flashmla as provider

    load_general_plugins()
    provider.require_available()
    selector = AttentionSelectorConfig(
        head_size=576, dtype=torch.bfloat16, kv_cache_dtype=dtype,
        block_size=64, use_mla=True, use_sparse=True,
    )
    for requested in (None, AttentionBackendEnum.FLASHMLA_SPARSE):
        actual = current_platform.get_attn_backend_cls(requested, selector, 64)
        assert actual == provider.BACKEND


def cache_format(use_fp8):
    if not use_fp8:
        return "auto", torch.bfloat16
    from hcu_adapter.bridges.vllm_capabilities import FP8_KV_DTYPE

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    fmt = FP8_KV_DTYPE[arch]
    return fmt, {"fp8_e4m3": torch.float8_e4m3fn, "fp8_e5m2": torch.float8_e5m2}[fmt]


@pytest.mark.parametrize("width", [128, 2048])
@pytest.mark.parametrize("use_fp8", [False, True])
def test_local_sparse_queries_and_lse(width, use_fp8):
    from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
    from vllm.platforms import current_platform
    from hcu_vllm_das.models.glm_loop.hcu.local_sparse import local_attention

    torch.manual_seed(36)
    q = torch.randn(3, 64, 576, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(6, 64, 576, device="cuda", dtype=torch.bfloat16)[::2]
    scale = torch.tensor(0.5 if use_fp8 else 1., device="cuda")
    fmt, dtype = cache_format(use_fp8)
    if use_fp8:
        q = q.to(current_platform.fp8_dtype())
        cache = cache.to(dtype)
    layer = NS(_k_scale=scale, _q_scale=scale, impl=NS(scale=0.06), kv_cache_dtype=fmt)

    def indices(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)

    metadata = NS(block_size=64, block_table=indices([[2, 0], [1, 2]]),
                  req_id_per_token=indices([0, 1, 0]))
    ids = torch.full((3, width), -1, device="cuda", dtype=torch.int32)
    ids[:2, :3] = indices([[0, 63, 64], [2, 64, 65]])
    out, lse = local_attention(flash_mla_sparse_fwd, q, cache, ids, metadata, layer, layer)
    values = cache.float().flatten(0, 1)[indices([[128, 191, 0], [66, 128, 129]])] * scale
    logits = (q[:2].float() * scale) @ values.transpose(-1, -2) * 0.06
    expected = logits.softmax(-1) @ values[:, :, :512]
    torch.testing.assert_close(out[:2].float(), expected, atol=0.03, rtol=0.01)
    torch.testing.assert_close(lse[:2], logits.logsumexp(-1), atol=1e-4, rtol=1e-4)
    assert not out[2].count_nonzero() and torch.isneginf(lse[2]).all()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        local_attention(flash_mla_sparse_fwd, q, cache, ids, metadata, layer, layer)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        replay_out, replay_lse = local_attention(
            flash_mla_sparse_fwd, q, cache, ids, metadata, layer, layer,
        )
    ids[0, :3] = indices([4, 5, 6])
    graph.replay()
    eager_out, eager_lse = local_attention(
        flash_mla_sparse_fwd, q, cache, ids, metadata, layer, layer,
    )
    assert not torch.equal(out[0], eager_out[0])
    torch.testing.assert_close(replay_out, eager_out)
    torch.testing.assert_close(replay_lse, eager_lse)


@pytest.mark.parametrize("mode", [
    "bf16", "per_tensor", "fp8_ds_mla", "packed_prefix", "packed_window",
])
def test_later_cycle_two_banks_changed_graph(monkeypatch, mode):
    """Check the actual local prefix/window merge against one FP32 softmax."""
    from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
    from vllm.platforms import current_platform
    from hcu_vllm_das.models.glm_loop.hcu import attention

    torch.manual_seed(54)
    cls = attention.GlmLoopHCULaterCycleAttention
    packed = mode in ("fp8_ds_mla", "packed_window")
    packed_prefix = mode in ("fp8_ds_mla", "packed_prefix")
    use_fp8 = mode == "per_tensor"
    fmt, dtype = cache_format(use_fp8)
    torch.manual_seed(54)

    def data(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16).to(dtype)

    def ints(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    # Include the 224/448 image prompt lengths and a window crossing two pages.
    lengths = ints([92, 284, 130])
    table = ints([[3, 0, 1, 2, 4], [2, 4, 3, 1, 0], [4, 1, 0, 3, 2]])
    meta = NS(num_actual_tokens=3, block_size=64, block_table=table,
              req_id_per_token=ints([0, 1, 2]), query_start_loc=ints([0, 1, 2, 3]),
              seq_lens=lengths)
    src_meta = NS(**{**vars(meta), "block_table": table.flip(1)})
    prefix = data(10, 64, 576)[::2]
    window = data(15, 64, 576)[::3]
    q = torch.randn(3, 64, 576, device="cuda", dtype=torch.bfloat16)
    if use_fp8:
        q = q.to(current_platform.fp8_dtype())
    topk = torch.full((3, 2048), -1, dtype=torch.int32, device="cuda")
    topk[:, :3] = ints([[0, 1, 91], [0, 128, 283], [1, 64, 129]])
    src = NS(_k_scale=torch.tensor(0.5 if use_fp8 else 1., device="cuda"), kv_cache_dtype=fmt)
    raw_prefix = prefix.view(torch.uint8) if use_fp8 else prefix
    raw_window = window
    impl = NS(scale=0.06)
    if packed or packed_prefix:
        from hcu_adapter.bridges.vllm_sparse_flashmla import require_available
        from vllm.plugins import load_general_plugins
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        # Rebuilding the class would overwrite the registered provider in
        # this process and invalidate the next layer's ownership check.
        load_general_plugins()
        require_available()
        backend = AttentionBackendEnum.FLASHMLA_SPARSE.get_class().get_impl_cls()
        impl = object.__new__(backend)
        impl.kv_cache_dtype = "fp8_ds_mla"
        impl.softmax_scale = impl.scale = 0.06
        impl.sinks = None
        impl.fp8_decode_padded_heads = 64

        def pack(bank, stride):
            x = bank[..., :512].to(torch.float8_e4m3fn)
            s = torch.rand((*x.shape[:2], 4), device=x.device) + 0.5
            rope = bank[..., 512:].contiguous()
            storage = torch.empty((5 * stride, 64, 656), device=x.device,
                                  dtype=torch.uint8)[::stride]
            storage.copy_(torch.cat([t.view(torch.uint8) for t in (x, s, rope)], -1))
            return storage, torch.cat([x.float() * s.repeat_interleave(128, -1),
                                       rope.float()], -1)

        if packed_prefix:
            src.kv_cache_dtype = "fp8_ds_mla"
            src.impl = impl
            raw_prefix, prefix = pack(prefix, 2)
        if packed:
            fmt = "fp8_ds_mla"
            raw_window, window = pack(window, 3)
        else:
            impl = NS(scale=0.06)
    monkeypatch.setattr(attention, "get_attention_context",
                        lambda name: (src_meta, src, raw_prefix, None))
    layer = NS(impl=impl, loop_source_layer_name="prefix", _packed_sparse=packed,
               kv_cache_dtype=fmt,
               topk_indices_buffer=topk, kv_cache=raw_window, loop_step_cache=None,
               loop_window_offsets=ints(list(range(0, -128, -1))),
               _k_scale=torch.tensor(1.5 if use_fp8 else 1., device="cuda"),
               _q_scale=torch.tensor(0.75 if use_fp8 else 1., device="cuda"),
               _local_sparse=None if packed and packed_prefix else flash_mla_sparse_fwd,
               _build_q_for_attn=lambda nope, packed, count: packed[:count],
               _compute_uv_out=lambda merged, out, count: out.copy_(merged),
               _sequence_positions=cls._sequence_positions)
    layer._window_indices = lambda pos: cls._window_indices(layer, pos)
    layer._step_window_indices = lambda m: cls._step_window_indices(layer, m)

    def run():
        out = torch.empty(3, 64, 512, device="cuda", dtype=torch.bfloat16)
        cls._attend_mqa(layer, None, q, meta, out)
        return out

    def reference():
        outputs = []
        for i, length in enumerate(lengths.tolist()):
            ids = topk[i, :3].long()
            win = torch.arange(max(0, length - 128), length, device="cuda")
            a = prefix.float()[src_meta.block_table[i, ids // 64], ids % 64]
            b = window.float()[table[i, win // 64], win % 64]
            values = torch.cat([a * src._k_scale, b * layer._k_scale])
            logits = (q[i].float() * layer._q_scale) @ values.T * layer.impl.scale
            outputs.append(logits.softmax(-1) @ values[:, :512])
        return torch.stack(outputs)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        initial = run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(initial.float(), reference(), atol=0.03, rtol=0.01)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        replay = run()
    lengths.copy_(ints([130, 284, 256]))
    topk[:, 0] = ints([121, 257, 171])
    table.copy_(table.roll(1, dims=1))
    graph.replay()
    assert not torch.equal(initial, replay)
    torch.testing.assert_close(replay.float(), reference(), atol=0.03, rtol=0.01)
    torch.testing.assert_close(replay, run())


@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_fused_mla_cache_bytes_and_first_cycle(monkeypatch, scale, record_property):
    """Exercise Core norm/RoPE and query packing with the local HCU cache."""
    from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
    from vllm.platforms import current_platform
    from hcu_vllm_das.models.glm_loop.hcu import attention

    fmt, dtype = cache_format(True)
    record_property("kv_cache_dtype", fmt)
    record_property("query_dtype", str(current_platform.fp8_dtype()))
    cls = attention.GlmLoopHCUAttention

    def ones(*shape):
        return torch.ones(*shape, device="cuda", dtype=torch.bfloat16)

    raw = torch.zeros((4, 64, 576), device="cuda", dtype=torch.uint8)
    # The slot buffer can have unused capacity after the current batch.
    slots = torch.tensor([65, -1, 7], device="cuda")
    positions = torch.arange(2, device="cuda")
    rope = ones(2, 64)
    rope[:, :32] = 0  # 90 degree rotation.
    qc, kv, pe = ones(2, 1024), ones(2, 512), ones(2, 64)
    pe[:, 1::2] = 2
    weight = ones(512)
    # A round trip through E4M3 would overflow the first E5M2 value.
    weight[0] = 1024 if fmt == "fp8_e5m2" else 16
    ql = ones(2, 64, 512) * 0.125
    qp = ones(2, 64, 64) * 0.125
    out = torch.empty_like(ql[:1])
    topk = torch.full((2, 128), -1, device="cuda", dtype=torch.int32)
    topk[0, 0] = 1
    meta = NS(num_actual_tokens=1, block_size=64,
              block_table=torch.ones((1, 1), device="cuda", dtype=torch.int32),
              req_id_per_token=torch.zeros(1, device="cuda", dtype=torch.int32))
    ctx = NS(attn_metadata=meta, slot_mapping={"test": slots})
    monkeypatch.setattr(attention, "get_forward_context", lambda: ctx)
    layer = NS(layer_name="test", indexer=None, topk_indices_buffer=topk, _packed_sparse=False,
               _flash_sparse=False,
               kv_cache=raw[::2], kv_cache_dtype=fmt, impl=NS(scale=0.06),
               _local_sparse=flash_mla_sparse_fwd, _index_rope_interleave=True,
               _fp8_kv=True, _fp8_kv_needs_view=True, _k_scale_float=scale,
               _k_scale=torch.tensor(scale, device="cuda"), _q_scale=torch.ones(1, device="cuda"),
               q_a_layernorm=NS(weight=ones(1024), variance_epsilon=1e-6),
               kv_a_layernorm=NS(weight=weight, variance_epsilon=1e-6),
               _get_rope_inputs=lambda pos: (pos, rope, rope),
               _compute_ql_nope=lambda q: (ql, qp),
               _compute_uv_out=lambda result, dst, count: dst.copy_(result))
    layer._build_q_for_attn = cls._build_q_for_attn.__get__(layer)
    layer._attend_mqa = cls._attend_mqa.__get__(layer)

    def run():
        cls._fused_attention(layer, positions, qc, kv, pe, None, None, out)

    def check(page, row):
        expected = torch.zeros_like(raw)
        rotated = torch.stack((-pe[0, 1::2], pe[0, ::2]), dim=-1).flatten()
        values = torch.cat((weight, rotated))
        expected[page, row] = (values / scale).to(dtype).view(torch.uint8)
        assert torch.equal(raw, expected)
        torch.testing.assert_close(out, weight.expand_as(out))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    check(2, 1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    raw.zero_()
    slots[0] = 5
    meta.block_table.zero_()
    topk[0, 0] = 5
    weight.neg_()
    pe.mul_(2)
    graph.replay()
    check(0, 5)


@pytest.mark.parametrize("family", ["glm_loop_text", "glm_loop_mtp"])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("dtype", ["fp8_ds_mla", "auto", "bfloat16"])
def test_glm_loop_v32_constructor_and_layer_override(monkeypatch, family, explicit, dtype):
    """Exercise the real platform constructor, Core skip logic and Plugin checks."""
    import vllm.config
    from vllm.model_executor.layers.attention import mla_attention as mla
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.plugins import load_general_plugins
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.kv_cache_interface import is_quantized_kv_cache

    load_general_plugins()
    from hcu_vllm_das.models.glm_loop.hcu.attention import GlmLoopHCUAttention

    requested = AttentionBackendEnum.FLASHMLA_SPARSE if explicit else None
    text = NS(model_type=family, kv_lora_rank=512, qk_rope_head_dim=64,
              indexer_types=["full", "shared"], num_hidden_layers=2, rope_parameters={})
    cfg = NS(
        model_config=NS(hf_text_config=text, rswa_window=None),
        attention_config=NS(backend=requested, hisparse_config=None,
                            use_non_causal=False, backend_per_kind={}),
        cache_config=NS(cache_dtype=dtype, kv_cache_dtype_skip_layers=["0"],
                        block_size=64, user_specified_block_size=True),
        parallel_config=NS(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        speculative_config=None, kv_transfer_config=None,
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: cfg)

    class Selected(Exception):
        pass

    def stop_before_allocation(*args, **kwargs):
        raise Selected

    def without_weights(self, config, hf, prefix, topk, *, attn_backend, **kwargs):
        # Core resolves the layer index, runs the selector and canonicalizes
        # dtype before allocating quantization state. Skip only the latter.
        with pytest.raises(Selected):
            mla.MLAAttention.__init__(
                self, num_heads=64, scale=0.06, qk_nope_head_dim=128,
                qk_rope_head_dim=64, v_head_dim=128, q_lora_rank=1536,
                kv_lora_rank=512, kv_b_proj=None, cache_config=config.cache_config,
                prefix=prefix, attn_backend=attn_backend, use_sparse=True,
            )
        self.impl = object.__new__(self.attn_backend.get_impl_cls())
        self._fp8_query = (is_quantized_kv_cache(self.kv_cache_dtype)
                           and self.impl.supports_quant_query_input)

    monkeypatch.setattr(mla, "_init_kv_cache_quant", stop_before_allocation)
    monkeypatch.setattr(DeepseekV32Attention, "__init__", without_weights)
    expected = AttentionBackendEnum.FLASHMLA_SPARSE.get_class()
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        for i, effective in enumerate(("auto", dtype)):
            layer = GlmLoopHCUAttention(vllm_config=cfg, config=text,
                                        prefix=f"model.layers.{i}.self_attn")
            assert layer.attn_backend is expected
            assert layer.attn_backend.get_builder_cls() is expected.get_builder_cls()
            assert layer.kv_cache_dtype == effective
            assert layer._packed_sparse == (effective == "fp8_ds_mla")
            assert not layer._fp8_kv and not layer._fp8_kv_needs_view
    finally:
        torch.set_default_dtype(previous)
    assert cfg.attention_config.backend is requested
    assert cfg.cache_config.cache_dtype == dtype
