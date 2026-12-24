# SPDX-License-Identifier: Apache-2.0
"""Provider wiring for Core's model-owned Qwen4Exp sparse attention."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def test_stable_prefix_scope_and_fake(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hcu_vllm_das import qwen4_stable_prefix as stable

    config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True, cache_dtype="fp8_e5m2"),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(
            model_type="qwen4_exp_text", hidden_size=2048, num_attention_heads=16,
            num_key_value_heads=2, num_experts=256,
        )),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    device = SimpleNamespace(gcnArchName="gfx936:sramecc+")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: device)
    monkeypatch.delenv("VLLM_HCU_QWEN4_STABLE_PREFIX", raising=False)
    assert not stable.eligible(config)
    monkeypatch.setenv("VLLM_HCU_QWEN4_STABLE_PREFIX", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not stable.eligible(config)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert stable.eligible(config)
    for owner, key, value in (
        (device, "gcnArchName", "gfx938"),
        (config.parallel_config, "tensor_parallel_size", 2),
        (config.cache_config, "enable_prefix_caching", False),
        (config.model_config.hf_text_config, "num_attention_heads", 8),
        (config.model_config.hf_text_config, "model_type", "other"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, key, value)
            assert not stable.eligible(config)
    with FakeTensorMode():
        weight = torch.empty(128, 64, dtype=torch.bfloat16)
        for rows in (0, 4, 64):
            x = torch.empty(rows, 64, dtype=torch.bfloat16)
            out = stable.stable_proj(x, weight, None)
            assert out.shape == (rows, 128) and out.dtype == x.dtype


def test_qsa_legacy_selector_preserves_abi():
    from hcu_vllm_das.attention import qwen4_qsa as provider

    cache = SimpleNamespace(cache_dtype="fp8_e5m2", enable_prefix_caching=True)

    def legacy(*, out):
        return out

    with pytest.warns(RuntimeWarning, match="deterministic QSA"):
        assert provider._prefix_selector(legacy, cache) is legacy
    cache.enable_prefix_caching = False
    assert provider._prefix_selector(legacy, cache) is legacy


@pytest.mark.parametrize("wrapper,native", [(True, True), (True, False), (False, True), (True, None)])
def test_flash_prepare_needs_both_entry_points(monkeypatch, wrapper, native):
    from hcu_vllm_das.attention import qwen4_qsa as provider

    def prepare(*, use_logical_rope_positions, rope_valid):
        pytest.fail("loading a provider must not launch it")

    modules = {
        "flash_attn": SimpleNamespace(qsa_prepare_fp8_func=prepare if wrapper else None),
        "flash_attn.flash_attn_interface": SimpleNamespace(
            # Mock fabricates a callable on arbitrary attribute access.
            flash_attn_cuda=Mock() if native is None else SimpleNamespace(
                qsa_prepare_fp8=Mock() if native else None
            )
        ),
    }
    monkeypatch.delenv("VLLM_HCU_QSA_FUSED_PREPARE", raising=False)
    monkeypatch.delenv("VLLM_HCU_QSA_PREPARE_DIR", raising=False)
    monkeypatch.setattr(provider, "import_module", modules.__getitem__)
    load = provider._load_e5m2_fused_prepare.__wrapped__
    assert load() is (prepare if wrapper and native else None)
    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_PREPARE", "flash_attn")
    assert load() is (prepare if wrapper and native else None)
    if wrapper and native:
        modules["flash_attn"].qsa_prepare_fp8_func = lambda: None
        with pytest.raises(RuntimeError, match="rope_valid"):
            load()
    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_PREPARE", "0")
    assert load() is None


def test_qsa_explicit_prepare_dir(monkeypatch, tmp_path):
    import sys
    from hcu_vllm_das.attention import qwen4_qsa as provider

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("VLLM_HCU_QSA_PREPARE_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_PREPARE", "1")
    legacy = SimpleNamespace(qsa_prepare_fp8_e5m2=Mock())
    monkeypatch.setitem(sys.modules, "qsa_prepare_fp8_e5m2", legacy)
    assert provider._load_e5m2_fused_prepare.__wrapped__() is legacy.qsa_prepare_fp8_e5m2


def test_qsa_logical_positions_require_text_history():
    from hcu_vllm_das.attention import qwen4_qsa as provider

    mm = SimpleNamespace(language_model_only=False)
    model = SimpleNamespace(is_multimodal_model=True, multimodal_config=mm)
    assert not provider._text_only(model)
    assert not provider._text_only(SimpleNamespace())
    draft = SimpleNamespace(is_multimodal_model=False)
    assert provider._text_only(draft)
    spec = SimpleNamespace(target_model_config=model, draft_model_config=draft)
    assert not provider._text_only(draft, spec)
    assert not provider._text_only(model, spec)
    mm.language_model_only = True
    assert provider._text_only(model)
    logical = torch.tensor([34, 35, -1], dtype=torch.int32)
    positions = torch.tensor([34, 35, 0])
    slots = torch.tensor([4, 5, -1])
    for pos in (positions, positions.expand(3, -1)):
        assert torch.equal(provider._text_rope_positions(pos, logical, slots), positions)
    with pytest.raises(RuntimeError, match="zero-based"):
        provider._text_rope_positions(positions + 1, logical, slots)
    axes = positions.repeat(3, 1)
    axes[1, 0] += 1
    with pytest.raises(RuntimeError, match="zero-based"):
        provider._text_rope_positions(axes, logical, slots)


@pytest.mark.parametrize("block", [-1, 0, 2])
def test_unfused_qsa_requires_history_only_for_split_groups(block):
    from hcu_vllm_das.attention import qwen4_qsa as provider

    raw = SimpleNamespace(
        block_table=torch.tensor([[block], [0]]),
        token_to_req=torch.tensor([0, 0, 0, 0, -1]),
        logical_positions=torch.tensor([32, 33, 34, 35, -1]),
        query_start_loc=torch.tensor([0, 4, 5]),
    )
    slots = torch.tensor([-1, -1, -1, 8, -1])
    table = provider._checked_history_table(raw, slots, 4, 2)
    assert table[1, 0] == -1 and raw.block_table[1, 0] == 0
    raw.logical_positions[:4] += 2
    slots[1], slots[3] = 8, -1
    with pytest.raises(RuntimeError, match="missing history"):
        provider._checked_history_table(raw, slots, 4, 2)


@pytest.mark.parametrize("text", [True, False])
def test_unfused_qsa_position_source_and_bounds(monkeypatch, text):
    from hcu_vllm_das.attention import qwen4_qsa as provider
    from vllm.models.qwen4_exp.amd.ops import qsa as ops

    provider.install()
    logical = torch.tensor([34, 35])
    raw = SimpleNamespace(
        num_actual_tokens=2, logical_positions=logical, slot_mapping=torch.tensor([10, 11]),
        block_table=torch.tensor([[1]]), token_to_req=torch.tensor([0, 0]),
        query_start_loc=torch.tensor([0, 2]),
    )
    compressed = SimpleNamespace(slot_mapping=torch.tensor([-1, 8]))
    keys = torch.ones(2, 1, 128)
    ring = torch.empty(2, 8, 1, 3, dtype=torch.int64)
    idx = SimpleNamespace(
        _hcu_unfused_text_only=text, compress_ratio=4,
        raw_key_cache=SimpleNamespace(
            key_cache=torch.empty(2, 8, 1, 128), rope_position_cache=ring,
        ),
        compressed_key_cache=SimpleNamespace(kv_cache=torch.empty(3, 4, 1, 128)),
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.empty(64, 64)),
        normalize_compressed_keys=Mock(return_value=keys),
    )
    first = torch.tensor([[0, 0, 0], [32, 32, 32] if text else [32, 37, 43]])
    compress = Mock(return_value=(keys, first))
    store = Mock()
    monkeypatch.setattr(ops, "qsa_compress_groups_with_ratio", compress)
    monkeypatch.setattr(ops, "qsa_store_cache_rows", store)

    def run(positions):
        provider.QSAIndexer._update_and_compress(idx, keys, positions, raw, compressed)

    run(logical)
    assert compress.call_args.args[-1] is (None if text else ring)
    assert torch.equal(idx.normalize_compressed_keys.call_args.args[1], first)
    assert store.call_count == 3 and store.call_args.args[0] is ring
    assert torch.equal(store.call_args.args[-1], logical[:, None, None].expand(-1, 1, 3))
    if text:
        axes = logical.repeat(3, 1)
        axes[1, 0] += 1
        with pytest.raises(RuntimeError, match="zero-based"):
            run(axes)
    for bad in (-1, 64):
        first[1, 2] = bad
        with pytest.raises(RuntimeError, match="invalid compressed RoPE"):
            run(logical)
    idx.normalize_compressed_keys.assert_called_once()
    assert store.call_count == 3
    # A graph warmup batch has zero input positions and no cache writes.
    raw.slot_mapping.fill_(-1)
    raw.block_table.zero_()
    compressed.slot_mapping.fill_(-1)
    first.zero_()
    run(torch.zeros_like(logical))


@pytest.mark.parametrize("text_only", [True, False, None])
def test_qsa_fused_rope_guard(text_only):
    from hcu_vllm_das.attention import qwen4_qsa as provider

    provider.install()
    norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)
    prepare = Mock()
    indexer = SimpleNamespace(
        _hcu_e5m2_fused_prepare=prepare, _hcu_qsa_text_only=text_only,
        raw_key_cache=SimpleNamespace(kv_cache=None, cache_rope_positions=True),
        compressed_key_cache=SimpleNamespace(kv_cache=None),
        index_n_heads=4, index_head_dim=128, compress_ratio=4,
        rotary_emb=SimpleNamespace(cos_sin_cache=None), q_layernorm=norm, k_layernorm=norm,
    )
    attn = SimpleNamespace(
        kv_cache_dtype="fp8_e5m2", kv_cache=torch.empty(1, 1, 4, 512),
        head_dim=256, q_norm=norm, k_norm=norm, _k_scale=1., _v_scale=1.,
    )
    positions = torch.tensor([34, 35])
    raw = SimpleNamespace(
        num_actual_tokens=2, logical_positions=positions, slot_mapping=torch.arange(2),
        block_table=None, query_start_loc=None, k_work_metadata=None,
    )

    def run(pos):
        provider.QSAIndexer._fused_prepare(
            indexer, torch.empty(2, 512), None, pos, raw, raw, attn,
            torch.empty(2, 9216), raw.slot_mapping, None,
        )

    axes = positions.repeat(3, 1)
    if not text_only:
        axes[1] += 5
    run(axes)
    args, kwargs = prepare.call_args
    assert torch.equal(args[2], positions if text_only else axes)
    if text_only is None:
        assert "rope_valid" not in kwargs and "use_logical_rope_positions" not in kwargs
        return
    assert kwargs["use_logical_rope_positions"] is text_only
    assert kwargs["rope_valid"].dtype == torch.int32
    assert kwargs["rope_valid"].item() == 1
    prepare.side_effect = lambda *args, **kw: kw["rope_valid"].zero_()
    with pytest.raises(RuntimeError, match="invalid or estimated"):
        run(positions)
    assert prepare.call_args.kwargs["use_logical_rope_positions"] is text_only
    assert kwargs["rope_valid"].item() == 1


@pytest.mark.parametrize("missing", ["wrapper", "native"])
def test_flash_prepare_rejects_cached_missing(monkeypatch, missing):
    from hcu_adapter._base import Missing
    from hcu_vllm_das.attention import qwen4_qsa as provider

    stub = Missing("qsa_prepare_fp8", "flash_attn")
    wrapper = SimpleNamespace(qsa_prepare_fp8_func=stub if missing == "wrapper" else len)
    native = SimpleNamespace(qsa_prepare_fp8=stub if missing == "native" else id)
    modules = {
        "flash_attn": wrapper,
        "flash_attn.flash_attn_interface": SimpleNamespace(flash_attn_cuda=native),
    }
    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_PREPARE", "flash_attn")
    monkeypatch.delenv("VLLM_HCU_QSA_PREPARE_DIR", raising=False)
    monkeypatch.setattr(provider, "import_module", modules.__getitem__)
    assert provider._load_e5m2_fused_prepare.__wrapped__() is None


def test_qsa_compile_keys_follow_the_resolved_prepare_abi(monkeypatch):
    from hcu_vllm_das.attention import qwen4_qsa as provider
    from vllm import envs
    from vllm.compilation.caching import aot_compile_hash_factors

    config = SimpleNamespace(compute_hash=lambda: "same-model")
    key = provider._QSA_PREPARE_FACTOR
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    monkeypatch.setattr(envs, "VLLM_USE_MEGA_AOT_ARTIFACT", False)
    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_PREPARE", "flash_attn")
    # Identical switch, but one wheel lacks the native op.
    monkeypatch.setattr(provider, "_load_e5m2_fused_prepare", lambda: None)
    assert provider._resolve_e5m2_prepare() is None
    assert envs.compile_factors()[key] is False
    unfused = aot_compile_hash_factors(config)
    prepare = Mock()
    monkeypatch.setattr(provider, "_load_e5m2_fused_prepare", lambda: prepare)
    assert provider._resolve_e5m2_prepare() is prepare
    assert envs.compile_factors()[key] is True
    assert aot_compile_hash_factors(config) != unfused
    envs.environment_variables[key] = lambda: False
    with pytest.raises(RuntimeError, match="another owner"):
        provider._resolve_e5m2_prepare()


@pytest.fixture(autouse=True)
def restore_qsa_installation(monkeypatch):
    from hcu_vllm_das.attention import qwen4_qsa as provider
    from vllm import envs
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    originals = [
        (provider.qsa.Qwen4ExpQSAAttention, '__init__'),
        (provider.QSAIndexer, '_fused_prepare'),
        (provider.QSAIndexer, '_update_and_compress'),
        (provider.QSAIndexer, '_select'),
        (provider.qsa.Qwen4ExpQSAFlashAttentionImpl, 'forward_qsa'),
        (provider.qsa.Qwen4ExpQSAFlashAttentionImpl, 'do_kv_cache_update'),
        (CudaGraphManager, 'capture'),
        (GPUModelRunner, 'gather_batch_req_state'),
    ]
    originals = [(owner, name, getattr(owner, name)) for owner, name in originals]
    for owner, name, value in originals:
        monkeypatch.setattr(owner, name, value)
    yield
    monkeypatch.undo()
    assert all(getattr(owner, name) is value for owner, name, value in originals)


@pytest.mark.parametrize(
    ("num_speculative_tokens", "aligned_block_size", "ring_capacity"),
    [(3, 3200, 8), (7, 2208, 12)],
)
@pytest.mark.parametrize(("cache_dtype", "arch"), [
    ("fp8_e5m2", "gfx936"),
    ("fp8_e4m3", "gfx938"),
])
@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("fused_available", [False, True])
def test_qwen4_fp8_keeps_bf16_indexer_and_routes_the_paged_cache(
    monkeypatch, num_speculative_tokens, aligned_block_size, ring_capacity,
    cache_dtype, arch, stable, fused_available,
):
    from hcu_vllm_das.attention import qwen4_qsa as provider
    from hcu_vllm_das.attention.qwen4_mixed_prefill import HcuMixedPrefillStateBackend
    from vllm.models.qwen4_exp.common.qsa_cache import (
        QSACompressedKeyCache,
        QSAKeyStateCache,
    )

    attention = provider.qsa.Qwen4ExpQSAAttention
    indexer = provider.QSAIndexer
    implementation = provider.qsa.Qwen4ExpQSAFlashAttentionImpl
    select = Mock(side_effect=lambda *args, **kwargs: kwargs["out"])
    reader = Mock()
    writer = Mock()

    def selector(*args, deterministic=False, **kwargs):
        return select(*args, deterministic=deterministic, **kwargs)

    monkeypatch.setattr(provider, "_load_vendor_qsa", lambda: (selector, reader))
    # Keep the provider matrix independent of optional extensions on the host.
    fused = Mock() if fused_available else None
    monkeypatch.setattr(provider, "_resolve_e5m2_prepare", lambda: fused)
    monkeypatch.setattr(provider, "reshape_and_cache_e5m2", writer)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda _: SimpleNamespace(gcnArchName=f"{arch}:sramecc+:xnack-"),
    )

    def init(layer, *, vllm_config, **kwargs):
        assert vllm_config.cache_config.cache_dtype == "auto"
        assert vllm_config.cache_config is not cache_config
        assert vllm_config.compilation_config is compilation_config
        side_cache_args = dict(
            head_size=128,
            dtype=torch.bfloat16,
            compress_ratio=4,
            cache_config=vllm_config.cache_config,
            vllm_config=vllm_config,
        )
        layer.indexer = SimpleNamespace(
            raw_key_cache=QSAKeyStateCache(prefix="raw", **side_cache_args),
            compressed_key_cache=QSACompressedKeyCache(
                prefix="compressed", **side_cache_args,
            ),
            token_topk=2048, compress_ratio=4,
        )
        layer.impl = SimpleNamespace(
            head_size=256, alibi_slopes=None, sinks=None, sliding_window=(-1, -1),
        )
        layer.use_fused_qsa_prepare = True

    original_select = Mock()
    monkeypatch.setattr(attention, "__init__", init)
    monkeypatch.setattr(indexer, "_select", original_select)
    monkeypatch.setattr(implementation, "forward_qsa", implementation.forward_qsa)
    core_writer = Mock()
    monkeypatch.setattr(implementation, "do_kv_cache_update", core_writer)
    provider.install()
    monkeypatch.setenv("VLLM_HCU_QWEN4_STABLE_PREFIX", str(int(stable)))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    cache_config = SimpleNamespace(
        cache_dtype=cache_dtype, block_size=16, enable_prefix_caching=True,
    )
    compilation_config = SimpleNamespace(static_forward_context={})
    vllm_config = SimpleNamespace(
        cache_config=cache_config, compilation_config=compilation_config,
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(
            model_type="qwen4_moe_text", hidden_size=2048, num_attention_heads=16,
            num_key_value_heads=2, num_experts=256,
        )),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        num_speculative_tokens=num_speculative_tokens,
    )
    layer = SimpleNamespace()
    attention.__init__(layer, vllm_config=vllm_config, config=None, layer_id=3)
    assert layer.indexer._hcu_unfused_text_only is False
    assert cache_config.cache_dtype == cache_dtype
    assert layer.kv_cache_torch_dtype == torch.uint8
    assert layer.impl.kv_cache_dtype == cache_dtype
    if fused_available and cache_dtype == "fp8_e5m2":
        assert layer.use_fused_qsa_prepare
        assert layer.indexer._hcu_e5m2_fused_prepare is fused
    else:
        assert not layer.use_fused_qsa_prepare
    assert layer.attn_backend.supports_kv_cache_dtype(cache_dtype)
    assert layer.indexer.raw_key_cache.get_attn_backend() is HcuMixedPrefillStateBackend

    # Core resolves the hybrid attention block size after model construction.
    cache_config.block_size = aligned_block_size
    raw_spec = layer.indexer.raw_key_cache.get_kv_cache_spec(vllm_config)
    compressed_spec = layer.indexer.compressed_key_cache.get_kv_cache_spec(
        vllm_config,
    )
    assert raw_spec.block_size == ring_capacity
    assert compressed_spec.block_size == aligned_block_size
    assert compressed_spec.tokens_per_state == 4
    assert raw_spec.dtype == compressed_spec.dtype == torch.bfloat16

    idx = torch.zeros((2, 2051), dtype=torch.int32)
    compressed_pages = torch.tensor([[1, 0]], dtype=torch.int32)
    main_pages = torch.tensor([[0, 1]], dtype=torch.int32)
    token_to_req = torch.zeros(2, dtype=torch.int32)
    positions = torch.arange(2, dtype=torch.int64)
    lengths = torch.tensor([2], dtype=torch.int32)
    side = SimpleNamespace(
        block_table=compressed_pages, token_to_req=token_to_req,
        logical_positions=positions, seq_lens=lengths,
    )
    main = SimpleNamespace(
        block_table=main_pages, num_actual_tokens=2, max_seq_len=32,
    )
    index_query = torch.zeros((2, 4, 128), dtype=torch.bfloat16)
    assert indexer._select(layer.indexer, index_query, side, idx) is idx
    assert select.call_args.args[2] is compressed_pages
    assert select.call_args.kwargs["out"] is idx
    active = stable and cache_dtype == "fp8_e5m2"
    assert getattr(layer.indexer, "_hcu_stable_prefix", False) is active
    assert select.call_args.kwargs["deterministic"] is active
    indexer._select(SimpleNamespace(), index_query, side, idx)
    original_select.assert_called_once()

    layer.topk_indices_buffer = idx
    layer._k_scale = torch.tensor(0.125)
    layer._v_scale = torch.tensor(0.25)
    key = torch.zeros((2, 2, 256), dtype=torch.bfloat16)
    q = torch.zeros((2, 24, 256), dtype=torch.bfloat16)
    out = torch.empty_like(q)
    kv = torch.zeros((2, 2, 16, 512), dtype=torch.uint8)
    slots = torch.tensor([0, 17])
    implementation.do_kv_cache_update(layer.impl, layer, key, key, kv, slots)
    if cache_dtype == "fp8_e5m2":
        assert writer.call_args.args[2].shape == (2, 16, 2, 256)
        assert writer.call_args.args[5:] == (layer._k_scale, layer._v_scale)
        core_writer.assert_not_called()
    else:
        core_writer.assert_called_once_with(layer.impl, layer, key, key, kv, slots)
        writer.assert_not_called()
    assert implementation.forward_qsa(
        layer.impl, layer, q, None, None, kv, main, out, token_to_req,
    ) is out
    assert reader.call_args.args[4] is main_pages
    assert reader.call_args.kwargs["kv_cache_dtype"] == cache_dtype
    assert reader.call_args.kwargs["k_scale"] is layer._k_scale
    assert reader.call_args.kwargs["v_scale"] is layer._v_scale
    assert reader.call_args.kwargs["out"].data_ptr() == out.data_ptr()

    selected = reader.call_args.args[3]
    assert selected.shape == (2, 32)
    assert selected.data_ptr() == idx.data_ptr()
    assert selected.stride(0) == idx.stride(0)

    # FULL replay reserves the full model-length capacity.
    main.max_seq_len = 32768
    implementation.forward_qsa(
        layer.impl, layer, q, None, None, kv, main, out, token_to_req,
    )
    assert reader.call_args.args[3].shape == idx.shape

    # The native FP8 G12 path preserves the real eight Q heads and scales.
    monkeypatch.setenv("VLLM_HCU_QSA_PAD_G12", "1")
    main.max_seq_len = 2144
    main.max_query_len = 512
    side.num_prefill_tokens = 512
    layer.indexer._metadata = lambda: (side, side)
    layer.topk_indices_buffer = torch.zeros((512, 2051), dtype=torch.int32)
    query = torch.ones((512, 16 if active else 8, 256), dtype=torch.bfloat16)
    output = torch.empty_like(query)
    requests = torch.zeros(512, dtype=torch.int32)
    main.num_actual_tokens = 512
    kv = torch.zeros((2, 1, 16, 512), dtype=torch.uint8)
    reader.side_effect = lambda q, *args, out, **kwargs: out.copy_(q)
    reader.reset_mock()
    implementation.forward_qsa(
        layer.impl, layer, query, None, None, kv, main, output, requests,
    )
    sent = reader.call_args.args[0]
    if active:
        assert reader.call_count == 8
        assert all(call.args[0].shape == (64, 16, 256) for call in reader.call_args_list)
        torch.testing.assert_close(output, query, rtol=0, atol=0)
        return
    assert sent.shape[1] == 12
    torch.testing.assert_close(output, query, rtol=0, atol=0)
    assert not sent[:, 8:].count_nonzero()

    # Mixed and short steps retain the original eight-head caller.
    for context, prefill in ((4096, 511), (1024, 512)):
        main.max_seq_len = context
        side.num_prefill_tokens = prefill
        implementation.forward_qsa(
            layer.impl, layer, query, None, None, kv, main, output, requests,
        )
        assert reader.call_args.args[0].shape[1] == 8


@pytest.mark.parametrize(
    ("arch", "rows", "native_available", "use_vendor"),
    [
        ("gfx938", 512, True, True),
        ("gfx938", 511, True, False),
        ("gfx936", 512, True, False),
        ("gfx938", 512, False, False),
    ],
)
def test_qwen4_bf16_fused_selector_only_for_supported_large_batches(
    monkeypatch, arch, rows, native_available, use_vendor,
):
    from hcu_vllm_das.attention import qwen4_qsa as provider

    attention = provider.qsa.Qwen4ExpQSAAttention
    indexer = provider.QSAIndexer
    implementation = provider.qsa.Qwen4ExpQSAFlashAttentionImpl
    cache = SimpleNamespace(cache_dtype="bfloat16")
    compressed_keys = torch.empty((1, 800, 1, 128), dtype=torch.bfloat16)
    select = Mock(side_effect=lambda *args, **kwargs: kwargs["out"])
    core_select = Mock(side_effect=lambda _self, _q, _md, out: out)
    core_reader = implementation.forward_qsa

    def initialize(layer, *, vllm_config, **kwargs):
        assert vllm_config.cache_config is cache
        layer.indexer = SimpleNamespace(
            compressed_key_cache=SimpleNamespace(kv_cache=compressed_keys),
            token_topk=2048, compress_ratio=4,
        )
        layer.impl = SimpleNamespace()
        layer.use_fused_qsa_prepare = True

    monkeypatch.setattr(attention, "__init__", initialize)
    monkeypatch.setattr(indexer, "_select", core_select)
    monkeypatch.setattr(implementation, "forward_qsa", core_reader)
    monkeypatch.setattr(
        implementation, "do_kv_cache_update", implementation.do_kv_cache_update,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda _: SimpleNamespace(gcnArchName=f"{arch}:sramecc+:xnack-"),
    )
    monkeypatch.setattr(
        provider, "_load_native_selector", lambda: select if native_available else None,
    )
    provider.install()
    layer = SimpleNamespace()
    attention.__init__(
        layer, vllm_config=SimpleNamespace(cache_config=cache), config=None, layer_id=3,
    )
    assert layer.use_fused_qsa_prepare
    assert not hasattr(layer.impl, "_hcu_qsa_reader")

    query = torch.zeros((rows, 4, 128), dtype=torch.bfloat16)
    out = torch.empty((rows, 2051), dtype=torch.int32)
    metadata = SimpleNamespace(
        block_table=torch.zeros((1, 12), dtype=torch.int32),
        token_to_req=torch.zeros(rows, dtype=torch.int32),
        logical_positions=torch.arange(rows),
        seq_lens=torch.tensor([rows], dtype=torch.int32),
    )
    assert indexer._select(layer.indexer, query, metadata, out) is out
    if use_vendor:
        select.assert_called_once_with(
            query, compressed_keys, metadata.block_table, metadata.token_to_req,
            metadata.logical_positions, metadata.seq_lens, 2048, 4, out=out,
        )
        core_select.assert_not_called()
        noncontiguous = torch.empty((2051, rows), dtype=torch.int32).T
        assert indexer._select(layer.indexer, query, metadata, noncontiguous) is noncontiguous
        core_select.assert_called_once_with(layer.indexer, query, metadata, noncontiguous)
        assert select.call_count == 1
    else:
        core_select.assert_called_once_with(layer.indexer, query, metadata, out)
        select.assert_not_called()


def test_qwen4_bf16_native_selector_ignores_flash_attention_stubs(monkeypatch):
    from importlib.machinery import ModuleSpec
    import sys

    from hcu_adapter._base import LibStubFinder
    from hcu_vllm_das.attention import qwen4_qsa as provider

    finder = LibStubFinder("flash_attn")
    for name in ("flash_attn", "flash_attn.flash_attn_interface"):
        spec = ModuleSpec(name, finder, is_package=True)
        monkeypatch.setitem(sys.modules, name, finder.create_module(spec))

    provider._load_native_selector.cache_clear()
    try:
        assert provider._load_native_selector() is None
    finally:
        provider._load_native_selector.cache_clear()


def test_fast_hip_selector_defers_to_stable_indexer(monkeypatch):
    from hcu_vllm_das import qwen4_fast_qsa_select as fast
    from vllm.models.qwen4_exp.amd.indexer_qsa import QSAIndexer
    from vllm.models.qwen4_exp.common.qsa_cache import QSACompressedKeyCache

    previous = Mock()

    def select(self, query, metadata, out):
        return previous(self, query, metadata, out)

    probe = Mock(return_value="unsupported")
    monkeypatch.setattr(QSAIndexer, "_select", select)
    monkeypatch.setattr(QSACompressedKeyCache, "bind_kv_cache", Mock())
    monkeypatch.setenv("VLLM_HCU_FAST_QSA_SELECT", "1")
    monkeypatch.setattr(fast, "_load_fast_qsa_select_lib", lambda: Mock())
    monkeypatch.setattr(fast, "_can_use_fast_select_reason", probe)
    fast.install_fast_qsa_select()
    indexer = SimpleNamespace(_hcu_stable_prefix=True)
    query = torch.zeros(4, 4, 128)
    assert QSAIndexer._select(indexer, query, None, None) is previous.return_value
    previous.assert_called_once_with(indexer, query, None, None)
    probe.assert_not_called()
    indexer._hcu_stable_prefix = False
    QSAIndexer._select(indexer, query, None, None)
    probe.assert_called_once()


def test_final_mixer_stable_scope(monkeypatch):
    from hcu_vllm_das import qwen4_stable_prefix as stable
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.qwen4_exp.amd import model

    class Decoder:
        pass

    class Model:
        def __init__(self, *, vllm_config, mixer):
            self.hyper_connection_mixer = mixer

    monkeypatch.setattr(model, "Qwen4ExpDecoderLayer", Decoder)
    monkeypatch.setattr(model, "Qwen4ExpModel", Model)
    monkeypatch.setattr(stable, "eligible", bool)
    method = object.__new__(UnquantizedLinearMethod)
    method._gemm_impl = Mock()
    projections = [SimpleNamespace(quant_method=method) for _ in range(2)]
    mixer = SimpleNamespace(modules=lambda: iter(projections))
    stable.install()
    stable.install()
    Model(vllm_config=True, mixer=None)
    Model(vllm_config=False, mixer=mixer)
    assert all(p.quant_method is method for p in projections)
    Model(vllm_config=True, mixer=mixer)
    for proj in projections:
        assert proj.quant_method._gemm_impl is stable._gemm
        assert proj._qwen4_original_gemm is method._gemm_impl
