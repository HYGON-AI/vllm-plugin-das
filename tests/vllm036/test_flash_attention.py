from __future__ import annotations

import importlib
import ast
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from abc import ABC, abstractmethod
from typing import ClassVar, Generic, TypeVar
from unittest.mock import patch

import pytest
import torch

PLUGIN_SOURCE_ROOT = Path(__file__).resolve().parents[2] / "adapter_extension" / "src"
sys.path.insert(0, os.fspath(PLUGIN_SOURCE_ROOT))


def load_flash_attention(
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_vllm_seams: bool = True,
    kv_cache_layout: str = "LBHNC",
):
    class AttentionImpl:
        dcp_world_size = pcp_world_size = 1

        @classmethod
        def __class_getitem__(cls, item):
            return cls

    class FlashAttentionBackend:
        @classmethod
        def get_preferred_block_size(cls, default_block_size):
            return default_block_size

        @classmethod
        def supports_kv_cache_dtype(cls, kv_cache_dtype):
            return kv_cache_dtype != "fp8_e5m2"

        @classmethod
        def supports_combination(
            cls,
            head_size,
            dtype,
            kv_cache_dtype,
            block_size,
            use_mla,
            has_sink,
            use_sparse,
            use_mm_prefix,
            device_capability,
        ):
            if kv_cache_dtype == "fp8_e5m2":
                return "upstream rejects fp8_e5m2"
            return "delegated-combination-result"

    vllm = ModuleType("vllm")
    vllm.__path__ = []
    v1 = ModuleType("vllm.v1")
    v1.__path__ = []
    attention = ModuleType("vllm.v1.attention")
    attention.__path__ = []
    backends = ModuleType("vllm.v1.attention.backends")
    backends.__path__ = []
    official = ModuleType("vllm.v1.attention.backends.flash_attn")
    official.FlashAttentionMetadata = SimpleNamespace
    public_api = ModuleType("vllm.v1.attention.backend")
    public_api.AttentionImpl = AttentionImpl
    official.FlashAttentionBackend = FlashAttentionBackend
    layouts = ModuleType("vllm.v1.kv_cache_layout")
    layouts.KVCacheLayout = SimpleNamespace(LBHNC="LBHNC", LBNHC="LBNHC")
    config = ModuleType("vllm.config")
    cache_config = SimpleNamespace(get_resolved_kv_cache_layout=lambda: kv_cache_layout)
    config.get_current_vllm_config_or_none = lambda: SimpleNamespace(
        cache_config=cache_config
    )
    for name, module in (
        ("vllm", vllm),
        ("vllm.config", config),
        ("vllm.v1", v1),
        ("vllm.v1.attention", attention),
        ("vllm.v1.attention.backend", public_api),
        ("vllm.v1.attention.backends", backends),
        ("vllm.v1.attention.backends.flash_attn", official),
        ("vllm.v1.kv_cache_layout", layouts),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(
        sys.modules,
        "hcu_vllm_das.attention.flash_attn",
        raising=False,
    )
    return importlib.import_module("hcu_vllm_das.attention.flash_attn")


def test_import_requires_only_public_attention_api(monkeypatch):
    flash = load_flash_attention(monkeypatch, with_vllm_seams=False)
    assert flash.HcuFlashAttentionImpl.__bases__[0].__name__ == "AttentionImpl"


def test_constructs_against_target_public_abstract_base(monkeypatch):
    """Execute the target ABC, including its real __new__, without native ops.

    Only group/config dependencies are CPU doubles; constructor/abstract and
    fusion contracts come from the selected source rather than a fake class.
    Full installed vLLM imports remain a separate native-ABI gate.
    """
    root = Path(os.environ["VLLM_TARGET_ROOT"])
    source = root / "vllm/v1/attention/backend.py"
    tree = ast.parse(source.read_text())
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name in {"AttentionImplBase", "AttentionImpl"}
    ]
    namespace = dict(
        ABC=ABC,
        abstractmethod=abstractmethod,
        Generic=Generic,
        ClassVar=ClassVar,
        T=TypeVar("T"),
        AttentionType=SimpleNamespace(DECODER="decoder"),
    )
    # Compile annotations without evaluating framework-only type names.
    import __future__

    exec(
        compile(
            ast.Module(body=definitions, type_ignores=[]),
            str(source),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    flash = load_flash_attention(monkeypatch)
    public = sys.modules["vllm.v1.attention.backend"]
    public.AttentionImpl = namespace["AttentionImpl"]
    groups = ModuleType("vllm.distributed.parallel_state")
    groups.get_dcp_world_size_and_rank = lambda enabled: (1, 0)
    groups.get_pcp_group = lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", groups)
    sys.modules["vllm.config"].get_current_vllm_config_or_none = lambda: None
    monkeypatch.delitem(sys.modules, "hcu_vllm_das.attention.flash_attn")
    flash = importlib.import_module("hcu_vllm_das.attention.flash_attn")
    impl = make_impl(flash)
    assert impl.dcp_world_size == impl.pcp_world_size == 1
    assert impl.fused_output_quant_supported(None) is False
    assert impl.fused_qk_norm_rope_kvcache_supported() is False
    assert impl.fused_rope_kvcache_supported() is False


def metadata(tokens=2):
    return SimpleNamespace(
        num_actual_tokens=tokens,
        causal=True,
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        max_query_len=tokens,
        seq_lens=torch.tensor([7], dtype=torch.int32),
        max_seq_len=7,
        block_table=torch.tensor([[1]], dtype=torch.int32),
        mm_prefix_query_range_tensor=None,
        rswa_prefix_lens=None,
        dcp_context_kv_lens=None,
    )


@pytest.mark.parametrize("layout", ("LBHNC", "LBNHC"))
@pytest.mark.parametrize("dtype", ("bfloat16", "fp8_e5m2", "fp8_e4m3"))
def test_forward_preserves_output_padding_and_passes_paged_metadata(
    monkeypatch, layout, dtype
):
    flash = load_flash_attention(monkeypatch, kv_cache_layout=layout)
    impl = make_impl(flash, kv_cache_dtype=dtype)
    query = torch.randn(5, 4, 64)
    output = torch.full_like(query, -99.0)
    layer = SimpleNamespace(_k_scale=torch.tensor(0.5), _v_scale=torch.tensor(0.25))
    cache_dtype = torch.uint8 if dtype.startswith("fp8_") else torch.bfloat16
    cache = torch.empty_strided(
        (2, 4, 64, 128),
        (32768, 8192, 128, 1) if layout == "LBHNC" else (32768, 128, 512, 1),
        dtype=cache_dtype,
    )
    calls = []

    def provider(**arguments):
        calls.append(arguments)
        arguments["out"].fill_(7)

    monkeypatch.setattr(impl, "_run_flash_attention", provider)
    batch = metadata()
    result = impl.forward(layer, query, query, query, cache, batch, output)

    assert result is output
    torch.testing.assert_close(output[:2], torch.full_like(output[:2], 7.0))
    torch.testing.assert_close(output[2:], torch.full_like(output[2:], -99.0))
    assert len(calls) == 1
    arguments = calls[0]
    assert arguments["q"].shape == (2, 4, 64)
    assert arguments["out"].data_ptr() == output.data_ptr()
    assert arguments["block_table"] is batch.block_table
    assert arguments["cu_seqlens_q"] is batch.query_start_loc
    assert arguments["seqused_k"] is batch.seq_lens
    assert arguments["max_seqlen_k"] == 7
    assert arguments["q_descale"] is None
    if dtype.startswith("fp8_"):
        torch.testing.assert_close(arguments["k_descale"], torch.full((1, 4), 0.5))
        torch.testing.assert_close(arguments["v_descale"], torch.full((1, 4), 0.25))
    else:
        assert arguments["k_descale"] is arguments["v_descale"] is None


def test_forward_profiles_without_provider_and_leaves_empty_batch_untouched(
    monkeypatch,
):
    flash = load_flash_attention(monkeypatch)
    impl = make_impl(flash)
    monkeypatch.setattr(
        impl,
        "_run_flash_attention",
        lambda **kw: pytest.fail("unexpected provider call"),
    )
    output = torch.ones(3, 4, 64)
    assert impl.forward(None, None, None, None, None, None, output) is output
    assert torch.count_nonzero(output) == 0
    output.fill_(3)
    assert impl.forward(None, None, None, None, None, metadata(0), output) is output
    assert torch.all(output == 3)


@pytest.mark.parametrize(
    "field,value",
    (
        ("causal", False),
        ("causal", torch.tensor([True])),
        ("mm_prefix_query_range_tensor", torch.empty(2, 2)),
        ("rswa_prefix_lens", torch.tensor([1])),
        ("dcp_context_kv_lens", torch.tensor([1])),
    ),
)
def test_forward_rejects_unsupported_metadata_before_provider(
    monkeypatch, field, value
):
    flash = load_flash_attention(monkeypatch)
    impl = make_impl(flash)
    batch = metadata()
    setattr(batch, field, value)
    with pytest.raises(NotImplementedError, match="metadata"):
        impl.forward(None, None, None, None, None, batch, None)


@pytest.mark.parametrize("argument", ("output_scale", "output_block_scale"))
def test_forward_rejects_fused_output_quantization(monkeypatch, argument):
    impl = make_impl(load_flash_attention(monkeypatch))
    with pytest.raises(NotImplementedError, match="output quantization"):
        impl.forward(
            None, None, None, None, None, None, None, **{argument: torch.tensor(1.0)}
        )


@pytest.mark.parametrize(
    "kwargs",
    (
        {"attn_type": "encoder_decoder"},
        {"sliding_window": 0},
        {"sliding_window": True},
        {"attn_type": "encoder_only", "sliding_window": 64},
        {"sinks": torch.empty(4)},
        {"kv_cache_dtype": "fp8_e4m3fnuz"},
        {"head_size": 96},
        {"num_kv_heads": 3},
    ),
)
def test_constructor_rejects_unsupported_configuration(monkeypatch, kwargs):
    flash = load_flash_attention(monkeypatch)
    with pytest.raises((ValueError, NotImplementedError)):
        make_impl(flash, **kwargs)


def make_impl(flash, **kwargs):
    arguments = dict(num_heads=4, head_size=64, scale=0.125)
    arguments.update(kwargs)
    return flash.HcuFlashAttentionImpl(**arguments)


def test_encoder_only_runs_bidirectional_varlen_without_kv_cache(monkeypatch):
    from hcu_vllm_das.attention import paged_attention

    flash = load_flash_attention(monkeypatch)
    assert flash.HcuFlashAttentionBackend.supports_attn_type("encoder_only")
    impl = make_impl(flash, attn_type="encoder_only")
    q, k, v = torch.randn(6, 3, 4, 64, dtype=torch.bfloat16).unbind(1)
    out = torch.full_like(q, -99)
    meta = metadata(tokens=5)
    meta.query_start_loc = torch.tensor([0, 2, 5], dtype=torch.int32)
    meta.max_query_len = 3
    meta.causal = False
    calls = []

    def varlen(**args):
        calls.append(args)
        args["out"].copy_(args["v"][: args["out"].shape[0]])
        return args["out"]

    monkeypatch.setattr(flash, "_vendor_varlen_func", lambda: varlen)
    impl.do_kv_cache_update(None, k, v, None, None)
    with patch.object(paged_attention, "run_dense_varlen",
                      wraps=paged_attention.run_dense_varlen) as dense:
        assert impl.forward(None, q, k, v, None, meta, out) is out
    dense.assert_called_once()
    assert dense.call_args.args[0] is varlen
    assert len(calls) == 1
    call = calls[0]
    assert call["causal"] is False and call.get("block_table") is None
    assert call["cu_seqlens_q"] is call["cu_seqlens_k"] is meta.query_start_loc
    assert call["max_seqlen_q"] == call["max_seqlen_k"] == 3
    assert call["softmax_scale"] == impl.scale
    assert torch.equal(call["q"], q[:5])
    for name, tensor in zip(("k", "v"), (k, v)):
        assert call[name].shape[0] == 5 + flash._VARLEN_KV_TILE - 1
        assert torch.equal(call[name][:5], tensor[:5])
        assert (call[name][5:] == 0).all()
    assert torch.equal(out[:5], v[:5]) and (out[5] == -99).all()


@pytest.mark.parametrize("dtype", ["fp8_e5m2", "fp8_e4m3"])
def test_encoder_only_rejects_quantized_kv(monkeypatch, dtype):
    flash = load_flash_attention(monkeypatch)
    with pytest.raises(NotImplementedError, match="quantiz"):
        make_impl(flash, attn_type="encoder_only", kv_cache_dtype=dtype)


@pytest.mark.parametrize(
    (
        "layout",
        "packed_inner_strides",
        "read_shape",
        "read_inner_strides",
    ),
    (
        (
            "LBHNC",
            lambda h, n, d: (n * 2 * d, 2 * d, 1),
            lambda b, h, n, d: (b, h, n, d),
            lambda h, n, d: (n * d, d, 1),
        ),
        (
            "LBNHC",
            lambda h, n, d: (2 * d, h * 2 * d, 1),
            lambda b, h, n, d: (b, n, h, d),
            lambda h, n, d: (h * d, d, 1),
        ),
    ),
)
def test_dense_views_separate_kv_and_preserve_block_stride(
    monkeypatch,
    layout,
    packed_inner_strides,
    read_shape,
    read_inner_strides,
):
    flash = load_flash_attention(monkeypatch, kv_cache_layout=layout)
    num_blocks, num_heads, block_size, head_size = 2, 3, 4, 5
    half_page = num_heads * block_size * head_size
    block_stride = 2 * half_page + 17
    storage_offset = 13
    raw = torch.zeros(storage_offset + block_stride * num_blocks)
    packed = torch.as_strided(
        raw,
        size=(num_blocks, num_heads, block_size, 2 * head_size),
        stride=(
            block_stride,
            *packed_inner_strides(num_heads, block_size, head_size),
        ),
        storage_offset=storage_offset,
    )

    impl = make_impl(flash)
    impl.head_size = head_size
    key, value = impl._get_kv_cache_views(packed)
    write_key, write_value = impl._get_kv_cache_write_views(packed)
    key.fill_(11)
    value.fill_(22)

    assert (
        key.shape
        == value.shape
        == read_shape(num_blocks, num_heads, block_size, head_size)
    )
    assert (
        key.stride()
        == value.stride()
        == (
            block_stride,
            *read_inner_strides(num_heads, block_size, head_size),
        )
    )
    assert key.storage_offset() == storage_offset
    assert value.storage_offset() == storage_offset + half_page
    assert (
        write_key.shape
        == write_value.shape
        == (
            num_blocks,
            block_size,
            num_heads,
            head_size,
        )
    )
    expected_write_key = key.transpose(1, 2) if layout == "LBHNC" else key
    expected_write_value = value.transpose(1, 2) if layout == "LBHNC" else value
    assert write_key.stride() == expected_write_key.stride()
    assert write_value.stride() == expected_write_value.stride()
    torch.testing.assert_close(
        raw[storage_offset : storage_offset + half_page],
        torch.full((half_page,), 11.0),
    )
    torch.testing.assert_close(
        raw[storage_offset + half_page : storage_offset + 2 * half_page],
        torch.full((half_page,), 22.0),
    )
    torch.testing.assert_close(
        raw[storage_offset + block_stride : storage_offset + block_stride + half_page],
        torch.full((half_page,), 11.0),
    )
    torch.testing.assert_close(
        raw[
            storage_offset + block_stride + half_page : storage_offset
            + block_stride
            + 2 * half_page
        ],
        torch.full((half_page,), 22.0),
    )
    torch.testing.assert_close(
        raw[storage_offset + 2 * half_page : storage_offset + block_stride],
        torch.zeros(17),
    )


@pytest.mark.parametrize("manager_page", (64, 128, 576, 1088, 2176))
def test_upstream_accepts_manager_pages_and_selects_64_token_kernel(
    monkeypatch, manager_page
):
    """Run target admission and block selection, preserving their distinct roles."""
    import __future__

    root = Path(os.environ["VLLM_TARGET_ROOT"])
    backend_source = root / "vllm/v1/attention/backend.py"
    backend_tree = ast.parse(backend_source.read_text())
    base = next(
        node
        for node in backend_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AttentionBackend"
    )
    method = next(
        node
        for node in base.body
        if isinstance(node, ast.FunctionDef) and node.name == "supports_block_size"
    )
    # All exercised declarations are fixed integer kernel sizes, not MultipleOf.
    namespace = {"MultipleOf": type("MultipleOf", (), {})}
    exec(
        compile(
            ast.Module(body=[method], type_ignores=[]),
            str(backend_source),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    flash = load_flash_attention(monkeypatch)
    parent = flash.HcuFlashAttentionBackend.__bases__[0]
    monkeypatch.setattr(
        parent, "supports_block_size", namespace["supports_block_size"], raising=False
    )
    assert "supports_block_size" not in flash.HcuFlashAttentionBackend.__dict__
    assert flash.HcuFlashAttentionBackend.supports_block_size(manager_page)
    assert not flash.HcuFlashAttentionBackend.supports_block_size(manager_page + 1)

    worker_source = root / "vllm/v1/worker/utils.py"
    definitions = [
        node
        for node in ast.parse(worker_source.read_text()).body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_block_size_is_supported", "select_common_block_size"}
    ]
    assert len(definitions) == 2
    exec(
        compile(
            ast.Module(body=definitions, type_ignores=[]),
            str(worker_source),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    assert (
        namespace["select_common_block_size"](
            manager_page, [flash.HcuFlashAttentionBackend]
        )
        == 64
    )


def test_backend_selects_fa2_dual_layout_and_64_token_pages(monkeypatch):
    flash = load_flash_attention(monkeypatch)

    impl = make_impl(flash)

    assert impl.vllm_flash_attn_version == 2
    assert flash.HcuFlashAttentionBackend.get_impl_cls() is type(impl)
    assert flash.HcuFlashAttentionBackend.supported_kv_cache_layouts() == (
        "LBHNC",
        "LBNHC",
    )
    assert flash.HcuFlashAttentionBackend.get_supported_kernel_block_sizes() == [64]
    assert flash.HcuFlashAttentionBackend.get_preferred_block_size(16) == 64
    assert flash.HcuFlashAttentionBackend.get_preferred_block_size(128) == 64
    assert flash.HcuFlashAttentionBackend.supported_kv_cache_dtypes == [
        "auto",
        "float16",
        "bfloat16",
        "fp8_e5m2",
        "fp8_e4m3",
    ]
    assert flash.HcuFlashAttentionBackend.supports_dcp() is False
    assert flash.HcuFlashAttentionBackend.supports_mm_prefix() is False
    assert flash.HcuFlashAttentionBackend.supports_sink() is False
    assert flash.HcuFlashAttentionBackend.supports_rswa() is False
    assert flash.HcuFlashAttentionBackend.supports_attn_type("decoder") is True
    assert flash.HcuFlashAttentionBackend.supports_attn_type("encoder") is True
    assert flash.HcuFlashAttentionBackend.supports_attn_type("encoder_decoder") is False
    assert flash.HcuFlashAttentionBackend.supports_sliding_window() is True
    assert flash.HcuFlashAttentionBackend.supports_non_causal() is False
    assert flash.HcuFlashAttentionBackend.supports_batch_invariance() is False


def test_batch_invariance_requires_active_vendor_flag_and_identity(monkeypatch):
    backend = load_flash_attention(monkeypatch).HcuFlashAttentionBackend
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("FA_BATCH_INVARIANCE_ENABLE", "1")
    public = SimpleNamespace(flash_attn_varlen_func=lambda: None)
    interface = SimpleNamespace(flash_attn_varlen_func=public.flash_attn_varlen_func)
    monkeypatch.setitem(sys.modules, "flash_attn", public)
    monkeypatch.setitem(sys.modules, "flash_attn.flash_attn_interface", interface)
    assert not backend.supports_batch_invariance()
    for value in (False, "1", 1):
        interface.FA_BATCH_INVARIANCE_ENABLE = value
        assert not backend.supports_batch_invariance()
    interface.FA_BATCH_INVARIANCE_ENABLE = True
    assert backend.supports_batch_invariance()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not backend.supports_batch_invariance()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    public.flash_attn_varlen_func = lambda: None
    assert not backend.supports_batch_invariance()


def test_backend_accepts_only_hcu_e5m2_extension_and_delegates_other_dtypes(
    monkeypatch,
):
    flash = load_flash_attention(monkeypatch)
    backend = flash.HcuFlashAttentionBackend
    common = dict(
        head_size=128,
        dtype=torch.bfloat16,
        block_size=64,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=False,
        device_capability=object(),
    )

    assert backend.supports_kv_cache_dtype("fp8_e5m2") is True
    assert (
        backend.supports_combination(
            kv_cache_dtype="fp8_e5m2",
            **common,
        )
        is None
    )
    assert backend.supports_kv_cache_dtype("bfloat16") is True
    assert (
        backend.supports_combination(
            kv_cache_dtype="bfloat16",
            **common,
        )
        is None
    )


@pytest.mark.parametrize("constructor_style", ("keyword", "positional"))
def test_e5m2_constructor_preserves_public_dtype_contract(
    monkeypatch,
    constructor_style,
):
    flash = load_flash_attention(monkeypatch)

    if constructor_style == "keyword":
        impl = make_impl(flash, kv_cache_dtype="fp8_e5m2")
    else:
        impl = flash.HcuFlashAttentionImpl(
            4,
            64,
            0.125,
            2,
            None,
            None,
            "fp8_e5m2",
        )

    assert impl.kv_cache_dtype == "fp8_e5m2"
    assert impl.supports_quant_query_input is False


def test_non_e5m2_constructor_uses_unquantized_query_input(monkeypatch):
    flash = load_flash_attention(monkeypatch)

    impl = make_impl(flash, kv_cache_dtype="bfloat16")

    assert impl.kv_cache_dtype == "bfloat16"
    assert impl.supports_quant_query_input is False


def test_e5m2_cache_update_uses_plugin_writer_and_resolved_write_views(
    monkeypatch,
):
    flash = load_flash_attention(monkeypatch, kv_cache_layout="LBHNC")
    calls = []
    monkeypatch.setattr(
        flash,
        "_reshape_and_cache_e5m2",
        lambda *args: calls.append(args),
    )
    impl = make_impl(flash)
    impl.kv_cache_dtype = "fp8_e5m2"
    impl.head_size = 4
    key = torch.randn(2, 3, 4)
    value = torch.randn_like(key)
    packed = torch.empty(1, 3, 5, 8, dtype=torch.uint8)
    slots = torch.tensor([0, 1], dtype=torch.long)
    layer = SimpleNamespace(
        _k_scale=torch.tensor(0.5),
        _v_scale=torch.tensor(0.25),
    )

    impl.do_kv_cache_update(layer, key, value, packed, slots)

    assert len(calls) == 1
    written_key, written_value = impl._get_kv_cache_write_views(packed)
    assert calls[0][0] is key
    assert calls[0][1] is value
    assert calls[0][2].shape == written_key.shape
    assert calls[0][2].stride() == written_key.stride()
    assert calls[0][2].data_ptr() == written_key.data_ptr()
    assert calls[0][3].shape == written_value.shape
    assert calls[0][3].stride() == written_value.stride()
    assert calls[0][3].data_ptr() == written_value.data_ptr()
    assert calls[0][4] is slots
    assert calls[0][5] is layer._k_scale
    assert calls[0][6] is layer._v_scale
    assert not hasattr(impl, "upstream_cache_update")


@pytest.mark.parametrize("layout", ("LBHNC", "LBNHC"))
@pytest.mark.parametrize("kv_cache_dtype", ("auto", "bfloat16", "float16", "fp8_e4m3"))
def test_non_e5m2_cache_update_uses_native_writer_with_dense_views(
    monkeypatch, layout, kv_cache_dtype
):
    flash = load_flash_attention(monkeypatch, kv_cache_layout=layout)
    calls = []
    native = ModuleType("vllm._custom_ops")
    native.reshape_and_cache_flash = lambda *args: calls.append(args)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", native)
    impl = make_impl(flash, kv_cache_dtype=kv_cache_dtype)
    impl.head_size = 4
    strides = (120, 40, 8, 1) if layout == "LBHNC" else (120, 8, 24, 1)
    packed = torch.empty_strided((1, 3, 5, 8), strides)
    key = torch.randn(2, 3, 4)
    value = torch.randn_like(key)
    slots = torch.tensor([0, 1], dtype=torch.long)
    layer = SimpleNamespace(_k_scale=torch.tensor(1.0), _v_scale=torch.tensor(1.0))

    impl.do_kv_cache_update(layer, key, value, packed, slots)

    assert len(calls) == 1
    k, v = impl._get_kv_cache_write_views(packed)
    assert calls[0][:2] == (key, value)
    assert calls[0][2].data_ptr() == k.data_ptr()
    assert calls[0][3].data_ptr() == v.data_ptr()
    assert calls[0][2].stride() == k.stride()
    assert calls[0][3].stride() == v.stride()
    assert calls[0][4] is slots
    # v0.33 native dtype dispatch owns the public unquantized aliases.
    assert calls[0][5] == kv_cache_dtype


@pytest.mark.parametrize(
    "incoming_dtype",
    (torch.uint8, torch.float8_e4m3fn, torch.float8_e5m2),
)
def test_e5m2_vendor_boundary_reinterprets_kv_bytes_only(
    monkeypatch,
    incoming_dtype,
):
    flash = load_flash_attention(monkeypatch)
    calls = []
    monkeypatch.setattr(
        flash,
        "_vendor_varlen_func",
        lambda: lambda **kwargs: calls.append(kwargs) or "output",
    )
    impl = make_impl(flash)
    impl.kv_cache_dtype = "fp8_e5m2"
    query = torch.empty(1, 4, 64, dtype=torch.bfloat16)
    raw_key = torch.arange(64, dtype=torch.uint8)
    raw_value = torch.arange(64, dtype=torch.uint8).flip(0)
    key = raw_key if incoming_dtype == torch.uint8 else raw_key.view(incoming_dtype)
    value = (
        raw_value if incoming_dtype == torch.uint8 else raw_value.view(incoming_dtype)
    )
    k_descale = torch.tensor(0.5)
    v_descale = torch.tensor(0.25)

    result = impl._run_flash_attention(
        q=query,
        k=key,
        v=value,
        k_descale=k_descale,
        v_descale=v_descale,
    )

    assert result == "output"
    assert calls[0]["q"] is query
    assert calls[0]["k"].dtype == torch.float8_e5m2
    assert calls[0]["v"].dtype == torch.float8_e5m2
    assert calls[0]["k"].view(torch.uint8).data_ptr() == raw_key.data_ptr()
    assert calls[0]["v"].view(torch.uint8).data_ptr() == raw_value.data_ptr()
    assert calls[0]["k_descale"] is k_descale
    assert calls[0]["v_descale"] is v_descale


def test_e5m2_vendor_boundary_rejects_non_byte_kv_storage(monkeypatch):
    flash = load_flash_attention(monkeypatch)
    monkeypatch.setattr(
        flash,
        "_vendor_varlen_func",
        lambda: pytest.fail("vendor must not run"),
    )
    impl = make_impl(flash)
    impl.kv_cache_dtype = "fp8_e5m2"

    with pytest.raises(ValueError, match="one-byte K/V storage"):
        impl._run_flash_attention(
            q=torch.empty(1, 4, 64, dtype=torch.bfloat16),
            k=torch.empty(64, dtype=torch.bfloat16),
            v=torch.empty(64, dtype=torch.bfloat16),
        )


def test_non_e5m2_vendor_boundary_preserves_kv_dtype(monkeypatch):
    flash = load_flash_attention(monkeypatch)
    calls = []
    monkeypatch.setattr(
        flash,
        "_vendor_varlen_func",
        lambda: lambda **kwargs: calls.append(kwargs),
    )
    impl = make_impl(flash)
    impl.kv_cache_dtype = "auto"
    key = torch.empty(64, dtype=torch.float8_e4m3fn)
    value = torch.empty_like(key)

    impl._run_flash_attention(q="q", k=key, v=value)

    assert calls[0]["k"] is key
    assert calls[0]["v"] is value


@pytest.mark.parametrize("head_size", (64, 128, 192, 256))
def test_backend_accepts_vendor_supported_head_sizes(monkeypatch, head_size):
    flash = load_flash_attention(monkeypatch)

    assert flash.HcuFlashAttentionBackend.supports_head_size(head_size) is True


@pytest.mark.parametrize("head_size", (-64, 0, 8, 32, 80, 96, 264))
def test_backend_rejects_vendor_unsupported_head_sizes(monkeypatch, head_size):
    flash = load_flash_attention(monkeypatch)

    assert flash.HcuFlashAttentionBackend.supports_head_size(head_size) is False


@pytest.mark.parametrize(
    ("kv_cache_layout", "kernel_layout"),
    (("LBHNC", "bhsd"), ("LBNHC", "bshd")),
)
def test_varlen_boundary_forwards_fa2_keywords_without_fa4_options(
    monkeypatch, kv_cache_layout, kernel_layout
):
    flash = load_flash_attention(monkeypatch, kv_cache_layout=kv_cache_layout)
    calls = []

    def vendor(**kwargs):
        calls.append(kwargs)
        return "vendor-output"

    monkeypatch.setattr(flash, "_vendor_varlen_func", lambda: vendor)
    impl = make_impl(flash)

    result = impl._run_flash_attention(
        q="q",
        k="k",
        v="v",
        out="out",
        dynamic_causal=None,
        mask_mod=None,
        aux_tensors=None,
        num_splits=3,
    )

    assert result == "vendor-output"
    assert calls == [
        {
            "q": "q",
            "k": "k",
            "v": "v",
            "out": "out",
            "num_splits": 3,
            "layout": kernel_layout,
            "fa_version": 2,
        }
    ]


def test_layout_selection_uses_resolved_config_when_geometry_is_ambiguous(
    monkeypatch,
):
    flash = load_flash_attention(monkeypatch, kv_cache_layout="LBNHC")
    calls = []
    monkeypatch.setattr(
        flash,
        "_vendor_varlen_func",
        lambda: lambda **kwargs: calls.append(kwargs),
    )
    impl = make_impl(flash)
    impl.head_size = 8
    packed = torch.empty_strided(
        (1, 4, 4, 16),
        (256, 16, 64, 1),
    )

    key, _ = impl._get_kv_cache_views(packed)
    impl._run_flash_attention(q="q", k=key, v=key)

    assert key.shape == (1, 4, 4, 8)
    assert key.stride() == (256, 32, 8, 1)
    assert calls[0]["layout"] == "bshd"


def test_resolved_layout_rejects_other_layout_strides(monkeypatch):
    flash = load_flash_attention(monkeypatch, kv_cache_layout="LBHNC")
    impl = make_impl(flash)
    impl.head_size = 8
    nhd_packed = torch.empty_strided(
        (1, 4, 4, 16),
        (256, 16, 64, 1),
    )

    with pytest.raises(ValueError, match="strides do not match resolved layout"):
        impl._get_kv_cache_views(nhd_packed)


def test_unknown_resolved_layout_fails_closed(monkeypatch):
    flash = load_flash_attention(monkeypatch, kv_cache_layout="LHBNC")
    impl = make_impl(flash)
    impl.head_size = 8

    with pytest.raises(ValueError, match="unsupported resolved KV cache layout"):
        impl._get_kv_cache_views(torch.empty(1, 1, 1, 16))


def test_varlen_boundary_avoids_vendor_short_prefill_mtp_misclassification(
    monkeypatch,
):
    flash = load_flash_attention(monkeypatch)
    calls = []

    def vendor(**kwargs):
        calls.append(kwargs)
        return "vendor-output"

    monkeypatch.setattr(flash, "_vendor_varlen_func", lambda: vendor)
    impl = make_impl(flash)

    impl._run_flash_attention(
        q=torch.empty(5, 14, 64),
        k=torch.empty(1, 2, 64, 64),
        v=torch.empty(1, 2, 64, 64),
        cu_seqlens_q=torch.tensor([0, 5], dtype=torch.int32),
        max_seqlen_q=5,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
    )

    assert calls[0]["max_seqlen_q"] == 6


@pytest.mark.parametrize('mode',('eligible','decode','fp8','capacity'))
def test_opt_in_prefill_composition_keeps_decode_fp8_and_capacity_fallbacks(monkeypatch,mode):
    flash=load_flash_attention(monkeypatch)
    from hcu_vllm_das.attention import prefill_gather
    impl=make_impl(flash)
    impl._prefill_gather_enabled=True
    calls=[]
    monkeypatch.setattr(flash,'_vendor_varlen_func',lambda:lambda **kw:calls.append(('vendor',kw)))
    monkeypatch.setattr(prefill_gather,'run',lambda vendor,kw,layout,bound,cuk:calls.append(('gather',kw)))
    nq=1 if mode=='decode' else 4
    if mode=='fp8':
        impl.kv_cache_dtype='fp8_e5m2'
        scales=ModuleType('hcu_vllm_das.attention.e5m2_scales')
        scales.run_e5m2_attention=lambda vendor,kw:calls.append(('fp8',kw))
        monkeypatch.setitem(sys.modules,scales.__name__,scales)
    cache_dtype=torch.uint8 if mode=='fp8' else torch.bfloat16
    impl._run_flash_attention(q=torch.empty(nq,4,64,dtype=torch.bfloat16),
        out=torch.empty(nq,4,64,dtype=torch.bfloat16),
        k=torch.empty(1,2,64,64,dtype=cache_dtype),v=torch.empty(1,2,64,64,dtype=cache_dtype),
        cu_seqlens_q=torch.tensor([0,nq],dtype=torch.int32),
        seqused_k=torch.tensor([64],dtype=torch.int32),max_seqlen_q=nq,
        max_seqlen_k=262145 if mode=='capacity' else 64,
        block_table=torch.zeros((1,1),dtype=torch.int32))
    assert len(calls)==1
    assert calls[0][0]==('gather' if mode=='eligible' else 'fp8' if mode=='fp8' else 'vendor')
    assert calls[0][1]['max_seqlen_q']==(5 if mode in ('capacity','fp8') else nq)


@pytest.mark.parametrize("query_len", (1, 3, 16))
def test_e5m2_paged_descale_adapter_handles_decode_and_prefill(monkeypatch, query_len):
    flash = load_flash_attention(monkeypatch)
    calls = []
    adapter = ModuleType("hcu_vllm_das.attention.e5m2_scales")
    adapter.run_e5m2_attention = lambda vendor, kwargs: calls.append(
        ("descale", kwargs)
    )
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    monkeypatch.setattr(
        flash,
        "_vendor_varlen_func",
        lambda: lambda **kwargs: calls.append(("native", kwargs)),
    )
    impl = make_impl(flash, kv_cache_dtype="fp8_e5m2")
    impl._run_flash_attention(
        q=torch.empty(query_len, 4, 64),
        k=torch.empty(1, 2, 64, 64, dtype=torch.uint8),
        v=torch.empty(1, 2, 64, 64, dtype=torch.uint8),
        cu_seqlens_q=torch.tensor([0, query_len], dtype=torch.int32),
        max_seqlen_q=query_len,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
    )
    assert len(calls) == 1
    assert calls[0][0] == "descale"
    assert calls[0][1]["k"].dtype == torch.float8_e5m2


def _e5m2_graph_case(
    monkeypatch, rows, pages_per_seq, *, query_len=4, capturing=True, layout="LBHNC", cap=None,
):
    flash = load_flash_attention(monkeypatch, kv_cache_layout=layout)
    if cap is not None:
        config = flash.get_current_vllm_config_or_none()
        config.model_config = SimpleNamespace(max_model_len=cap)
        monkeypatch.setattr(flash, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(flash, "_capturing_on_device", lambda key: capturing)
    calls = []
    scales = ModuleType("hcu_vllm_das.attention.e5m2_scales")
    scales.run_e5m2_attention = lambda vendor, kw: calls.append(("vendor", kw))
    monkeypatch.setitem(sys.modules, scales.__name__, scales)
    ops = ModuleType("vllm.v1.attention.ops.triton_unified_attention")
    ops.unified_attention = lambda **kw: calls.append(("paged", kw))
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    kv = ModuleType("vllm.v1.kv_cache_interface")
    quant_mode = object()
    kv.KVQuantMode = SimpleNamespace(FP8_PER_TENSOR=quant_mode, NONE=0)
    monkeypatch.setitem(sys.modules, kv.__name__, kv)

    impl = make_impl(flash, kv_cache_dtype="fp8_e5m2")
    query = torch.empty((rows * query_len, 12, 64), dtype=torch.bfloat16)
    output = torch.empty_like(query)
    table = torch.arange(rows * pages_per_seq, dtype=torch.int32).view(rows, pages_per_seq)
    shape = (1, 1, 64, 64) if layout == "LBHNC" else (1, 64, 1, 64)
    key, value = (torch.zeros(shape, dtype=torch.uint8) for _ in range(2))
    k_descale, v_descale = torch.tensor(0.5), torch.tensor(0.25)
    kwargs = dict(
        q=query, k=key, v=value, out=output, block_table=table,
        cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int32) * query_len,
        seqused_k=torch.full((rows,), 64, dtype=torch.int32),
        max_seqlen_q=query_len, max_seqlen_k=64, softmax_scale=0.125,
        causal=True, alibi_slopes=None, window_size=(-1, -1), softcap=0.0,
        q_descale=None, k_descale=k_descale, v_descale=v_descale,
    )
    return impl, kwargs, calls, quant_mode


@pytest.mark.parametrize("layout", ["LBHNC", "LBNHC"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("width,capture,expected", [
    (129, True, "paged"), (128, True, "native"), (129, False, "native"),
])
def test_dense_graph_limits_total_gather(monkeypatch, layout, dtype, width, capture, expected):
    impl, kwargs, calls, _ = _e5m2_graph_case(
        monkeypatch, 2, width, capturing=capture, layout=layout,
    )
    impl.kv_cache_dtype = "auto"
    for name in ("q", "out", "k", "v"):
        kwargs[name] = kwargs[name].to(dtype)
    kwargs.update(k_descale=None, v_descale=None)
    flash = sys.modules[impl.__class__.__module__]
    monkeypatch.setattr(flash, "_run_vendor_varlen", lambda **kw: calls.append(("native", kw)))
    result = impl._run_flash_attention(**kwargs)
    (path, used), = calls
    assert path == expected
    if expected == "paged":
        assert result is kwargs["out"]
        assert used["kv_quant_mode"] == 0
        assert used["k"].shape == (1, 64, 1, 64)
        assert used["k"].data_ptr() == kwargs["k"].data_ptr()
        assert used["block_table"] is kwargs["block_table"]
        assert used["seqused_k"] is kwargs["seqused_k"]


@pytest.mark.parametrize(
    "query_len,pages_per_seq,capturing,layout,should_route",
    (
        (4, 129, True, "LBHNC", True),  # Two contexts exceed the total 16K workspace.
        (4, 129, True, "LBNHC", True),
        (4, 128, True, "LBHNC", False),
        (4, 129, False, "LBHNC", False),
        (1, 2048, True, "LBHNC", False),
    ),
)
def test_e5m2_long_graph_uses_paged_kernel(
    monkeypatch, query_len, pages_per_seq, capturing, layout, should_route,
):
    impl, kwargs, calls, quant_mode = _e5m2_graph_case(
        monkeypatch, 2, pages_per_seq, query_len=query_len, capturing=capturing, layout=layout,
    )
    result = impl._run_flash_attention(**kwargs)
    (path, used), = calls
    assert path == ("paged" if should_route else "vendor")
    if should_route:
        assert result is kwargs["out"]
        assert used["k"].shape == used["v"].shape == (1, 64, 1, 64)
        assert used["k"].dtype == used["v"].dtype == torch.float8_e5m2
        assert used["k"].data_ptr() == kwargs["k"].data_ptr()
        assert used["block_table"] is kwargs["block_table"]
        assert used["max_seqlen_q"] == query_len
        assert used["k_descale"] is kwargs["k_descale"] and used["v_descale"] is kwargs["v_descale"]
        assert used["kv_quant_mode"] is quant_mode


@pytest.mark.parametrize("rows,pages,cap,columns,layout", (
    (1, 272, 16384, 256, "LBHNC"),
    (2, 129, 8191, 128, "LBNHC"),  # Round up before checking the total workspace.
))
def test_e5m2_graph_trims_only_padding_for_vendor(monkeypatch, rows, pages, cap, columns, layout):
    impl, kwargs, calls, _ = _e5m2_graph_case(monkeypatch, rows, pages, cap=cap, layout=layout)
    kwargs["max_seqlen_k"] = cap
    table = kwargs["block_table"].clone()
    impl._run_flash_attention(**kwargs)
    (path, used), = calls
    assert path == "vendor" and used["max_seqlen_k"] == cap
    assert used["block_table"].is_contiguous()
    torch.testing.assert_close(used["block_table"], table[:, :columns])
    torch.testing.assert_close(kwargs["block_table"], table)


@pytest.mark.parametrize("cap,bound,change", (
    (8193, 8193, None), (8192, 8191, None), (-1, -1, None), (0, 0, None),
    (True, 1, None), (8192.0, 8192, None), (8192, 8192.0, None),
    (8192, 8192, "cu_seqlens_q"), (8192, 8192, "seqused_k"),
    (8192, 8192, "block_table"), (8192, 8192, "fp16"),
))
def test_e5m2_graph_keeps_paged_fallback_without_safe_bound(monkeypatch, cap, bound, change):
    impl, kwargs, calls, _ = _e5m2_graph_case(monkeypatch, 2, 129, cap=cap)
    kwargs["max_seqlen_k"] = bound
    if change == "block_table":
        kwargs[change] = kwargs[change].unsqueeze(-1)
    elif change == "fp16":
        kwargs["q"] = kwargs["q"].half()
        kwargs["out"] = torch.empty_like(kwargs["q"])
    elif change:
        kwargs[change] = kwargs[change][:-1]
    impl._run_flash_attention(**kwargs)
    (path, used), = calls
    assert path == "paged" and used["block_table"] is kwargs["block_table"]


@pytest.mark.parametrize(
    ("max_seqlen_q", "query_tokens", "batch_size", "has_block_table"),
    (
        (1, 1, 1, True),
        (16, 16, 1, True),
        (5, 9, 2, True),
        (5, 5, 1, False),
    ),
)
def test_varlen_boundary_preserves_non_rectangular_or_non_paged_shapes(
    monkeypatch,
    max_seqlen_q,
    query_tokens,
    batch_size,
    has_block_table,
):
    flash = load_flash_attention(monkeypatch)
    calls = []
    monkeypatch.setattr(
        flash,
        "_vendor_varlen_func",
        lambda: lambda **kwargs: calls.append(kwargs),
    )
    impl = make_impl(flash)

    impl._run_flash_attention(
        q=torch.empty(query_tokens, 4, 64),
        k=torch.empty(1, 2, 64, 64),
        v=torch.empty(1, 2, 64, 64),
        cu_seqlens_q=torch.arange(
            batch_size + 1,
            dtype=torch.int32,
        ),
        max_seqlen_q=max_seqlen_q,
        block_table=(
            torch.zeros((batch_size, 1), dtype=torch.int32) if has_block_table else None
        ),
    )

    assert calls[0]["max_seqlen_q"] == max_seqlen_q


@pytest.mark.parametrize("name", ("dynamic_causal", "mask_mod", "aux_tensors"))
def test_varlen_boundary_rejects_active_fa4_options(monkeypatch, name):
    flash = load_flash_attention(monkeypatch)
    monkeypatch.setattr(
        flash,
        "_vendor_varlen_func",
        lambda: pytest.fail("vendor must not run"),
    )
    impl = make_impl(flash)

    with pytest.raises(NotImplementedError, match=name):
        impl._run_flash_attention(q="q", k="k", v="v", **{name: object()})


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16, torch.uint8))
def test_m3_mixed_attention_page_selection(monkeypatch, dtype):
    """Exercise Core's actual selector against dense and sparse contracts."""
    import __future__

    flash = load_flash_attention(monkeypatch)
    root = Path(os.environ["VLLM_TARGET_ROOT"])
    source = root / "vllm/v1/worker/utils.py"
    definitions = [node for node in ast.parse(source.read_text()).body
                   if isinstance(node, ast.FunctionDef)
                   and node.name in {"_block_size_is_supported", "select_common_block_size"}]
    namespace = {"MultipleOf": type("MultipleOf", (), {})}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source),
                 "exec", flags=__future__.annotations.compiler_flag), namespace)

    class SparseBackend:
        @classmethod
        def get_supported_kernel_block_sizes(cls, spec=None):
            return [128]

        @classmethod
        def get_name(cls):
            return "MINIMAX_M3_SPARSE"

    monkeypatch.setattr(flash, "get_current_vllm_config_or_none", lambda: SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(
            model_type="minimax_m3_vl", architectures=["MiniMaxM3SparseForConditionalGeneration"]))))
    spec = SimpleNamespace(dtype=dtype)
    backend = flash.HcuFlashAttentionBackend
    monkeypatch.setattr(backend, "get_name", classmethod(lambda cls: "FLASH_ATTN"), raising=False)
    assert backend.get_supported_kernel_block_sizes() == [64]
    if dtype == torch.bfloat16:
        assert namespace["select_common_block_size"](
            128, [backend, SparseBackend, SparseBackend], [spec, spec, spec]) == 128
    else:
        assert backend.get_supported_kernel_block_sizes(spec) == [64]
        with pytest.raises(ValueError, match="No common block size"):
            namespace["select_common_block_size"](
                128, [backend, SparseBackend], [spec, spec])


@pytest.mark.parametrize("layout", ("LBHNC", "LBNHC"))
@pytest.mark.parametrize("max_q", (1, 8, 32))
def test_bf16_128_pages_use_bounded_gather(monkeypatch, layout, max_q):
    flash = load_flash_attention(monkeypatch, kv_cache_layout=layout)
    impl = make_impl(flash, kv_cache_dtype="bfloat16")
    calls = []
    vendor = lambda **kwargs: None
    monkeypatch.setattr(flash, "_vendor_varlen_func", lambda: vendor)
    module = ModuleType("hcu_vllm_das.attention.e4m3_attention")
    marker = object()
    def gather(fn, kwargs):
        calls.append((fn, kwargs))
        return marker
    module._prefill = gather
    monkeypatch.setitem(sys.modules, module.__name__, module)
    shape = (2, 1, 128, 128) if layout == "LBHNC" else (2, 128, 1, 128)
    key = torch.zeros(shape, dtype=torch.bfloat16)
    arguments = dict(q=torch.zeros((max_q, 8, 128), dtype=torch.bfloat16),
                     k=key, v=key, block_table=torch.zeros((1, 1), dtype=torch.int32),
                     max_seqlen_q=max_q, cu_seqlens_q=torch.tensor([0, max_q]))
    assert impl._run_flash_attention(**arguments) is marker
    assert calls[0][0] is vendor
    assert calls[0][1]["k"] is key
    assert calls[0][1]["layout"] == ("bhsd" if layout == "LBHNC" else "bshd")


@pytest.mark.parametrize("model_type,architectures", [
    ("qwen3", ["Qwen3ForCausalLM"]),
    ("minimax_m3_vl", ["OtherModel"]),
    ("other", ["MiniMaxM3SparseForConditionalGeneration"]),
])
def test_non_m3_bf16_retains_64_token_kernel(monkeypatch, model_type, architectures):
    flash = load_flash_attention(monkeypatch)
    monkeypatch.setattr(flash, "get_current_vllm_config_or_none", lambda: SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(
            model_type=model_type, architectures=architectures))))
    assert flash.HcuFlashAttentionBackend.get_supported_kernel_block_sizes(
        SimpleNamespace(dtype=torch.bfloat16)) == [64]
    monkeypatch.setattr(flash, "get_current_vllm_config_or_none", lambda: None)
    assert flash.HcuFlashAttentionBackend.get_supported_kernel_block_sizes(
        SimpleNamespace(dtype=torch.bfloat16)) == [64]


class _CoreBuilder:
    support = SimpleNamespace(ALWAYS=object(), UNIFORM_BATCH=object(), NEVER=object())

    def __init__(self, spec, names, config, device):
        self.reorder_batch_threshold = None

    @classmethod
    def get_cudagraph_support(cls, config, spec):
        return config.graph_support

    def _init_reorder_batch_threshold(self, reorder_batch_threshold):
        self.reorder_batch_threshold = reorder_batch_threshold

    def build(self, prefix, common, fast_build=False):
        return SimpleNamespace(**vars(common.result))


def _mixed_backend(monkeypatch, layout="LBNHC"):
    flash = load_flash_attention(monkeypatch, kv_cache_layout=layout)
    core = sys.modules["vllm.v1.attention.backends.flash_attn"]
    api = sys.modules["vllm.v1.attention.backend"]
    core.FlashAttentionMetadataBuilder = _CoreBuilder
    core.FlashAttentionBackend.get_builder_cls = staticmethod(lambda: _CoreBuilder)
    api.AttentionCGSupport = _CoreBuilder.support
    monkeypatch.delitem(sys.modules, "hcu_vllm_das.attention.mixed_pd", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_FLASH_ATTN_SPLIT_PD", "1")
    config = SimpleNamespace(
        graph_support=_CoreBuilder.support.ALWAYS,
        speculative_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
    )
    spec = SimpleNamespace(head_size=256, dtype=torch.bfloat16, block_size=1088)
    return flash, config, spec


def _mixed_batch(offsets):
    starts = torch.tensor(offsets, dtype=torch.int32)
    batch = metadata(offsets[-1])
    batch.query_start_loc = starts
    batch.seq_lens = torch.arange(65, 65 + len(offsets) - 1, dtype=torch.int32)
    batch.block_table = torch.arange(len(offsets) * 2 - 2, dtype=torch.int32).view(-1, 2)
    batch.max_query_len = int(starts.diff().max())
    batch.max_seq_len = int(batch.seq_lens.max())
    batch.scheduler_metadata = None
    return SimpleNamespace(
        num_reqs=len(offsets) - 1, query_start_loc_cpu=starts, result=batch
    )


def test_split_pd_builder_and_graph_policy(monkeypatch):
    flash, config, spec = _mixed_backend(monkeypatch)
    backend = flash.HcuFlashAttentionBackend
    monkeypatch.delenv("VLLM_HCU_FLASH_ATTN_SPLIT_PD")
    monkeypatch.delenv("VLLM_HCU_FLASH_PREFILL_GATHER", raising=False)
    assert backend.get_builder_cls() is _CoreBuilder
    monkeypatch.setenv("VLLM_HCU_FLASH_ATTN_SPLIT_PD", "1")
    builder = backend.get_builder_cls()
    group = SimpleNamespace(kv_cache_specs={"other": object(), "full": spec})
    support = _CoreBuilder.support
    assert builder.get_cudagraph_support(config, group) is support.UNIFORM_BATCH
    assert builder(spec, [], config, "cpu").reorder_batch_threshold == 1
    config.graph_support = support.NEVER
    assert builder.get_cudagraph_support(config, spec) is support.NEVER
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setenv("VLLM_HCU_FLASH_PREFILL_GATHER", "1")
    assert backend.get_builder_cls() is _CoreBuilder


def _gather_builder_and_calls(monkeypatch, split):
    flash, config, spec = _mixed_backend(monkeypatch, "LBHNC")
    monkeypatch.setenv("VLLM_HCU_FLASH_PREFILL_GATHER", "1")
    monkeypatch.setenv("VLLM_HCU_FLASH_ATTN_SPLIT_PD", str(int(split)))
    cls = flash.HcuFlashAttentionBackend.get_builder_cls()
    builder = cls(spec, [], config, "cpu")
    if not split:
        assert cls.get_cudagraph_support(config, spec) is _CoreBuilder.support.ALWAYS
        assert builder.reorder_batch_threshold is None

    gathered = []

    def vendor(**kw):
        assert "gather_k_offsets" not in kw
        if "cu_seqlens_k" in kw:
            gathered.append(kw["cu_seqlens_k"])
        return kw["out"]

    ops = SimpleNamespace(cp_gather_cache=lambda *args: None)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", ops)
    monkeypatch.setattr(flash, "_vendor_varlen_func", lambda: vendor)
    return flash, builder, gathered


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("pure", [False, True])
def test_gather_reuses_only_this_batch_and_row_range(monkeypatch, split, pure):
    flash, builder, gathered = _gather_builder_and_calls(monkeypatch, split)
    common = _mixed_batch([0, 2, 7, 7] if pure else [0, 1, 4, 7])
    common.seq_lens_cpu_upper_bound = torch.full((3,), 67, dtype=torch.int32)
    cache = torch.zeros(6, 2, 64, 512, dtype=torch.bfloat16)
    q = torch.zeros(7, 4, 256, dtype=cache.dtype)
    layers = [make_impl(flash, head_size=256, num_kv_heads=2) for _ in range(2)]
    for lengths in ([65, 66, 0 if pure else 67], [65, 12, 0 if pure else 7]):
        # Core reuses the same storage for a new step with different lengths.
        common.result.seq_lens.copy_(torch.tensor(lengths))
        with patch.object(torch, "cumsum", wraps=torch.cumsum) as cumsum:
            meta = builder.build(0, common)
            for layer in layers:
                layer.forward(None, q, None, None, cache, meta, torch.empty_like(q))
            assert cumsum.call_count == 1
        assert gathered[-1] is gathered[-2]
        rows = lengths[1:] if split and not pure else lengths
        assert gathered[-1].tolist() == torch.tensor([0, *rows]).cumsum(0).tolist()
    assert gathered[0] is not gathered[-1]


@pytest.mark.parametrize("case", ["softcap", "alibi", "large_page", "mixed_layers", "oversized"])
def test_gather_only_builds_offsets_for_ranges_used_by_layers(monkeypatch, case):
    flash, builder, gathered = _gather_builder_and_calls(monkeypatch, split=True)
    triton_calls = []
    monkeypatch.setattr(
        flash,
        "_triton_softcap_attention",
        lambda **kw: (triton_calls.append(kw), kw["out"])[1],
    )
    common = _mixed_batch([0, 1, 4, 7])
    if case == "oversized":
        # A suffix would fit, but no layer can split or gather the full batch.
        common.result.max_seq_len = 131072
        common.result.seq_lens[0] = common.result.max_seq_len
        common.seq_lens_cpu_upper_bound = common.result.seq_lens.clone()
    page = 128 if case == "large_page" else 64
    cache = torch.zeros(6, 2, page, 512, dtype=torch.bfloat16)
    q = torch.zeros(7, 4, 256, dtype=cache.dtype)
    first, second = [make_impl(flash, head_size=256, num_kv_heads=2) for _ in range(2)]
    if case in ("alibi", "oversized"):
        first.alibi_slopes = torch.ones(4)
    elif case in ("softcap", "mixed_layers"):
        first.logits_soft_cap = 1.0
    layers = [first]
    if case in ("oversized", "softcap"):
        expected = []
    elif case == "mixed_layers":
        layers.append(second)
        expected = [[0, 66, 133]]
    else:
        expected = [[0, 65, 131, 198]]
    repeats = 10 // len(layers)
    with patch.object(torch, "cumsum", wraps=torch.cumsum) as cumsum:
        meta = builder.build(0, common)
        cumsum.assert_not_called()
        for layer in layers * repeats:
            layer.forward(None, q, None, None, cache, meta, torch.empty_like(q))
        assert cumsum.call_count == len(expected)
    assert [cu.tolist() for cu in gathered] == expected * repeats
    if case in ("softcap", "mixed_layers"):
        assert len(triton_calls) == repeats
        assert all(call["softcap"] == 1.0 for call in triton_calls)


@pytest.mark.parametrize("case", ["capture", "fast", "prefix", "spec", "fp8", "decode", "capacity"])
def test_gather_skips_offset_preparation(monkeypatch, case):
    flash, config, spec = _mixed_backend(monkeypatch)
    monkeypatch.setenv("VLLM_HCU_FLASH_PREFILL_GATHER", "1")
    if case == "spec":
        config.speculative_config = object()
    if case == "fp8":
        spec.dtype = torch.uint8
    builder = flash.HcuFlashAttentionBackend.get_builder_cls()(spec, [], config, "cpu")
    common = _mixed_batch([0, 1, 2] if case == "decode" else [0, 1, 6])
    if case == "capacity":
        common.result.max_seq_len = 262145
    if case == "capture":
        meta = builder.build_for_cudagraph_capture(common)
    else:
        meta = builder.build(int(case == "prefix"), common, case == "fast")
    assert getattr(meta, "_hcu_gather_k_offsets", None) is None
    split = getattr(meta, "_hcu_mixed_pd", None)
    assert split is None or split.prefill_k_offsets is None


@pytest.mark.parametrize("case", [
    "d128", "fp8", "window", "pcp", "dcp", "spec", "prefix", "fast_build",
    "capture", "noncausal", "scheduler", "padding", "decode", "prefill",
    "empty", "interleaved", "bad_origin",
])
def test_split_pd_preserves_core_fallbacks(monkeypatch, case):
    flash, config, spec = _mixed_backend(monkeypatch)
    cls = flash.HcuFlashAttentionBackend.get_builder_cls()
    offsets = {
        "decode": [0, 1, 2], "prefill": [0, 2, 5], "empty": [0, 1, 6, 6],
        "interleaved": [0, 1, 5, 6], "bad_origin": [1, 2, 6],
    }.get(case, [0, 1, 6])
    common = _mixed_batch(offsets)
    if case == "d128":
        spec.head_size = 128
    elif case == "fp8":
        spec.dtype = torch.uint8
    elif case == "window":
        spec.sliding_window = 64
    elif case == "spec":
        config.speculative_config = object()
    elif case == "pcp":
        config.parallel_config.prefill_context_parallel_size = 2
    elif case == "dcp":
        config.parallel_config.decode_context_parallel_size = 2
    elif case == "noncausal":
        common.result.causal = False
    elif case == "scheduler":
        common.result.scheduler_metadata = torch.ones(1)
    elif case == "padding":
        common.result.num_actual_tokens += 1
    builder = cls(spec, [], config, "cpu")
    if case == "capture":
        result = builder.build_for_cudagraph_capture(common)
    else:
        result = builder.build(int(case == "prefix"), common, case == "fast_build")
    assert getattr(result, "_hcu_mixed_pd", None) is None


@pytest.mark.parametrize("layout", ["LBNHC", "LBHNC"])
@pytest.mark.parametrize("case", ["mixed", "large_page", "softcap", "alibi", "dtype"])
def test_split_pd_slices_only_real_rows_and_keeps_shared_cache(monkeypatch, layout, case):
    flash, config, spec = _mixed_backend(monkeypatch, layout)
    builder = flash.HcuFlashAttentionBackend.get_builder_cls()(spec, [], config, "cpu")
    common = _mixed_batch([0, 1, 2, 7, 10])
    batch = builder.build(0, common)
    impl = make_impl(flash, head_size=256, num_kv_heads=2, kv_sharing_target_layer_name="producer")
    if case == "softcap":
        impl.logits_soft_cap = 1.0
    if case == "alibi":
        impl.alibi_slopes = torch.ones(4)
    page = 128 if case == "large_page" else 64
    dtype = torch.float16 if case == "dtype" else torch.bfloat16
    cache = torch.zeros(8, 2, page, 512, dtype=dtype)
    if layout == "LBNHC":
        cache = cache.transpose(1, 2).contiguous().transpose(1, 2)
    q = torch.zeros(12, 4, 256, dtype=torch.bfloat16)
    out = torch.full_like(q, -1)
    calls = []

    def record(**kw):
        calls.append(kw)
        assert kw["k"].data_ptr() == cache.data_ptr()
        assert kw["v"].storage_offset() == page * 2 * 256
        kw["out"].fill_(len(calls))

    monkeypatch.setattr(impl, "_run_flash_attention", record)
    assert impl.forward(None, q, None, None, cache, batch, out) is out
    assert torch.all(out[10:] == -1)
    if case != "mixed":
        assert len(calls) == 1 and calls[0]["block_table"] is batch.block_table
        return
    assert [call["max_seqlen_q"] for call in calls] == [1, 5]
    assert torch.all(out[:2] == 1) and torch.all(out[2:10] == 2)
    for call, rows, offsets in (
        (calls[0], slice(2), [0, 1, 2]), (calls[1], slice(2, 4), [0, 5, 8])
    ):
        assert call["cu_seqlens_q"].tolist() == offsets
        torch.testing.assert_close(call["block_table"], batch.block_table[rows])
        torch.testing.assert_close(call["seqused_k"], batch.seq_lens[rows])


@pytest.mark.parametrize("layout", ["LBNHC", "LBHNC"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "lengths,bounds,max_k,capacity",
    [
        ([2], [2], 2, 256),
        ([514], [514], 514, 768),
        ([514, 3], [520, 3], 520, 778),
        ([3, 514], [3, 514], 514, 772),
        ([767, 257], [767, 257], 767, 1279),  # 1024 valid tokens, full 255-token tail
        ([514, 514], [514, 514], 514, 1282),  # Never grow the old capacity.
        ([4096, 3, 2], [4096, 3, 2], 4096, 4356),
        ([87382, 3, 2], [87382, 3, 2], 87382, None),  # Keep original admission.
        ([2], None, 131072, None),
        ([514], [1], 131072, None),
    ],
)
def test_split_pd_bounds_prefill_gather(
    monkeypatch, layout, dtype, lengths, bounds, max_k, capacity
):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_FLASH_PREFILL_GATHER", "1")
    flash, config, spec = _mixed_backend(monkeypatch, layout)
    spec.dtype = dtype
    builder = flash.HcuFlashAttentionBackend.get_builder_cls()(spec, [], config, "cpu")
    common = _mixed_batch([0, 1, 2, *range(4, 4 + 2 * len(lengths), 2)])
    batch = common.result
    batch.seq_lens = torch.tensor([131072, 64, *lengths], dtype=torch.int32)
    batch.max_seq_len = 131072
    batch.block_table = torch.zeros(common.num_reqs, 2048, dtype=torch.int32)
    if bounds is not None:
        # Neither the long decode nor trailing graph padding belongs to prefill.
        common.seq_lens_cpu_upper_bound = torch.tensor(
            [131072, 64, *bounds, 131072], dtype=torch.int32
        )
    meta = builder.build(0, common)
    impl = make_impl(flash, head_size=256, num_kv_heads=2)
    cache = torch.ones(1, 2, 64, 512, dtype=dtype)
    if layout == "LBNHC":
        cache = cache.transpose(1, 2).contiguous().transpose(1, 2)
    q = torch.zeros(batch.num_actual_tokens + 2, 4, 256, dtype=dtype)
    out = torch.full_like(q, -1)
    calls = []

    def gather(src, dst, table, cu, rows):
        assert rows == len(lengths)
        dst[: int(cu[-1])].copy_(src[0, 0])

    def vendor(**kw):
        assert "total_k_bound" not in kw
        calls.append(kw)
        return kw["out"].fill_(len(calls))

    ops = SimpleNamespace(cp_gather_cache=gather)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", ops)
    monkeypatch.setattr(flash, "_vendor_varlen_func", lambda: vendor)
    assert impl.forward(None, q, None, None, cache, meta, out) is out
    decode, prefill = calls
    assert decode["max_seqlen_k"] == 131072 and "block_table" in decode
    assert prefill["max_seqlen_k"] == max_k
    assert torch.all(out[:2] == 1) and torch.all(out[2:-2] == 2)
    assert torch.all(out[-2:] == -1)
    if capacity is None:
        assert "block_table" in prefill and "cu_seqlens_k" not in prefill
        return
    expected = torch.tensor([0, *lengths]).cumsum(0)
    assert prefill["cu_seqlens_k"].tolist() == expected.tolist()
    for name in ("k", "v"):
        assert prefill[name].shape == (capacity, 2, 256)
        assert torch.all(prefill[name][: sum(lengths)] == 1)
        assert torch.count_nonzero(prefill[name][sum(lengths) :]) == 0


@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "fp8_e5m2", "fp8_e4m3"])
@pytest.mark.parametrize("kind", ["encoder_only", "decoder"])
@pytest.mark.parametrize("positional", [True, False])
def test_validate_encoder_kv_matches_constructor(monkeypatch, dtype, kind, positional):
    flash = load_flash_attention(monkeypatch)
    backend = flash.HcuFlashAttentionBackend
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.flash_activation",
                        SimpleNamespace(require_published=lambda cls: None))

    def validate(cls, head_size, dtype, kv_cache_dtype, block_size, use_mla, has_sink,
                 use_sparse, use_mm_prefix, use_per_head_quant_scales, device_capability, attn_type):
        return ["native reason"]

    monkeypatch.setattr(flash.FlashAttentionBackend, "validate_configuration",
                        classmethod(validate), raising=False)
    args = (128, torch.bfloat16, dtype, 64, False, False, False, False, False, None)
    if positional:
        reasons = backend.validate_configuration(*args, kind)
    else:
        reasons = backend.validate_configuration(*args[:2], kv_cache_dtype=dtype, block_size=64,
            use_mla=False, has_sink=False, use_sparse=False, use_mm_prefix=False,
            use_per_head_quant_scales=False, device_capability=None, attn_type=kind)
    assert reasons[0] == "native reason"
    if kind == "encoder_only" and dtype.startswith("fp8"):
        assert any("encoder" in reason for reason in reasons)
    else:
        assert reasons == ["native reason"]
