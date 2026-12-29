# SPDX-License-Identifier: Apache-2.0
"""BF16 QSA reader routing through Core's sparse attention call."""

from importlib.machinery import ModuleSpec
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize("heads", [8, 12, 16])
@pytest.mark.parametrize(
    ("rows", "dtype", "supported", "reader_available", "output_layout", "use_vendor"),
    [
        (512, torch.bfloat16, True, True, "standard", True),
        (511, torch.bfloat16, True, True, "standard", False),
        (512, torch.bfloat16, False, True, "standard", False),
        (512, torch.bfloat16, True, False, "standard", False),
        (512, torch.uint8, True, True, "standard", False),
        (512, torch.bfloat16, True, True, "strided", False),
    ],
)
def test_bf16_qsa_reader_uses_native_only_on_supported_batches(
    monkeypatch, rows, dtype, supported, reader_available, output_layout, use_vendor, heads,
):
    from hcu_vllm_das.attention import qwen4_qsa_bf16 as provider

    q = torch.empty((rows, heads, 256), dtype=torch.bfloat16)
    kv = torch.empty((2, 3200, 1, 512), dtype=dtype)
    key, value = kv.split(256, dim=-1)
    indices = torch.empty((rows, 2051), dtype=torch.int32)
    block_table = torch.empty((1, 2), dtype=torch.int32)
    token_to_req = torch.empty(rows, dtype=torch.int32)
    out = (
        torch.empty_like(q) if output_layout == "standard"
        else torch.empty((rows, heads, 512), dtype=q.dtype)[..., ::2]
    )
    vendor = Mock(return_value=out)
    core = Mock(return_value=out)
    monkeypatch.setattr(provider, "_supports_reader", lambda _device: supported)
    monkeypatch.setattr(
        provider, "_load_native_reader", lambda: vendor if reader_available else None,
    )
    monkeypatch.setattr(provider.ops, "qsa_sparse_paged_attention", core)
    provider.install()
    installed = provider.ops.qsa_sparse_paged_attention
    provider.install()
    assert provider.ops.qsa_sparse_paged_attention is installed

    args = (q, key, value, indices, block_table, token_to_req, out)
    assert installed(*args) is out
    if use_vendor and heads in (8, 12):
        vendor.assert_called_once_with(*args)
        core.assert_not_called()
    else:
        core.assert_called_once_with(*args)
        vendor.assert_not_called()

    # A previously selected reader must still respect rollback.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    vendor.reset_mock()
    core.reset_mock()
    assert installed(*args) is out
    core.assert_called_once_with(*args)
    vendor.assert_not_called()


@pytest.mark.parametrize("arch,expected", [
    ("gfx928", True), ("gfx92a", True), ("gfx936", True),
    ("gfx938:sramecc+:xnack-", True), ("gfx946", True),
    ("gfx950", False), ("gfx92a0", False), ("", False),
])
def test_bf16_reader_architecture(monkeypatch, arch, expected):
    from hcu_vllm_das.attention import qwen4_qsa_bf16 as provider

    props = Mock(gcnArchName=arch)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    supports = provider._supports_reader.__wrapped__
    assert supports(torch.device("cuda:0")) is expected
    assert not supports(torch.device("cpu"))


def test_bf16_qsa_reader_rejects_callable_stubs(monkeypatch):
    from hcu_adapter._base import LibStubFinder
    from hcu_vllm_das.attention import qwen4_qsa_bf16 as provider

    finder = LibStubFinder("flash_attn")
    for name in ("flash_attn", "flash_attn.flash_attn_interface"):
        spec = ModuleSpec(name, finder, is_package=True)
        monkeypatch.setitem(sys.modules, name, finder.create_module(spec))
    provider._load_native_reader.cache_clear()
    try:
        assert provider._load_native_reader() is None

        wrapper = Mock()
        package = ModuleType("flash_attn")
        package.sparse_gqa_paged_attn_func = wrapper
        interface = ModuleType("flash_attn.flash_attn_interface")
        interface.flash_attn_cuda = ModuleType("flash_attn_2_cuda")
        interface.flash_attn_cuda.sparse_gqa_paged_attention = Mock()
        monkeypatch.setitem(sys.modules, package.__name__, package)
        monkeypatch.setitem(sys.modules, interface.__name__, interface)
        provider._load_native_reader.cache_clear()
        assert provider._load_native_reader() is wrapper
    finally:
        provider._load_native_reader.cache_clear()
