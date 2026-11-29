# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import ast
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("arch", "expected"),
    [
        ("gfx938", True),
        ("gfx946", True),
        ("gfx936", False),
        ("gfx92a", False),
        ("gfx950", False),
        ("", False),
    ],
)
def test_hcu_fp8_capability_is_architecture_specific(arch, expected):
    """Execute the platform query without initializing the GPU runtime."""
    path = Path(__file__).resolve().parents[2] / "vllm_hcu/platforms/hcu.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    platform_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "HCUPlatform"
    )
    method = next(
        node
        for node in platform_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "supports_fp8"
    )
    namespace = {
        "on_gfx938": lambda: arch == "gfx938",
        "_get_gcn_arch_name": lambda: arch,
    }
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    platform = type("HCUPlatform", (), {"supports_fp8": namespace["supports_fp8"]})

    assert platform.supports_fp8() is expected


@pytest.mark.parametrize(
    ("arch", "decoder_first", "vision_backend", "gdn"),
    [
        ("gfx946", "TRITON_ATTN", "TORCH_SDPA", "triton"),
        ("gfx938", "FLASH_ATTN", "FLASH_ATTN", "hcu-aiter"),
    ],
)
def test_qwen_attention_routing_by_arch(
    monkeypatch, arch, decoder_first, vision_backend, gdn
):
    from types import SimpleNamespace

    import torch
    from vllm_hcu.patch.worker.op_opt import _gdn_backend as gdn_backend
    from vllm_hcu.platforms import hcu

    monkeypatch.setattr(hcu, "_get_gcn_arch_name", lambda: arch)
    monkeypatch.setattr(hcu, "flash_attn_triton_available", lambda: True)
    monkeypatch.setattr(hcu, "register_attention_backends", lambda: None)
    monkeypatch.setattr(hcu, "_use_triton_mla_master_fallback", lambda _: False)
    monkeypatch.setattr(gdn_backend, "_prefill_requested", None)
    monkeypatch.delenv("VLLM_HCU_GDN_DECODE_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    selector = SimpleNamespace(use_mla=False, use_sparse=False, _asdict=lambda: {})

    def valid_backend():
        return SimpleNamespace(validate_configuration=lambda **_: [])

    for backend in (hcu.AttentionBackendEnum.TRITON_ATTN, hcu.AttentionBackendEnum.FLASH_ATTN):
        monkeypatch.setattr(backend, "get_class", valid_backend)
    platform = hcu.HCUPlatform
    valid, _ = platform.get_valid_backends(
        device_capability=None, attn_selector_config=selector
    )
    assert min(valid, key=lambda choice: choice[1])[0].name == decoder_first
    assert platform.get_vit_attn_backend(128, torch.bfloat16).name == vision_backend
    explicit = hcu.AttentionBackendEnum.FLASH_ATTN
    assert platform.get_vit_attn_backend(128, torch.bfloat16, explicit) is explicit

    config = SimpleNamespace(additional_config={})
    assert gdn_backend.record_prefill_backend(config) == gdn
    assert gdn_backend.requested_backend("prefill") == gdn
    assert gdn_backend.requested_backend("decode") == gdn
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", "hcu-aiter")
    assert gdn_backend.requested_backend("decode") == "hcu-aiter"
