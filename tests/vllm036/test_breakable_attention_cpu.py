# SPDX-License-Identifier: Apache-2.0
"""Check split points on the installed Core and effective Plugin hooks."""
from importlib import import_module
from inspect import Parameter, signature
from types import SimpleNamespace

import pytest

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode
from vllm.forward_context import override_forward_context
from vllm.plugins import load_general_plugins

_GDN = "vllm.model_executor.layers.mamba.gdn."
_QWEN = _GDN + "qwen_gdn_linear_attn"


@pytest.mark.parametrize(("module", "entry"), [
    ("vllm.model_executor.models.bailing_moe_v3", "BailingMoeV3KimiDeltaAttention._forward"),
    ("vllm.model_executor.layers.mamba.linear.bailing_linear_attn", "linear_attention"),
    (_GDN + "kimi_gdn_linear_attn", "KimiGatedDeltaNetAttention._forward"),
    ("vllm.models.kimi_k3.amd.kda", "KimiK3DeltaAttention._forward"),
    (_GDN + "olmo_gdn_linear_attn", "olmo_hybrid_gdn_full_forward"),
    (_QWEN, "qwen_gdn_attention_core"),
    (_QWEN, "qwen_gdn_attention_core_fused_norm_rocm"),
    (_QWEN, "qwen_gdn_attention_core_fused_norm_packed"),
    ("hcu_vllm_das.models.ling_csa.csa", "LingCSAIndexer._forward_eager"),
])
def test_dynamic_prefill_registers_replay_boundary(monkeypatch, module, entry):
    load_general_plugins()
    fn = import_module(module)
    if module == "vllm.model_executor.models.bailing_moe_v3":
        from tests.vllm036.ling_csa_utils import bind_ling

        fn = bind_ling(monkeypatch, fn)
    for name in entry.split("."):
        fn = getattr(fn, name)
    # Stop before any model math. A missing boundary enters the real kernel
    # instead of recording a callback and must fail even on a CPU runner.
    callbacks = []
    capture = SimpleNamespace(_capturing=True, add_eager=callbacks.append)
    monkeypatch.setattr(BreakableCUDAGraphCapture, "current", lambda: capture)
    inputs = {p.name: object() for p in signature(fn).parameters.values()
              if p.default is Parameter.empty}
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE)
    with override_forward_context(ctx):
        fn(**inputs)
    assert len(callbacks) == 1 and callable(callbacks[0])


def test_bailing_kda_full_decode_keeps_graph(monkeypatch):
    load_general_plugins()
    from tests.vllm036.ling_csa_utils import bind_ling

    bound = bind_ling(monkeypatch, import_module("vllm.model_executor.models.bailing_moe_v3"))

    capture = SimpleNamespace(_capturing=True, add_eager=lambda _: pytest.fail("FULL split"))
    monkeypatch.setattr(BreakableCUDAGraphCapture, "current", lambda: capture)
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL, attn_metadata=None)
    with override_forward_context(ctx):
        bound.BailingMoeV3KimiDeltaAttention._forward(object(), *([None] * 6))
