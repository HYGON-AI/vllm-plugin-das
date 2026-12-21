# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das import qwen4_new_kernels as kernels
from hcu_vllm_das import qwen4_skinny_lm_head as skinny


def test_master_veto(monkeypatch):
    from hcu_vllm_das import qwen4_aiter_ops, qwen4_fast_metadata
    from hcu_vllm_das.attention import qwen4_qsa

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_PREPARE", "flash_attn")
    monkeypatch.setenv("VLLM_HCU_QWEN4_HC_TP1", "boltops")
    monkeypatch.setenv("VLLM_HCU_QWEN4_AITER_OPS", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", None)
    assert qwen4_aiter_ops.prebuilt.__wrapped__(
        torch.device("cuda"), "moe_op", "masked_moe_sum", "masked_moe_sum",
        "VLLM_HCU_MASKED_MOE_SUM_LIB",
    ) is None
    assert kernels._load_hc_combine_mix_tp1.__wrapped__() is None
    assert kernels._load_boltops_hc_combine_norm.__wrapped__() is None
    assert kernels._load_gdn_conv_ssm_mtp_decode.__wrapped__() is None
    assert qwen4_qsa._load_e5m2_fused_prepare.__wrapped__() is None
    assert skinny._load_skinny_lm_head_lib.__wrapped__() is None
    assert qwen4_fast_metadata._load_fast_metadata_lib.__wrapped__() is None


def test_gdn_aot_key_tracks_resolved_provider(monkeypatch):
    from vllm import envs
    from vllm.compilation.caching import aot_compile_hash_factors

    monkeypatch.delenv("VLLM_GDN_DECODE_KERNEL", raising=False)
    monkeypatch.delenv("VLLM_HCU_GDN_DECODE_BACKEND", raising=False)
    config = SimpleNamespace(compute_hash=lambda: "same-model")
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    monkeypatch.setattr(envs, "VLLM_USE_MEGA_AOT_ARTIFACT", False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setitem(sys.modules, "gdn_conv_ssm_mtp_decode", None)
    monkeypatch.setattr(kernels, "_load_gdn_conv_ssm_mtp_decode",
                        kernels._load_gdn_conv_ssm_mtp_decode.__wrapped__)
    monkeypatch.setattr(kernels, "_load_gdn_conv_ssm_mtp_nt", lambda: None)
    monkeypatch.setenv("VLLM_HCU_QWEN4_FUSED_GDN_DECODE", "0")
    assert kernels._resolve_gdn_decode() is None
    core = aot_compile_hash_factors(config)
    monkeypatch.setenv("VLLM_HCU_QWEN4_FUSED_GDN_DECODE", "1")
    assert kernels._resolve_gdn_decode() is None
    assert core == aot_compile_hash_factors(config)
    nt = SimpleNamespace(_hcu_nt=True)
    monkeypatch.setattr(kernels, "_load_gdn_conv_ssm_mtp_nt", lambda: nt)
    assert kernels._resolve_gdn_decode() is nt
    assert core != aot_compile_hash_factors(config)
    for name in ("VLLM_GDN_DECODE_KERNEL", "VLLM_HCU_GDN_DECODE_BACKEND"):
        with monkeypatch.context() as patch:
            patch.setenv(name, "Triton")
            assert kernels._resolve_gdn_decode() is None
            assert kernels._gdn_provider() == "core"


@pytest.fixture
def skinny_processor(monkeypatch):
    from vllm import envs
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    class Processor:
        head_dtype = None
        soft_cap = None
        scale = 1.0

        def _apply_head(self, *args):
            return "core"

        get_top_tokens = _apply_head

    class Model:
        def __init__(self):
            self.logits_processor = Processor()

    for module, name, cls in (
        ("vllm.model_executor.layers.logits_processor", "LogitsProcessor", Processor),
        ("vllm.models.qwen4_exp.amd.model", "Qwen4ExpForCausalLM", Model),
        ("vllm.models.qwen4_exp.amd.mtp", "Qwen4ExpMTP", Model),
    ):
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**{name: cls}))
    monkeypatch.setenv("VLLM_HCU_SKINNY_LM_HEAD", "1")
    monkeypatch.setattr(skinny, "_load_skinny_lm_head_lib", lambda: (1, 2))
    monkeypatch.setattr(skinny, "_register_custom_ops", lambda *args: None)
    monkeypatch.setattr(skinny, "_install_dp2_draft_lockstep_hooks", lambda: None)
    monkeypatch.setattr(torch.ops.hcu_das_qwen4, "skinny_lm_head_gemm",
                        lambda *args: "hip", raising=False)
    monkeypatch.setattr(torch.ops.hcu_das_qwen4, "skinny_lm_head_argmax",
                        lambda *args: (None, "hip"), raising=False)
    skinny.install_skinny_lm_head()
    processor = Model().logits_processor
    head = SimpleNamespace(
        tp_size=1,
        shard_indices=SimpleNamespace(num_org_vocab_padding=0, org_vocab_start_index=0),
        weight=torch.empty((124160, 2048), dtype=torch.bfloat16, device="meta"),
        quant_method=object.__new__(UnquantizedEmbeddingMethod),
    )
    x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(4, 2048),
                        numel=lambda: 8192)

    return processor, head, x


def test_skinny_is_instance_scoped_and_rejects_empty_or_quantized(skinny_processor):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    processor, head, x = skinny_processor

    def check(proc, expected):
        assert proc._apply_head(head, x, None) == expected
        assert proc.get_top_tokens(head, x, None) == expected

    check(type(processor)(), "core")
    check(processor, "hip")
    head.quant_method = object()
    check(processor, "core")
    head.quant_method = object.__new__(UnquantizedEmbeddingMethod)
    x.numel = lambda: 0
    check(processor, "core")
    assert skinny._select_gemm_variant(0, 248320) == 0
    assert skinny._select_argmax_cfg(0, 248320) == (0, 0)


@pytest.mark.parametrize("invariant", [False, True])
def test_skinny_batch_invariant_dispatch(monkeypatch, skinny_processor, invariant):
    from vllm import envs

    processor, head, x = skinny_processor
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", invariant)
    head.weight = torch.empty((248320, 2048), dtype=torch.bfloat16, device="meta")
    x.numel = lambda: x.shape[0] * 2048
    for rows in (16, 17, 32, 33):
        x.shape = (rows, 2048)
        expected = "hip" if not invariant and rows in (17, 33) else "core"
        assert processor._apply_head(head, x, None) == expected
    for rows in (5, 6):
        x.shape = (rows, 2048)
        expected = "hip" if not invariant and rows == 6 else "core"
        assert processor.get_top_tokens(head, x) == expected

    # DP2 reaches the communication probe before the ordinary argmax path.
    calls = []
    comm = SimpleNamespace(can_all_gather=lambda *args: calls.append(args) or False)
    monkeypatch.setattr(skinny, "_DP2_LM_HEAD_COMM", comm)
    monkeypatch.setattr(skinny._TLS, "dp2_lockstep_draft_full", True, raising=False)
    x.reshape = lambda *shape: x
    assert processor.get_top_tokens(head, x) == expected
    assert len(calls) == (0 if invariant else 1)


def test_gdn_nt_workspace_preserves_captured_storage(monkeypatch):
    from torch.multiprocessing.reductions import StorageWeakRef

    monkeypatch.setattr(kernels, "_GDN_NT_WS_CACHE", {})
    device = torch.device("cpu")

    def workspace(rows):
        return kernels._get_gdn_nt_workspace(device, rows, 2)

    def addresses(rows):
        return tuple(t.data_ptr() for t in workspace(rows))

    refs = [StorageWeakRef(t.untyped_storage()) for t in workspace(32)]
    small = addresses(32)
    assert addresses(256) == addresses(512) == small
    large = addresses(516)
    assert not any(ref.expired() for ref in refs)
    assert addresses(1024) == large
    assert addresses(1025) != large
    assert addresses(516) == large
    assert addresses(32) == small
    assert len(kernels._GDN_NT_WS_CACHE) == 3


@pytest.fixture
def gdn_layer(monkeypatch, request):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    class Layer:
        def __init__(self, config):
            self.enable_fused_gdn_spec_decode = False
            self.speculative_config = object()
            self.gqa_interleaved_layout = False
            self.head_k_dim = self.head_v_dim = 128
            self.num_k_heads, self.num_v_heads = 16, 32
            self.tp_size = getattr(config, "tp_size", 1)
            self.conv_kernel_size = 4
            self.activation = "silu"
            self.norm = SimpleNamespace(norm_before_gate=True, activation="silu")

        def _can_use_fused_gdn_mtp_decode(self, metadata):
            return False

        def _forward_core_decode_spec_fused_norm(self, **kwargs):
            return "core"

        def _forward_core_fused_norm(self, **kwargs):
            return "core"

    monkeypatch.setattr(gdn, "QwenGatedDeltaNetAttention", Layer)
    provider = SimpleNamespace(_hcu_nt=getattr(request, "param", True))
    monkeypatch.setattr(kernels, "_resolve_gdn_decode", lambda: provider)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("VLLM_GDN_DECODE_KERNEL", raising=False)
    monkeypatch.delenv("VLLM_HCU_GDN_DECODE_BACKEND", raising=False)
    kernels.install_gdn_conv_ssm_mtp_decode()
    return Layer


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_gdn_nt_preallocates_local_heads(monkeypatch, gdn_layer, tp_size):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(kernels, "_get_gdn_nt_workspace", lambda *args: calls.append(args))
    gdn_layer(SimpleNamespace(model_type="qwen4_moe_text", tp_size=tp_size))
    assert calls == [(torch.device("cuda:0"), 512, 16 // tp_size)]


@pytest.mark.parametrize("gdn_layer", [False], indirect=True)
def test_external_provider_does_not_allocate_nt_workspace(monkeypatch, gdn_layer):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(kernels, "_get_gdn_nt_workspace",
                        lambda *args: pytest.fail("unexpected NT workspace"))
    layer = gdn_layer(SimpleNamespace(model_type="qwen4_moe_text", tp_size=2))
    assert layer._hcu_fused_gdn_mtp_enabled


def test_gdn_decode_patch_preserves_core_selection(monkeypatch, gdn_layer):
    for model_type in ("qwen4_exp_text", "qwen4_moe_text", "qwen3_5_moe_text"):
        config = SimpleNamespace(model_type=model_type)
        layer = gdn_layer(config=config)
        assert layer.enable_fused_gdn_spec_decode == model_type.startswith("qwen4")
        with monkeypatch.context() as patch:
            patch.setenv("VLLM_GDN_DECODE_KERNEL", "triton")
            layer = gdn_layer(config)
            assert not layer.enable_fused_gdn_spec_decode
            assert not layer._can_use_fused_gdn_mtp_decode(None)
            assert layer._forward_core_decode_spec_fused_norm(
                None, None, None, None, None, None
            ) == "core"


def test_gdn_nt_reload_keeps_abi_bindings(monkeypatch, tmp_path):
    import ctypes
    from unittest.mock import Mock
    from uuid import uuid4

    from hcu_vllm_das.qwen4_gdn_replay import _Replay

    # Isolate the real torch.library registrations from the device tests.
    register = torch.library.custom_op
    prefix = f"hcu_gdn_nt_reload_test_{uuid4().hex}"
    monkeypatch.setattr(torch.ops, "hcu_gdn_nt", getattr(torch.ops, prefix))
    monkeypatch.setattr(
        torch.library,
        "custom_op",
        lambda name, **kw: register(name.replace("hcu_gdn_nt::", prefix + "::"), **kw),
    )
    monkeypatch.setenv("VLLM_HCU_GDN_NT_SSM", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    v1 = SimpleNamespace(gdn_conv_ssm_mtp_nt_launch=Mock(return_value=0))

    def v2():
        return SimpleNamespace(
            gdn_conv_ssm_mtp_nt_launch=Mock(return_value=0),
            gdn_conv_ssm_mtp_nt_launch_v2=Mock(return_value=0),
            gdn_replay_commit=Mock(return_value=0),
        )

    libs = {"old": v1, "a": v2(), "b": v2()}
    providers = {}
    wrappers = {}
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _: SimpleNamespace(cuda_stream=0)
    )
    args = [
        torch.empty(*shape)
        for shape in (
            (32, 8192),
            (33, 8192, 6),
            (8192, 4),
            (32, 32),
            (32, 32),
            (32,),
            (32,),
            (8, 4),
            (9,),
            (8,),
            (33, 32, 128, 128),
            (32, 32, 128),
            (128,),
        )
    ]
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(gcnArchName="gfx936"),
    )
    layer = SimpleNamespace(
        _hcu_fused_gdn_mtp_enabled=True,
        num_k_heads=16,
        num_v_heads=32,
        tp_size=1,
        conv1d=SimpleNamespace(bias=None),
        activation="silu",
    )
    model = SimpleNamespace(modules=lambda: [layer])
    for name in ("old", "a", "b", "a", "old"):
        lib = libs[name]
        path = tmp_path / name / "gdn.so"
        path.parent.mkdir(exist_ok=True)
        path.touch()
        monkeypatch.setenv("VLLM_HCU_GDN_NT_SSM_LIB", str(path))
        with monkeypatch.context() as patch:
            # Opening A again creates a new Python wrapper for the same path.
            opened = v2() if name in wrappers else lib
            patch.setattr(ctypes, "CDLL", Mock(return_value=opened))
            run = kernels._load_gdn_conv_ssm_mtp_nt()
            patch.setattr(kernels, "_selected_gdn_decode", Mock(return_value=run))
            provider = kernels._gdn_provider()
            if lib is not v1:
                state = _Replay(model, 8, torch.device("cpu"))
                current = (layer._hcu_gdn_replay_decode, state)
        assert providers.setdefault(name, provider) == provider
        if lib is v1:
            assert run._replay_lib is None
            run(*args)
            continue
        # Both the current wrapper and an earlier one retained by a layer
        # must record into the exact library used for the commit.
        for decode, state in (current, wrappers.setdefault(name, current)):
            assert decode._replay_lib is lib
            before = lib.gdn_replay_commit.call_count
            state.active = True
            decode(*args, replay=(state.rows[0], state.history[0]))
            state.finish(torch.arange(8), torch.ones(8), torch.zeros(8), 2176)
            assert lib.gdn_replay_commit.call_count == before + 1
            assert lib.gdn_conv_ssm_mtp_nt_launch_v2.call_count == before + 1
    assert v1.gdn_conv_ssm_mtp_nt_launch.call_count == 2
    assert providers["a"] != providers["b"]
