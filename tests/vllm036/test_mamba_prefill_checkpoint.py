# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contracts for v0.33 GDN/PLE prefill internal checkpoint and AITER routing."""

from __future__ import annotations

from dataclasses import replace
import inspect
from types import ModuleType, SimpleNamespace

import pytest
import torch

from hcu_vllm_das import environment as env
from hcu_vllm_das import mamba_checkpoint_activation as activation
from hcu_vllm_das import mamba_checkpoint_cache as cache_fix
from hcu_vllm_das import mamba_prefill_checkpoint as ckpt


def _aiter_stub_kernel(
    k,
    w,
    u,
    g=None,
    gk=None,
    initial_state=None,
    initial_state_indices=None,
    output_final_state=True,
    chunk_size=64,
    save_new_value=True,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_offsets=None,
    use_exp2=False,
    transpose_state_layout=True,
    kernel_cfg=None,
    checkpoint_state=None,
    checkpoint_offsets=None,
    checkpoint_state_indices=None,
    null_state_index=-1,
):
    return None, None, None


def _aiter_old_kernel(
    k,
    w,
    u,
    g=None,
    gk=None,
    initial_state=None,
    initial_state_indices=None,
    output_final_state=True,
    chunk_size=64,
    save_new_value=True,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_offsets=None,
    use_exp2=False,
    transpose_state_layout=True,
    kernel_cfg=None,
):
    return None, None, None


def test_env_flag_master_kill_switch_and_backend_parsing(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_MAMBA_PREFILL_CHECKPOINT", raising=False)
    monkeypatch.delenv("VLLM_HCU_GDN_CHECKPOINT_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_HCU_GDN_PREFILL_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_HCU_GDN_BACKEND", raising=False)

    assert not env.mamba_prefill_checkpoint_enabled()
    monkeypatch.setenv("VLLM_HCU_MAMBA_PREFILL_CHECKPOINT", "1")
    assert env.mamba_prefill_checkpoint_enabled()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not env.mamba_prefill_checkpoint_enabled()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert env.mamba_prefill_checkpoint_enabled()

    assert env.mamba_prefill_checkpoint_backend() == "auto"
    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "hcu-aiter")
    assert env.mamba_prefill_checkpoint_backend() == "aiter"
    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", " HCU-BOLTOPS ")
    assert env.mamba_prefill_checkpoint_backend() == "triton"
    monkeypatch.setenv("VLLM_HCU_GDN_CHECKPOINT_BACKEND", "hcu-boltops")
    with pytest.raises(ValueError, match="^VLLM_HCU_GDN_CHECKPOINT_BACKEND"):
        env.mamba_prefill_checkpoint_backend()
    monkeypatch.setenv("VLLM_HCU_GDN_CHECKPOINT_BACKEND", "triton")
    assert env.mamba_prefill_checkpoint_backend() == "triton"
    monkeypatch.setenv("VLLM_HCU_GDN_CHECKPOINT_BACKEND", "aiter")
    assert env.mamba_prefill_checkpoint_backend() == "aiter"


@pytest.mark.parametrize(
    "source",
    [
        "VLLM_HCU_GDN_CHECKPOINT_BACKEND",
        "VLLM_HCU_GDN_PREFILL_BACKEND",
        "VLLM_HCU_GDN_BACKEND",
    ],
)
def test_invalid_checkpoint_backend_reports_source(monkeypatch, source):
    monkeypatch.delenv("VLLM_HCU_GDN_CHECKPOINT_BACKEND", raising=False)
    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "  ")
    monkeypatch.setenv("VLLM_HCU_GDN_BACKEND", "triton")
    monkeypatch.setenv(source, "bogus")
    with pytest.raises(ValueError, match=rf"^{source} must be .*got 'bogus'"):
        env.mamba_prefill_checkpoint_backend()


@pytest.mark.parametrize("drift", ["positional_only", "null_type", "async"])
def test_checkpoint_rejects_incompatible_aiter_exports(monkeypatch, drift):
    def kernel(*args, **kwargs):
        raise AssertionError("ABI checks must not execute the kernel")

    async def async_kernel(*args, **kwargs):
        raise AssertionError("checkpoint recurrence must be synchronous")

    params = list(inspect.signature(_aiter_stub_kernel).parameters.values())
    if drift == "positional_only":
        params[0] = params[0].replace(kind=inspect.Parameter.POSITIONAL_ONLY)
    elif drift == "null_type":
        params[-1] = params[-1].replace(default=-1.0)
    else:
        kernel = async_kernel
    kernel.__signature__ = inspect.Signature(params)
    module = SimpleNamespace(chunk_gated_delta_rule_fwd_vllm_hip_blockdim64=kernel)
    monkeypatch.setattr(ckpt.importlib, "import_module", lambda name: module)
    ckpt.aiter_checkpoint_kernel.cache_clear()
    try:
        assert ckpt.aiter_checkpoint_kernel() is None
    finally:
        ckpt.aiter_checkpoint_kernel.cache_clear()


def test_aiter_resolver_validates_pr41_signature(monkeypatch):
    ckpt.aiter_checkpoint_kernel.cache_clear()
    try:
        # Valid aiter-das PR #41 signature is accepted.
        valid_mod = ModuleType("aiter.ops.fla")
        valid_mod.chunk_gated_delta_rule_fwd_vllm_hip_blockdim64 = _aiter_stub_kernel
        monkeypatch.setattr(ckpt.importlib, "import_module", lambda name: valid_mod)
        assert ckpt.aiter_checkpoint_kernel() is _aiter_stub_kernel

        # Older wheel lacking checkpoint_state ABI returns None cleanly.
        ckpt.aiter_checkpoint_kernel.cache_clear()
        old_mod = ModuleType("aiter.ops.fla")
        old_mod.chunk_gated_delta_rule_fwd_vllm_hip_blockdim64 = _aiter_old_kernel
        monkeypatch.setattr(ckpt.importlib, "import_module", lambda name: old_mod)
        assert ckpt.aiter_checkpoint_kernel() is None

        # Both optional packages are missing.
        ckpt.aiter_checkpoint_kernel.cache_clear()

        def missing_aiter(name):
            # Each import reports its own missing package, including aiter_kernel.
            raise ModuleNotFoundError("missing", name=name.split(".")[0])

        monkeypatch.setattr(ckpt.importlib, "import_module", missing_aiter)
        assert ckpt.aiter_checkpoint_kernel() is None
    finally:
        ckpt.aiter_checkpoint_kernel.cache_clear()


@pytest.mark.parametrize("dependency", ["broken_dep", "aiter.ops.fl", "aiter"])
def test_checkpoint_preserves_transitive_import_errors(monkeypatch, dependency):
    def missing_dep(name):
        # Missing aiter is optional for aiter.ops.fla but transitive for aiter_kernel.
        raise ModuleNotFoundError("missing dep", name=dependency)

    monkeypatch.setattr(ckpt.importlib, "import_module", missing_dep)
    ckpt.aiter_checkpoint_kernel.cache_clear()
    try:
        with pytest.raises(ModuleNotFoundError) as exc_info:
            ckpt.aiter_checkpoint_kernel()
        assert exc_info.value.name == dependency
    finally:
        ckpt.aiter_checkpoint_kernel.cache_clear()


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_checkpoint_chunk_aiter_direct_fp32_and_bf16_scatter_contract(
    monkeypatch, state_dtype
):
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointMetadata,
    )
    from vllm.third_party.flash_linear_attention.ops import chunk as chunk_ops
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    calls = {}
    scatter_calls = []

    def fake_aiter(**kwargs):
        calls.update(kwargs)
        n = kwargs["initial_state"].shape[0]
        h = torch.zeros((1, 2, 2, 128, 128), dtype=torch.bfloat16)
        v_new = torch.zeros_like(kwargs["u"])
        final = torch.ones((n, 2, 128, 128), dtype=torch.float32)
        return h, v_new, final

    class FakeScatter:
        def __getitem__(self, grid):
            def launch(*args):
                scatter_calls.append((grid, args))

            return launch

    monkeypatch.setattr(ckpt, "aiter_checkpoint_kernel", lambda: fake_aiter)
    monkeypatch.setattr(ckpt, "_aiter_inputs_supported", lambda k, v, g: True)
    monkeypatch.setattr(ckpt, "_store_recurrent_checkpoint", FakeScatter())
    monkeypatch.setattr(chunk_ops, "chunk_local_cumsum", lambda g, **kw: g)
    monkeypatch.setattr(chunk_ops, "chunk_scaled_dot_kkt_fwd", lambda **kw: torch.zeros(1))
    monkeypatch.setattr(chunk_ops, "solve_tril", lambda **kw: torch.zeros(1))
    monkeypatch.setattr(
        chunk_ops, "recompute_w_u_fwd", lambda **kw: (kw["k"], kw["v"])
    )
    monkeypatch.setattr(chunk_ops, "chunk_fwd_o", lambda **kw: kw["v"])

    q = torch.zeros((1, 128, 2, 128), dtype=torch.bfloat16)
    k = torch.zeros((1, 128, 2, 128), dtype=torch.bfloat16)
    v = torch.zeros((1, 128, 2, 128), dtype=torch.bfloat16)
    g = torch.zeros((1, 128, 2), dtype=torch.float32)
    beta = torch.zeros((1, 128, 2), dtype=torch.float32)
    initial = torch.zeros((1, 2, 128, 128), dtype=state_dtype)
    state = torch.zeros((4, 2, 128, 128), dtype=state_dtype)
    cu = torch.tensor([0, 128], dtype=torch.int32)
    offsets = torch.tensor([64], dtype=torch.int32)
    indices = torch.tensor([2], dtype=torch.int64)
    chunk_offsets = torch.tensor([0, 2], dtype=torch.int32)
    meta = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=offsets, state_indices=indices, offsets=[64]
    )

    out, final = ckpt.checkpoint_chunk(
        checkpoint=meta,
        state=state,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial,
        output_final_state=True,
        cu_seqlens=cu,
        chunk_offsets=chunk_offsets,
        checkpoint_backend="aiter",
    )
    assert out.dtype == torch.bfloat16
    assert final.shape == (1, 2, 128, 128)
    assert calls["initial_state"].dtype == torch.float32
    assert calls["chunk_offsets"].dtype == torch.int64
    assert calls["transpose_state_layout"] is True
    assert calls["checkpoint_offsets"] is offsets
    if state_dtype == torch.float32:
        assert calls["checkpoint_state"] is state
        assert calls["checkpoint_state_indices"] is indices
        assert calls["null_state_index"] == NULL_BLOCK_ID
        assert scatter_calls == []
    else:
        assert calls["checkpoint_state"].dtype == torch.float32
        assert calls["checkpoint_state"] is not state
        assert calls["checkpoint_state_indices"] is None
        assert calls["null_state_index"] == -1
        assert len(scatter_calls) == 1
        assert scatter_calls[0][1][6] == NULL_BLOCK_ID


def test_auto_backend_falls_back_to_triton_and_explicit_aiter_fails_loudly(monkeypatch):
    monkeypatch.setattr(ckpt, "aiter_checkpoint_kernel", lambda: None)
    k = torch.zeros((1, 64, 1, 128), dtype=torch.bfloat16)
    v = torch.zeros((1, 64, 2, 128), dtype=torch.bfloat16)
    g = torch.zeros((1, 64, 2), dtype=torch.float32)

    assert ckpt._resolve_checkpoint_backend("auto", k=k, v=v, g=g) == "triton"
    assert ckpt._resolve_checkpoint_backend("triton", k=k, v=v, g=g) == "triton"
    with pytest.raises(RuntimeError, match="AITER GDN checkpoint backend"):
        ckpt._resolve_checkpoint_backend("aiter", k=k, v=v, g=g)


def test_gdn_and_ple_specs_require_all_mamba_layers_and_respect_grid(monkeypatch):
    import vllm.model_executor.layers.mamba.abstract as abstract
    from vllm.v1.kv_cache_interface import MambaSpec

    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            mamba_cache_mode="align", enable_prefix_caching=True, use_replayssm=False,
            prefix_match_unit=64,
            mamba_block_size=3200,
        ), num_spec_tokens_for_verification=0,
    )

    class Layer:
        requires_grid_checkpoint_alignment = True
        get_kv_cache_config = abstract.MambaBase.get_kv_cache_config
        get_prefill_chunk_alignment = abstract.MambaBase.get_prefill_chunk_alignment

        def get_cache_checkpoint_alignment(self):
            return self.get_prefill_checkpoint_alignment()

    class FakeGDN(Layer):
        gdn_prefill_backend = "triton"
        conv_kernel_size = 4
        head_k_dim = 128
        head_v_dim = 128
        _checkpoint_alignment = None

        def __init__(self):
            self.vllm_config = config
            self.prefix = "gdn"
            self.kv_cache = (None, None)

        def get_prefill_checkpoint_alignment(self):
            return self._checkpoint_alignment

        def get_kv_cache_spec(self, vllm_config):
            return MambaSpec(
                block_size=3200,
                shapes=((4, 16), (2, 128, 128)),
                dtypes=(torch.bfloat16, torch.float32),
                mamba_type="gdn_attention",
            )

        def _forward_core(self):
            return None

    class FakePLE(Layer):
        conv_state_len = 8

        def __init__(self):
            self.cache_config = config.cache_config

        def get_prefill_checkpoint_alignment(self):
            return None

        def get_kv_cache_spec(self, vllm_config):
            return MambaSpec(
                block_size=3200,
                shapes=((8, 16),),
                dtypes=(torch.bfloat16,),
                mamba_type="short_conv",
            )

        def _short_conv_dilated_dispatch(
            self, inputs, residual, outer_residual, metadata, conv_state, conv_weights
        ):
            return None

    gdn_mod = SimpleNamespace(
        QwenGatedDeltaNetAttention=FakeGDN,
        causal_conv1d_fn=lambda *a, **kw: None,
        fla_chunk_gated_delta_rule=lambda *a, **kw: None,
        get_forward_context=lambda: SimpleNamespace(attn_metadata={}),
    )
    ple_mod = SimpleNamespace(Qwen4ExpPLELayer=FakePLE)
    assert ckpt.patch_gdn(gdn_mod) is True
    assert ckpt.patch_gdn(gdn_mod) is False
    assert ckpt.patch_ple(ple_mod) is True
    assert ckpt.patch_ple(ple_mod) is False

    gdn_layer, ple_layer = FakeGDN(), FakePLE()
    layers = {"gdn": gdn_layer, "ple": ple_layer}
    monkeypatch.setattr(abstract, "get_layers_from_vllm_config", lambda *a: layers)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_GDN_CHECKPOINT_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_HCU_MAMBA_PREFILL_CHECKPOINT", raising=False)

    assert gdn_layer.get_prefill_checkpoint_alignment() is None
    assert ple_layer.get_prefill_checkpoint_alignment() is None
    assert gdn_layer.get_kv_cache_config(config).manager_config.params.num_prefill_checkpoint_blocks == 0
    assert ple_layer.get_kv_cache_config(config).manager_config.params.num_prefill_checkpoint_blocks == 0

    monkeypatch.setenv("VLLM_HCU_MAMBA_PREFILL_CHECKPOINT", "1")
    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "hcu-boltops")
    assert env.gdn_prefill_backend() == "hcu-boltops"
    assert env.mamba_prefill_checkpoint_backend() == "triton"
    assert gdn_layer.get_prefill_checkpoint_alignment() == 64
    assert ple_layer.get_prefill_checkpoint_alignment() == 1
    # Core's FlashInfer _checkpoint_alignment stays untouched.
    assert gdn_layer._checkpoint_alignment is None
    gdn_spec = gdn_layer.get_kv_cache_config(config).manager_config.params
    ple_spec = ple_layer.get_kv_cache_config(config).manager_config.params
    assert gdn_spec.num_prefill_checkpoint_blocks == 1
    assert gdn_spec.prefill_checkpoint_alignment == 64
    assert ple_spec.num_prefill_checkpoint_blocks == 1
    assert ple_spec.prefill_checkpoint_alignment == 64

    # Adding an unsupported Mamba layer disables checkpointing for all groups.
    layers["other"] = SimpleNamespace(get_cache_checkpoint_alignment=lambda: None)
    assert gdn_layer.get_kv_cache_config(config).manager_config.params.num_prefill_checkpoint_blocks == 0
    assert ple_layer.get_kv_cache_config(config).manager_config.params.num_prefill_checkpoint_blocks == 0


def test_gdn_exports_conv_after_conv1d_slices_mixed_prefill_and_resets_on_error(
    monkeypatch,
):
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointMetadata,
    )

    events = []
    conv_state = torch.zeros((4, 8, 3), dtype=torch.bfloat16)
    ssm_state = torch.zeros((4, 2, 128, 128), dtype=torch.float32)
    full_ckpt = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor([0, 64], dtype=torch.int32),
        state_indices=torch.tensor([0, 2], dtype=torch.int64),
        offsets=[0, 64],
        query_lens=[1, 128],
    )
    metadata = SimpleNamespace(
        checkpoint=full_ckpt,
        flashinfer_checkpoint_plan=None,
        num_prefills=1,
        non_spec_query_start_loc=torch.tensor([0, 1, 129], dtype=torch.int32),
    )

    def orig_conv(inputs, **kwargs):
        events.append("conv1d")
        return inputs

    def orig_chunk(**kwargs):
        events.append("orig_chunk")
        return None, None

    class FakeGDN:
        gdn_prefill_backend = "triton"
        conv_kernel_size = 4
        prefix = "layer.gdn"
        kv_cache = (conv_state, ssm_state)

        def get_prefill_checkpoint_alignment(self):
            return None

        def get_kv_cache_spec(self, vllm_config):
            return None

        def _forward_core(self, fail=False):
            if fail:
                assert ckpt._ACTIVE_GDN.get() is not None
                raise ValueError("boom")
            gdn_mod.causal_conv1d_fn(
                torch.zeros((8, 129), dtype=torch.bfloat16), conv_states=conv_state
            )
            return gdn_mod.fla_chunk_gated_delta_rule(
                initial_state=torch.zeros((1, 2, 128, 128), dtype=torch.float32)
            )

    gdn_mod = SimpleNamespace(
        QwenGatedDeltaNetAttention=FakeGDN,
        causal_conv1d_fn=orig_conv,
        fla_chunk_gated_delta_rule=orig_chunk,
        get_forward_context=lambda: SimpleNamespace(attn_metadata={"layer.gdn": metadata}),
    )
    ckpt.patch_gdn(gdn_mod)
    monkeypatch.setenv("VLLM_HCU_MAMBA_PREFILL_CHECKPOINT", "1")
    monkeypatch.setattr(
        ckpt,
        "export_conv",
        lambda cp, inp, st, starts, win, token_indices=None: events.append(
            ("export_conv", cp.offsets, tuple(inp.shape), win)
        ),
    )
    monkeypatch.setattr(
        ckpt,
        "checkpoint_chunk",
        lambda *, checkpoint, state, checkpoint_backend, **kw: (
            events.append(("checkpoint_chunk", checkpoint.offsets, state is ssm_state)),
            (None, None),
        )[1],
    )

    layer = FakeGDN()
    with pytest.raises(ValueError, match="boom"):
        layer._forward_core(fail=True)
    assert ckpt._ACTIVE_GDN.get() is None

    layer._forward_core(fail=False)
    assert events == [
        "conv1d",
        ("export_conv", [0, 64], (129, 8), 3),
        ("checkpoint_chunk", [64], True),
    ]
    assert ckpt._ACTIVE_GDN.get() is None


def test_ple_exports_conv_after_dispatch_with_spec_token_map(monkeypatch):
    events = []

    class FakePLE:
        conv_state_len = 8

        def get_prefill_checkpoint_alignment(self):
            return None

        def get_kv_cache_spec(self, vllm_config):
            return None

        def _short_conv_dilated_dispatch(
            self, inputs, residual, outer_residual, metadata, conv_state, conv_weights
        ):
            events.append("ple_conv")

    ple_mod = SimpleNamespace(Qwen4ExpPLELayer=FakePLE)
    ckpt.patch_ple(ple_mod)
    monkeypatch.setenv("VLLM_HCU_MAMBA_PREFILL_CHECKPOINT", "1")
    monkeypatch.setattr(
        ckpt,
        "export_conv",
        lambda cp, inp, st, starts, win, token_indices=None: events.append(
            ("export_ple", tuple(inp.shape), win, token_indices)
        ),
    )

    tok_map = torch.tensor([1, 2, 3])
    metadata = SimpleNamespace(
        checkpoint=object(),
        num_prefills=1,
        num_actual_tokens=10,
        spec_sequence_masks=torch.tensor([True, False]),
        non_spec_query_start_loc=torch.tensor([0, 10], dtype=torch.int32),
        non_spec_token_indx=tok_map,
    )
    layer = FakePLE()
    layer._short_conv_dilated_dispatch(
        torch.zeros((16, 4)),
        torch.zeros((16, 4)),
        None,
        metadata,
        torch.zeros((2, 4, 8)),
        torch.zeros((4, 3)),
    )
    assert events == ["ple_conv", ("export_ple", (10, 4), 8, tok_map)]


def test_extension_activation_gates_mamba_checkpoint(monkeypatch):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_MAMBA_PREFILL_CHECKPOINT", raising=False)

    calls = []
    monkeypatch.setattr(cache_fix, "apply_scheduler", lambda: calls.append("cache"))
    monkeypatch.setattr(ckpt, "patch_gdn", lambda: calls.append("gdn"))
    monkeypatch.setattr(ckpt, "patch_ple", lambda: calls.append("ple"))

    spec = activation.extension_spec()
    assert spec.name == "das-hcu-mamba-checkpoint"
    assert spec.capabilities == {"mamba-prefill-checkpoint"}

    spec.activate(SimpleNamespace(vllm_version="0.36.0", requested_capabilities=frozenset()))
    assert calls == []

    with pytest.raises(ValueError, match="VLLM_HCU_MAMBA_PREFILL_CHECKPOINT=1"):
        spec.activate(
            SimpleNamespace(
                vllm_version="0.36.0",
                requested_capabilities=frozenset({"mamba-prefill-checkpoint"}),
            )
        )

    monkeypatch.setenv("VLLM_HCU_MAMBA_PREFILL_CHECKPOINT", "1")
    spec.activate(
        SimpleNamespace(
            vllm_version="0.36.0",
            requested_capabilities=frozenset({"mamba-prefill-checkpoint"}),
        )
    )
    assert calls == ["cache", "gdn", "ple"]
