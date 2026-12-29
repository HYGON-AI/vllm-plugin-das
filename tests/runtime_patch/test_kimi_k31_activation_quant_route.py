# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for passing quantized activations across K3 module boundaries."""
import ast
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch
from einops import rearrange

from vllm_hcu.model_executor.layers.kimi_k3_mixed_precision import KimiK3MixedKDAProjection
from vllm_hcu.patch.worker.op_opt import patch_kimi_k3_mixed_kda as patch
from vllm_hcu.patch.worker.op_opt import _kimi_k3_activation_quant as fusion


def test_kda_projection_consumes_explicit_pair_without_quantizing(monkeypatch):
    import vllm_hcu.model_executor.layers.quantization.int8_runtime as runtime
    projection = object.__new__(KimiK3MixedKDAProjection)
    projection.q_proj = NS(params_dtype=torch.bfloat16)
    projection.k_proj = projection.v_proj = NS()
    projection._hcu_fused_qkv = (torch.zeros(12, 4, dtype=torch.int8), torch.ones(12, 1))
    seen = []
    projection.fp_gate = lambda x: (seen.append(x) or x * 2, None)

    def consume(x, weight, scale, dtype, *, x_and_scale_quanted):
        seen.append(x_and_scale_quanted)
        return torch.zeros(x.shape[0], weight.shape[0], dtype=dtype)

    monkeypatch.setattr(runtime, "apply_int8_linear", consume)
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    pair = (torch.zeros_like(x, dtype=torch.int8), torch.ones(3, 1))
    qkv, gate = projection._forward_fused_inproj(x, pair)
    assert seen[0] is pair and seen[1] is x
    assert qkv.shape == (3, 12) and torch.equal(gate, x * 2)


def _installed_kda_forward():
    # Exercise the actual installed native forward as the independent teacher,
    # without importing a GPU model or allocating its weights.
    import vllm
    path = Path(vllm.__file__).parent / "models/kimi_k3/amd/kda.py"
    try:
        source = path.read_text()
    except OSError as exc:
        raise OSError(exc.errno, exc.strerror, "Kimi K3 KDA source") from None
    module = ast.parse(source)
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef)
               and n.name == "KimiK3DeltaAttention")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    scope = {"torch": torch, "rearrange": rearrange}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    return scope["forward"]


def test_kda_extended_forward_matches_installed_forward(monkeypatch):
    torch.manual_seed(7)
    native = _installed_kda_forward()

    class Projection(KimiK3MixedKDAProjection):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.seen_pairs = []

        def forward(self, x, x_and_scale_quanted=None):
            self.seen_pairs.append(x_and_scale_quanted)
            # Packed QKV24 | G8 | Fa4 | Beta2 | padding2.
            return x.repeat(1, 10), None

    class Attention:
        forward = native
        local_num_heads, head_dim, local_projection_size, in_proj_padding = 2, 4, 8, 2

        def __init__(self):
            self.in_proj_qkvgfab = Projection()
            self.f_b_proj = lambda x: (x.repeat(1, 2), None)
            self.o_proj = lambda x: (x + 1, None)

        def _forward(self, *, mixed_qkv, g1, g2, beta, core_attn_out):
            out = mixed_qkv[:, :8].view(1, -1, 2, 4) + g2.unsqueeze(0)
            core_attn_out.copy_(out)

    target = ModuleType(patch.TARGET_MODULE)
    target._KimiGDNMergedColumnParallelLinear = lambda *args, **kwargs: None
    target.KimiK3DeltaAttention, target.torch, target.rearrange = Attention, torch, rearrange
    attention = Attention()
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    expected = torch.empty(3, 8, dtype=x.dtype)
    native(attention, x, torch.arange(3), expected)
    assert patch.apply_to_module(target)
    monkeypatch.setattr(fusion, "enabled", lambda: True)
    actual = torch.empty_like(expected)
    pair = (torch.zeros_like(x, dtype=torch.int8), torch.ones(3, 1))
    attention.forward(x, torch.arange(3), actual, x_and_scale_quanted=pair)
    assert torch.equal(actual, expected)
    assert attention.in_proj_qkvgfab.seen_pairs[-1] is pair
    monkeypatch.setattr(fusion, "enabled", lambda: False)
    attention.forward(x, torch.arange(3), actual, x_and_scale_quanted=pair)
    assert torch.equal(actual, expected) and attention.in_proj_qkvgfab.seen_pairs[-1] is None


def test_kda_input_requires_prepared_weights_and_explicit_forward(monkeypatch):
    monkeypatch.setattr(fusion, "enabled", lambda: True)
    monkeypatch.setenv("VLLM_HCU_K3_KDA_FUSED_INPROJ", "1")
    projection = NS(_hcu_mixed_kda=True, _hcu_fused_qkv=None)
    layer = NS(self_attn=NS(_hcu_accepts_kda_quanted=True, in_proj_qkvgfab=projection),
               input_layernorm=object())
    prepared = (object(), (object(), object()))
    monkeypatch.setattr(fusion, "try_rms", lambda *a, **kw: prepared)
    assert fusion.try_kda_input(layer, object()) is None
    projection._hcu_fused_qkv = object()
    assert fusion.try_kda_input(layer, object()) is prepared
    layer.self_attn._hcu_accepts_kda_quanted = False
    assert fusion.try_kda_input(layer, object()) is None


def test_source_scope_is_local_nested_and_invalidated_by_mutation():
    x, other = torch.ones(2, 4), torch.ones(2, 4)
    pair, nested = (object(), object()), (object(), object())
    assert fusion.source_pair(x) is None
    with fusion.source_scope(x, pair):
        assert fusion.source_pair(x) is pair
        assert fusion.source_pair(other) is None
        assert fusion.source_pair(x.view_as(x)) is None
        assert fusion.source_pair(x.clone()) is None
        with fusion.source_scope(other, nested):
            assert fusion.source_pair(x) is None and fusion.source_pair(other) is nested
        assert fusion.source_pair(x) is pair
        x.add_(1)
        assert fusion.source_pair(x) is None
    assert fusion.source_pair(x) is None


def test_source_scope_resets_on_exception_and_inference_tensors():
    with torch.inference_mode():
        x = torch.ones(2, 4)
        pair = (object(), object())
        with pytest.raises(ValueError):
            with fusion.source_scope(x, pair):
                assert fusion.source_pair(x) is pair
                raise ValueError("forward failed")
        assert fusion.source_pair(x) is None


def test_same_call_pair_crosses_real_opaque_custom_op_on_cpu():
    @torch.library.custom_op("hcu_quant_test::source_borrow_cpu", mutates_args=())
    def borrow(x: torch.Tensor) -> torch.Tensor:
        pair = fusion.source_pair(x)
        assert pair is not None, "the opaque call changed Tensor identity"
        return pair[0].float() * pair[1]

    with torch.inference_mode():
        x = torch.randn(2, 4)
        q = torch.randint(-127, 127, x.shape, dtype=torch.int8)
        scale = torch.rand(2, 1)
        with fusion.source_scope(x, (q, scale)):
            actual = borrow(x)
        assert torch.equal(actual, q.float() * scale)
        assert fusion.source_pair(x) is None


def test_routed_transform_consumes_the_same_pair_as_shared_branch(monkeypatch):
    monkeypatch.setattr(fusion, "enabled", lambda: True)

    class Runner:
        def __init__(self):
            self.original_calls = 0

        def apply_routed_input_transform(self, x):
            self.original_calls += 1
            return x + 10, x

    class Projection:
        weight = torch.ones(3, 4, dtype=torch.int8)
        quant_method = NS(supports_quanted_inputs=lambda: True)

        def _forward_with_hcu_quanted(self, x, pair):
            self.seen = pair
            return x + 1, None

    fusion.install_source_transform(Runner)
    runner = Runner()
    runner.routed_input_transform = Projection()
    x = torch.ones(2, 4)
    pair = (object(), object())
    with fusion.source_scope(x, pair):
        transformed, shared = runner.apply_routed_input_transform(x)
        assert shared is x and fusion.source_pair(shared) is pair
        assert runner.routed_input_transform.seen is pair
    assert runner.original_calls == 0 and torch.equal(transformed, x + 1)
    runner.apply_routed_input_transform(x)
    assert runner.original_calls == 1


@pytest.mark.parametrize("local_views", ["0", "1"])
def test_sp_forward_threads_prepared_pairs_without_repeating_norm(monkeypatch, local_views):
    from tests.runtime_patch.test_kimi_k3_sp_moe import _make_layer, _stub_attn_res
    from vllm_hcu.patch.worker.op_opt import patch_kimi_k3_sp_moe as sp

    monkeypatch.setenv("VLLM_HCU_K3_SP_LOCAL_VIEWS", local_views)
    layer = _make_layer(tp_rank=0, tp_size=1, block_write=False, prev_blocks=0)
    x = torch.arange(18, dtype=torch.float32).reshape(3, 6)
    pair, moe_pair = (object(), object()), (object(), object())
    calls = []

    def forbidden_norm(value):
        pytest.fail("a prepared producer was normalized a second time")

    def attention(positions, normalized, q, scale):
        assert (q, scale) == pair
        calls.append("attention")
        return normalized * 3 + 1

    def mlp(normalized):
        assert fusion.source_pair(normalized) is moe_pair
        calls.append("mlp")
        return normalized - 2

    layer.input_layernorm = layer.post_attention_layernorm = forbidden_norm
    layer._run_self_attn, layer.mlp = attention, mlp
    monkeypatch.setattr(fusion, "try_kda_input", lambda owner, value: (value * 2, pair))
    monkeypatch.setattr(fusion, "try_moe_input", lambda owner, value: (value * 3, moe_pair))
    monkeypatch.setattr(sp, "_attn_res", _stub_attn_res)
    for name in ("hcu_k3_sp_reduce_scatter", "hcu_k3_sp_all_gather"):
        monkeypatch.setattr(torch.ops.vllm, name, lambda value, tp: value, raising=False)
    actual, _ = sp._sp_forward_attn_residual(
        layer, getattr(layer, sp._LAYER_STATE), torch.arange(3), x, torch.zeros(3, 2, 6)
    )
    assert torch.equal(actual, 28 * x + 2)
    assert calls == ["attention", "mlp"]
    assert fusion.source_pair(x) is None


@pytest.mark.parametrize("engages", [False, True])
def test_reference_patch_installs_mlp_transform_and_moe_consumers(monkeypatch, engages):
    import sys
    from vllm_hcu.patch.worker.op_opt import patch_kimi_k3_reference_paths as reference

    class Decoder:
        def forward_attn_residual(self, *args):
            return None

    class MLP:
        def forward(self, x):
            return x + 1

    class Transform:
        norm, up_proj = object(), object()

        def forward(self, x):
            return x + 2

    class MoE:
        def forward(self, x):
            return x + 3

    class Wrapper:
        def forward(self, *args):
            return None

    target = ModuleType(reference.TARGET_MODULE)
    target.KimiDecoderLayer, target.KimiMLP = Decoder, MLP
    target.KimiRoutedOutputTransform, target.KimiMoE = Transform, MoE
    target.KimiK3MultiHeadLatentAttentionWrapper = Wrapper
    runner_module = ModuleType("vllm_hcu.model_executor.layers.fused_moe.moe_runner")
    runner_module.MoERunner = type("Runner", (), {})
    monkeypatch.setitem(sys.modules, runner_module.__name__, runner_module)
    prepared = torch.tensor([19.0])
    monkeypatch.setattr(fusion, "try_mlp", lambda owner, value: prepared if engages else None)
    monkeypatch.setattr(fusion, "try_norm_linear", lambda *args: prepared if engages else None)
    monkeypatch.setattr(fusion, "try_moe_forward", lambda *args: prepared if engages else None)
    assert reference.apply_to_module(target)
    assert not reference.apply_to_module(target)
    x = torch.ones(1)
    for cls, offset in ((MLP, 1), (Transform, 2), (MoE, 3)):
        # Bypass model construction: only the real patched forward is under test.
        actual = object.__new__(cls).forward(x)
        if engages:
            assert actual is prepared
        else:
            assert torch.equal(actual, x + offset)
