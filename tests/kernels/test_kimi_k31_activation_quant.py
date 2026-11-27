# SPDX-License-Identifier: Apache-2.0
"""Producer-rounding and INT8 fusion tests; GPU validation is deferred."""
import os
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import _kimi_k3_activation_quant as fusion


def quantize_reference(x):
    maximum = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10)
    multiplier = torch.full_like(maximum, 127) / maximum
    return torch.round(x.float() * multiplier).to(torch.int8), maximum / 127


class RMSNorm:
    def __init__(self, width, device="cpu", dtype=torch.bfloat16):
        self.weight = torch.randn(width, device=device, dtype=dtype) * .3 + 1
        self.variance_epsilon = 1e-6
        self.variance_size_override = None

    def __call__(self, x):
        fp = x.float()
        normalized = fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return (normalized.to(self.weight.dtype) * self.weight).to(x.dtype)


class HcuRMSNorm(RMSNorm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._forward_method = self.forward_hip

    def forward_hip(self, x):
        if x.shape[1] < 64:
            return super().__call__(x)
        fp = x.float()
        return (fp * torch.rsqrt(fp.square().mean(-1, keepdim=True)
                                + self.variance_epsilon) * self.weight.float()).to(x.dtype)

    def __call__(self, x):
        return self._forward_method(x)


@pytest.fixture
def cpu_fusion(monkeypatch):
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("TRITON_INTERPRET=1 executes this kernel on CPU memory")
    monkeypatch.setattr(fusion, "enabled", lambda: True)
    monkeypatch.setattr(fusion, "_tensor_supported", lambda x: x.ndim == 2 and x.numel() > 0)
    monkeypatch.setattr(fusion, "_lightop_rms_provider_supported", lambda device: True)


def test_default_and_master_gate(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_K3_FUSED_ACT_QUANT", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_FUSED_RMS_QUANT", "1")
    assert fusion.enabled()
    assert fusion.try_rms(None, torch.zeros(1, 4, dtype=torch.bfloat16)) is None
    monkeypatch.setenv("VLLM_HCU_K3_FUSED_ACT_QUANT", "0")
    assert not fusion.enabled()
    assert fusion.try_rms(None, None) is None
    monkeypatch.setenv("VLLM_HCU_K3_FUSED_ACT_QUANT", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not fusion.enabled()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_FUSED_RMS_QUANT", "0")
    assert not fusion.enabled()
    monkeypatch.setenv("VLLM_HCU_USE_FUSED_RMS_QUANT", "1")
    assert fusion.enabled()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert not fusion.enabled(), "opaque source borrowing must stay outside torch.compile"


@pytest.mark.parametrize("width,strided", [(16, False), (1536, True), (3584, False),
                                          (6144, False), (7168, False)])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("norm_cls", [RMSNorm, HcuRMSNorm])
def test_rms_rounding_and_quant_cpu(cpu_fusion, monkeypatch, width, strided, weight_dtype, norm_cls):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "1")
    torch.manual_seed(20261125 + width)
    x = torch.randn(4, width + 64 if strided else width, dtype=torch.bfloat16)[:, :width]
    norm = norm_cls(width, dtype=weight_dtype)
    before = x.clone()
    prepared = fusion.try_rms(norm, x)
    if norm_cls is HcuRMSNorm and weight_dtype == torch.float32 and width >= 64:
        # The real native provider rejects mixed activation/weight dtypes.
        assert prepared is None
        return
    actual, pair = prepared
    expected = norm(x)
    # Quantization must agree exactly with the BF16 producer value actually
    # emitted by the fused kernel, including the 1e-10 floor and rounding.
    q, scale = quantize_reference(actual)
    assert torch.equal(pair[0], q)
    torch.testing.assert_close(pair[1], scale, rtol=1e-6, atol=0)
    torch.testing.assert_close(actual, expected, rtol=8e-3, atol=2e-3)
    assert torch.equal(x, before), "the residual input must not be normalized in place"


@pytest.mark.parametrize("linear_beta", [None, 2.0])
@pytest.mark.parametrize("width", [16, 1536, 6144])
def test_situ_preserves_bf16_boundary(cpu_fusion, width, linear_beta):
    torch.manual_seed(20261125 + width)
    x = torch.randn(4, 2 * width, dtype=torch.bfloat16)
    actual, pair = fusion._launch(x, None, width, kind=1, beta=1.3,
                                   linear_beta=linear_beta, keep_output=True)
    gate, up = x.float().chunk(2, -1)
    if linear_beta is not None:
        up = linear_beta * torch.tanh(up / linear_beta)
    expected = (1.3 * torch.tanh(gate / 1.3) * torch.sigmoid(gate) * up).to(x.dtype)
    torch.testing.assert_close(actual, expected, rtol=8e-3, atol=2e-3)
    q, scale = quantize_reference(actual)
    assert torch.equal(pair[0], q)
    torch.testing.assert_close(pair[1], scale, rtol=1e-6, atol=0)


def test_zero_rows_have_finite_scale(cpu_fusion):
    x = torch.zeros(3, 16, dtype=torch.bfloat16)
    y, (q, scale) = fusion.try_rms(RMSNorm(16), x)
    assert torch.count_nonzero(y) == 0 and torch.count_nonzero(q) == 0
    assert torch.isfinite(scale).all() and (scale > 0).all()


def test_hcu_norm_unknown_dispatch_declines_before_launch(cpu_fusion):
    norm = HcuRMSNorm(16)
    norm._forward_method = lambda x: x
    assert fusion.try_rms(norm, torch.ones(2, 16, dtype=torch.bfloat16)) is None


class Linear:
    def __init__(self, width, output=7):
        self.weight = torch.randint(-16, 16, (output, width), dtype=torch.int8)
        self.quant_method = NS(supports_quanted_inputs=lambda: True)
        self.input_size_per_partition = width
        self.calls = []

    def _forward_with_hcu_quanted(self, x, pair):
        self.calls.append(pair)
        q, scale = pair
        return (q.float().matmul(self.weight.float().t()) * scale).to(torch.bfloat16), None


def test_latent_norm_passes_pair_without_materialized_normalized_buffer(cpu_fusion):
    torch.manual_seed(8)
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    norm, linear = RMSNorm(16), Linear(16)
    actual = fusion.try_norm_linear(norm, linear, x)
    q, scale = quantize_reference(norm(x))
    expected = (q.float().matmul(linear.weight.float().t()) * scale).to(torch.bfloat16)
    assert len(linear.calls) == 1
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=.05)


def test_mlp_uses_one_fused_producer_and_no_second_activation_quant(cpu_fusion):
    torch.manual_seed(9)
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    gate_up = torch.randn(4, 32, dtype=torch.bfloat16)
    calls = []

    class SituAndMul:
        beta, linear_beta = 1.0, None

    layer = NS(act_fn=SituAndMul(), down_proj=Linear(16),
               gate_up_proj=lambda y: (calls.append(y) or gate_up, None))
    actual = fusion.try_mlp(layer, x)
    assert actual.shape == (4, 7) and len(calls) == len(layer.down_proj.calls) == 1


def test_unsupported_projection_declines_before_gate_up(cpu_fusion):
    layer = NS(down_proj=NS(weight=torch.ones(3, 4)),
               gate_up_proj=lambda x: pytest.fail("unsupported branch executed"))
    assert fusion.try_mlp(layer, torch.ones(2, 4)) is None


def test_post_norm_one_pair_feeds_both_moe_branches_in_inference_mode(cpu_fusion):
    class Projection(Linear):
        def __call__(self, x):
            pytest.fail("a routed/shared source was quantized a second time")

    class SituAndMul:
        beta, linear_beta = 1.0, None

    class Runner:
        def apply_routed_input_transform(self, x):
            pytest.fail("the routed source did not consume the prepared pair")

        def __call__(self, *, hidden_states, router_logits):
            self.seen_input = hidden_states
            latent, shared_x = self.apply_routed_input_transform(hidden_states)
            shared_y = fusion.try_mlp(self.shared, shared_x)
            return shared_y + latent.repeat(1, 2)

    class MoE:
        def __call__(self, x):
            result = fusion.try_moe_forward(self, x)
            assert result is not None
            return result

    fusion.install_source_transform(Runner)
    with torch.inference_mode():
        torch.manual_seed(31)
        x = torch.randn(3, 16, dtype=torch.bfloat16)
        shared = NS(act_fn=SituAndMul(), gate_up_proj=Projection(16, 16),
                    down_proj=Linear(8, 16))
        down = Projection(16, 8)
        runner = Runner()
        runner.routed_input_transform, runner.shared = down, shared
        moe = MoE()
        moe.experts, moe.routed_expert_down_proj, moe.shared_experts = runner, down, shared
        moe.gate = lambda y: (torch.zeros(y.shape[0], 4), None)
        layer = NS(mlp=moe, post_attention_layernorm=RMSNorm(16))
        normalized, pair = fusion.try_moe_input(layer, x)
        result = fusion.call_mlp(moe, normalized, pair)
        assert result.shape == x.shape and runner.seen_input is normalized
        assert down.calls[0] is pair and shared.gate_up_proj.calls[0] is pair
        assert fusion.source_pair(normalized) is None


def test_source_scope_is_not_reused_for_a_later_step(cpu_fusion):
    x = torch.ones(2, 16, dtype=torch.bfloat16)
    norm = RMSNorm(16)
    old_y, old_pair = fusion.try_rms(norm, x)
    with fusion.source_scope(old_y, old_pair):
        assert fusion.source_pair(old_y) is old_pair
    x[:, 0].add_(3)
    new_y, new_pair = fusion.try_rms(norm, x)
    assert fusion.source_pair(old_y) is None and fusion.source_pair(new_y) is None
    assert not torch.equal(old_pair[0], new_pair[0])


@pytest.mark.hcu
@pytest.mark.parametrize("width,rows", [(1536, 80), (3584, 20), (6144, 20), (7168, 80)])
@pytest.mark.parametrize("seed", [71, 91, 3131])
@pytest.mark.parametrize("input_scale", [1.0, 1e-4, 1e3])
@pytest.mark.parametrize("epsilon", [1e-6, 1e-3])
def test_gpu_native_rms_quant_and_graph(monkeypatch, width, rows, seed, input_scale, epsilon):
    if not torch.cuda.is_available():
        pytest.skip("a free HCU is required")
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.ops.rms_norm import HcuRMSNorm as NativeRMSNorm
    monkeypatch.setenv("VLLM_HCU_K3_FUSED_ACT_QUANT", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_FUSED_RMS_QUANT", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "1")
    from vllm.config import VllmConfig, set_current_vllm_config
    with set_current_vllm_config(VllmConfig()):
        norm = NativeRMSNorm(width, eps=epsilon, dtype=torch.bfloat16).cuda().eval()
    norm._forward_method = norm.forward_hip
    torch.manual_seed(seed + width if seed == 3131 else seed)
    x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16) * input_scale
    norm.weight.data.uniform_(.5, 1.5)
    expected_y = norm(x)
    expected_q, expected_s = per_token_quant_int8(expected_y)
    y, (q, scale) = fusion.try_rms(norm, x)
    assert torch.equal(y, expected_y), "native rounding mismatch blocks adoption"
    assert torch.equal(q, expected_q)
    torch.testing.assert_close(scale, expected_s, rtol=1e-6, atol=0)
    with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
        actual = fusion.try_rms(norm, x)
    x.mul_(.7)
    norm.weight.data.add_(.125)
    graph.replay()
    expected_y = norm(x)
    expected_q, expected_s = per_token_quant_int8(expected_y)
    assert torch.equal(actual[0], expected_y) and torch.equal(actual[1][0], expected_q)
    torch.testing.assert_close(actual[1][1], expected_s, rtol=1e-6, atol=0)


@pytest.mark.hcu
@pytest.mark.parametrize("beta,linear_beta", [(1.3, 2.0), (4.0, 25.0), (4.0, None)])
@pytest.mark.parametrize("seed", [31, 91])
@pytest.mark.parametrize("input_scale", [1.0, 20.0])
def test_gpu_native_situ_quant_and_graph(monkeypatch, beta, linear_beta, seed, input_scale):
    if not torch.cuda.is_available():
        pytest.skip("a free HCU is required")
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.model_executor.layers.quantization.kimi_k3_situ import SituAndMul
    monkeypatch.setenv("VLLM_HCU_K3_FUSED_ACT_QUANT", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_FUSED_RMS_QUANT", "1")
    torch.manual_seed(seed)
    x = torch.randn(20, 12288, device="cuda", dtype=torch.bfloat16) * input_scale
    act = SituAndMul(beta, linear_beta)
    expected = per_token_quant_int8(act(x))
    actual = fusion._launch(x, None, 6144, kind=1, beta=act.beta,
                            linear_beta=act.linear_beta, keep_output=False)
    assert torch.equal(actual[1][0], expected[0])
    torch.testing.assert_close(actual[1][1], expected[1], rtol=1e-6, atol=0)
    with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
        actual = fusion._launch(x, None, 6144, kind=1, beta=act.beta,
                                linear_beta=act.linear_beta, keep_output=False)
    x.add_(.1)
    graph.replay()
    expected = per_token_quant_int8(act(x))
    assert torch.equal(actual[1][0], expected[0])
    torch.testing.assert_close(actual[1][1], expected[1], rtol=1e-6, atol=0)


@pytest.mark.hcu
def test_gpu_scoped_pair_through_opaque_op_and_graph_replay(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("a free HCU is required")
    monkeypatch.setenv("VLLM_HCU_K3_FUSED_ACT_QUANT", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_FUSED_RMS_QUANT", "1")

    @torch.library.custom_op("hcu_quant_test::source_borrow_gpu", mutates_args=())
    def borrow(x: torch.Tensor) -> torch.Tensor:
        pair = fusion.source_pair(x)
        assert pair is not None
        return pair[0].float() * pair[1]

    with torch.inference_mode():
        x = torch.randn(20, 7168, device="cuda", dtype=torch.bfloat16)
        norm = RMSNorm(7168, device="cuda")

        def pipeline():
            y, pair = fusion.try_rms(norm, x)
            return fusion.call_mlp(borrow, y, pair)

        pipeline()
        with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
            actual = pipeline()
        x[:, 0].add_(2)
        graph.replay()
        _, pair = fusion.try_rms(norm, x)
        assert torch.equal(actual, pair[0].float() * pair[1])
