"""CPU contracts with the installed Core runner and real Gloo collectives.

Experts/linear arithmetic are explicit CPU fixtures. This does not qualify
native W4A8 kernels, GPU capture, checkpoint loading or whole-model quality.
"""

from datetime import timedelta
import inspect
from types import SimpleNamespace as NS

import pytest
import torch
from torch import distributed as dist, multiprocessing as mp, nn
from torch.nn import functional as F

from vllm.model_executor.layers.fused_moe.runner import moe_runner as core
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod

from hcu_vllm_das.models.hy_v4_flash import latent_reduction as feature


@pytest.fixture(autouse=True)
def disable_shared_aux_stream(monkeypatch):
    monkeypatch.setenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "1")


def configuration():
    from vllm.config.parallel import ParallelConfig

    return NS(
        additional_config={"hy4_flash_latent_reduce": True},
        parallel_config=ParallelConfig(tensor_parallel_size=2),
        use_v2_model_runner=True,
        model_config=NS(quantization="compressed-tensors",
                        hf_text_config=NS(model_type="hy_v4_flash")),
        kernel_config=NS(moe_backend="aiter"),
        attention_config=NS(hisparse_config=None),
        lora_config=None,
    )


class CPUProjection(ReplicatedLinear):
    """Core linear identity, with explicitly substituted CPU GEMM arithmetic."""

    def __init__(self, weight):
        nn.Module.__init__(self)
        self.weight = nn.Parameter(weight.clone(), requires_grad=False)
        self.bias = None
        self.quant_method = UnquantizedLinearMethod()

    def forward(self, x):
        return F.linear(x, self.weight), None


@pytest.mark.parametrize("value", [None, 0, 1, "true", [], {}])
def test_non_boolean_switch_is_rejected(value):
    cfg = configuration()
    cfg.additional_config["hy4_flash_latent_reduce"] = value
    with pytest.raises(ValueError, match="boolean"):
        feature.requested(cfg)


def test_default_off_and_projection_identity():
    cfg = configuration()
    cfg.additional_config = {}
    projection = CPUProjection(torch.ones(7, 4))
    names = tuple(projection.state_dict())
    pointer = projection.weight.data_ptr()
    assert not feature.requested(cfg)
    assert not hasattr(projection, "reduce_commutative")
    cfg.additional_config["hy4_flash_latent_reduce"] = True
    feature.bind_projection(cfg, projection)
    assert projection.reduce_commutative is True
    assert tuple(projection.state_dict()) == names
    assert projection.weight.data_ptr() == pointer
    assert not getattr(projection, "accumulates_residual", False)


def test_shared_stream_is_not_silently_enabled(monkeypatch):
    monkeypatch.setenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "0")
    projection = CPUProjection(torch.ones(7, 4))
    with pytest.raises(ValueError, match="overlap"):
        feature.bind_projection(configuration(), projection)
    assert not hasattr(projection, "reduce_commutative")


@pytest.mark.parametrize("field,value", [
    ("tensor_parallel_size", 1), ("prefill_context_parallel_size", 2),
    ("decode_context_parallel_size", 2), ("pipeline_parallel_size", 2),
    ("enable_expert_parallel", True), ("enable_eplb", True),
    ("enable_dbo", True), ("use_sequence_parallel_moe", True),
])
def test_other_reduction_domains_are_rejected(field, value):
    cfg = configuration()
    if field == "use_sequence_parallel_moe":
        # Installed ParallelConfig exposes this as a read-only property.
        cfg.parallel_config = NS(**vars(cfg.parallel_config), **{field: value})
    else:
        setattr(cfg.parallel_config, field, value)
    projection = CPUProjection(torch.ones(7, 4))
    with pytest.raises(ValueError):
        feature.bind_projection(cfg, projection)
    assert not hasattr(projection, "reduce_commutative")


@pytest.mark.parametrize("kind", ["bias", "quantized", "unrelated", "disabled"])
def test_projection_preconditions_fail_before_binding(kind):
    cfg = configuration()
    projection = CPUProjection(torch.ones(7, 4))
    if kind == "bias":
        projection.bias = nn.Parameter(torch.zeros(7))
    elif kind == "quantized":
        projection.quant_method = object()
    elif kind == "unrelated":
        projection = nn.Linear(4, 7, bias=False)
    else:
        cfg.additional_config["hy4_flash_latent_reduce"] = False
    with pytest.raises(ValueError):
        feature.bind_projection(cfg, projection)
    assert not hasattr(projection, "reduce_commutative")


def test_model_composition_preserves_parameter_names_and_ownership(monkeypatch):
    """Real model constructor with explicit CPU factory/linear dependencies.

    This checks module aliases and factory arguments, not checkpoint execution.
    """
    from hcu_vllm_das.models.hy_v4_flash import core_moe as model_module

    cfg = configuration()
    hf = NS(hidden_size=7, routed_expert_hidden_size=4, num_experts=4,
            num_experts_per_tok=2, num_shared_experts=1, expert_hidden_dim=8,
            hidden_act="silu", route_norm=True, router_scaling_factor=1.7,
            sandwich_norm=False, flash_w4a8_backend="disabled")
    calls = []
    factory_signature = inspect.signature(model_module.FusedMoEFactory)

    def projection(input_size, output_size, **kwargs):
        result = CPUProjection(torch.ones(output_size, input_size))
        result.prefix = kwargs["prefix"]
        return result

    class Shared(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.reduce_results = kwargs["reduce_results"]
            self.weight = nn.Parameter(torch.ones(7, 7), requires_grad=False)

    class FactoryResult(nn.Module):
        def __init__(self, kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4), requires_grad=False)
            self.shared_experts = kwargs["shared_experts"]
            self.routed_output_transform = kwargs.get("routed_output_transform")

    def factory(**kwargs):
        factory_signature.bind(**kwargs)
        calls.append(kwargs)
        return FactoryResult(kwargs)

    monkeypatch.setattr(model_module, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(model_module, "_check_quantization", lambda *a, **k: None)
    monkeypatch.setattr(model_module, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(model_module, "get_ep_group", lambda: NS(
        device_group=NS(size=lambda: 2), rank_in_group=0))
    monkeypatch.setattr(model_module, "ReplicatedLinear", projection)
    monkeypatch.setattr(model_module, "GateLinear", projection)
    monkeypatch.setattr(model_module, "CoreHYV4FeedForward", Shared)
    monkeypatch.setattr(model_module, "FusedMoEFactory", factory)
    models = []
    for enabled in (False, True):
        cfg.additional_config["hy4_flash_latent_reduce"] = enabled
        models.append(model_module.HYV4FlashMoE(hf, prefix="layers.2.mlp"))
    baseline, candidate = models
    assert tuple(dict(baseline.named_parameters())) == tuple(dict(candidate.named_parameters()))
    assert candidate.experts.routed_output_transform is candidate.routed_expert_up_proj
    assert candidate.experts.shared_experts is candidate.shared_experts
    assert candidate.routed_expert_up_proj.prefix == "layers.2.mlp.routed_expert_up_proj"
    assert baseline.shared_experts.reduce_results is True
    assert candidate.shared_experts.reduce_results is False
    assert "routed_output_transform" not in calls[0]
    assert calls[0]["shared_experts"] is None
    assert calls[1]["reduce_results"] is True
    assert calls[1]["is_sequence_parallel"] is False
    names = dict(candidate.named_parameters())
    assert names["routed_expert_up_proj.weight"] is candidate.experts.routed_output_transform.weight
    assert "experts.routed_output_transform.weight" not in names
    assert "experts.shared_experts.weight" not in names


class RunnerFixture:
    """Use installed Core's full forward/reduction methods, not a copied runner."""

    forward = core.MoERunner.forward
    _maybe_pad_hidden_states = core.MoERunner._maybe_pad_hidden_states
    _fused_output_is_reduced = core.MoERunner._fused_output_is_reduced
    _maybe_reduce_routed_output_before_transform = core.MoERunner._maybe_reduce_routed_output_before_transform
    _maybe_reduce_shared_expert_output = core.MoERunner._maybe_reduce_shared_expert_output
    _maybe_apply_routed_scale_to_output = core.MoERunner._maybe_apply_routed_scale_to_output
    apply_routed_output_transform = core.MoERunner.apply_routed_output_transform
    _maybe_reduce_final_output = core.MoERunner._maybe_reduce_final_output
    _maybe_add_zero_expert_output = core.MoERunner._maybe_add_zero_expert_output

    def __init__(self, projection, routed, shared, *, padded, reduced, scale):
        self.routed_output_transform = projection
        self.router = NS()
        self.routed_scaling_factor = scale
        self._quant_method = NS(
            moe_kernel=NS(output_is_reduced=lambda: True) if reduced else None,
            skip_forward_padding=not padded,
            has_unpadded_output=False,
        )
        self.moe_config = NS(hidden_dim=8 if padded else 4,
                             hidden_dim_unpadded=4, is_sequence_parallel=False,
                             skip_final_all_reduce=False, tp_size=2, ep_size=1)
        self.routed, self.shared = routed, shared

    def _encode_layer_name(self):
        return "cpu-contract"

    def _forward_entry(self, hidden, logits, shared_input, input_ids, name, unpadded):
        assert hidden.shape[-1] == self.moe_config.hidden_dim
        assert shared_input.shape[-1] == 7
        routed = F.pad(self.routed.clone(), (0, hidden.shape[-1] - 4))
        return (self.shared.clone(), routed) if self.shared is not None else routed


def _worker(rank, address):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=address, rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    original_reduce = core.tensor_model_parallel_all_reduce
    try:
        for dtype in (torch.float32, torch.bfloat16):
            for padded in (False, True):
                for shared_enabled in (False, True):
                    for reduced in (False, True):
                        generator = torch.Generator().manual_seed(91)
                        weight = torch.randn(7, 4, generator=generator).to(dtype) / 4
                        parts = [torch.randn(3, 4, generator=generator).to(dtype) / 4
                                 for _ in range(2)]
                        shared_parts = [torch.randn(3, 7, generator=generator).to(dtype) / 4
                                        for _ in range(2)]
                        routed = parts[rank].clone()
                        if reduced:
                            dist.all_reduce(routed)
                        shared = shared_parts[rank] if shared_enabled else None
                        outputs = []
                        for late in (False, True):
                            projection = CPUProjection(weight)
                            if late:
                                feature.bind_projection(configuration(), projection)
                            sizes = []

                            def reduce(tensor):
                                sizes.append(tuple(tensor.shape))
                                # Core may trim padded output to a strided view.
                                # Pack it for Gloo; this CPU adapter does not
                                # qualify HCU's native strided collective path.
                                packed = tensor.contiguous().clone()
                                dist.all_reduce(packed)
                                return packed

                            core.tensor_model_parallel_all_reduce = reduce
                            runner = RunnerFixture(projection, routed, shared,
                                padded=padded, reduced=reduced, scale=1.7)
                            output = runner.forward(torch.zeros(3, 4, dtype=dtype),
                                torch.zeros(3, 2), shared_experts_input=torch.zeros(3, 7))
                            outputs.append(output)
                            if reduced:
                                assert sizes == ([(3, 7)] if shared_enabled else [])
                            elif late:
                                assert sizes == [(3, 7)]
                            else:
                                assert sizes == [(3, 4)] + ([(3, 7)] if shared_enabled else [])
                        # An independent unsharded FP32 linear oracle, including
                        # routed scaling and the sum of both shared TP shards.
                        expected = F.linear(sum(p.float() for p in parts) * 1.7, weight.float())
                        if shared_enabled:
                            expected += sum(p.float() for p in shared_parts)
                        for output in outputs:
                            torch.testing.assert_close(output.float(), expected,
                                rtol=0.03 if dtype == torch.bfloat16 else 1e-5,
                                atol=0.015 if dtype == torch.bfloat16 else 1e-6,
                                msg=lambda msg: f"rank={rank}, dtype={dtype}, padded={padded}, "
                                f"shared={shared_enabled}, reduced={reduced}: {msg}")
    finally:
        core.tensor_model_parallel_all_reduce = original_reduce
        dist.destroy_process_group()


def test_installed_core_forward_reduces_once_with_gloo(tmp_path):
    address = "file://" + str(tmp_path / "group")
    mp.spawn(_worker, args=(address,), nprocs=2, join=True)
