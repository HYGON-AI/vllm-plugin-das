# SPDX-License-Identifier: Apache-2.0
"""CPU comparisons with the installed Core 0.33 grouped router."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.model_executor.layers.fused_moe.router import grouped_topk_router as core
from hcu_vllm_das.models.hy_v4_flash import fused_routing as target
from hcu_vllm_das.models.hy_v4_flash.megamoe_w4a8 import FlashMegaMoEConfig


@pytest.fixture
def reference(monkeypatch):
    # Compare the native PyTorch body on CPU, bypassing AITER and Inductor.
    fn = getattr(core.grouped_topk, "_torchdynamo_orig_callable", core.grouped_topk)
    monkeypatch.setattr(core, "grouped_topk", fn)
    monkeypatch.setattr(core.rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)
    monkeypatch.setattr(core.envs, "VLLM_USE_FUSED_MOE_GROUPED_TOPK", False)
    monkeypatch.setattr(core.envs, "VLLM_BATCH_INVARIANT", False)
    return fn


def router(bias):
    return core.GroupedTopKRouter(
        top_k=16, global_num_experts=512, num_expert_group=1, topk_group=1,
        renormalize=True, scoring_func="sigmoid", routed_scaling_factor=3.998,
        e_score_correction_bias=bias, skip_padding=True,
    )


def compare(actual, expected):
    # No reordering before the comparison: ordering affects the expert sum.
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("style", ["random", "negative_bias", "tie_16", "flat"])
def test_single_group_preserves_slot_order_and_unbiased_weights(
        reference, monkeypatch, dtype, sort, style):
    monkeypatch.setattr(core.envs, "VLLM_BATCH_INVARIANT", sort)
    gen = torch.Generator().manual_seed(1215)
    logits = torch.randn((11, 512), generator=gen, dtype=dtype)
    bias = torch.randn(512, generator=gen) / 10
    scale = 3.998
    if style == "negative_bias":
        bias.sub_(2)
    elif style == "tie_16":
        bias.zero_()
        logits[:, :15] = 3
        logits[:, 15:25] = 1
        logits[:, 25:] = -1
    elif style == "flat":
        bias.zero_()
        logits.zero_()
        scale = 1.0
    expected = reference(torch.empty(11, 1536), logits, 16, True, 1, 1, "sigmoid", scale, bias)
    actual = target._single_group_topk(logits, bias, scale, sort)
    compare(actual, expected)


@pytest.fixture
def binding(reference, monkeypatch):
    import vllm.config
    import vllm.distributed
    import vllm.forward_context

    cfg = NS(
        additional_config={"hy4_flash_megamoe": True, "hyv4_flash_single_group": True},
        model_config=NS(hf_text_config=NS(model_type="hy_v4_flash")),
        kernel_config=NS(moe_backend="deep_gemm_mega_moe"),
        parallel_config=NS(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
            prefill_context_parallel_size=16, decode_context_parallel_size=1,
            enable_expert_parallel=True, enable_elastic_ep=False, enable_eplb=False,
            all2all_backend="deepep_high_throughput",
        ),
    )
    ep = NS(world_size=16)
    context = NS(is_padding=None)
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(vllm.distributed, "get_ep_group", lambda: ep)
    monkeypatch.setattr(core.envs, "VLLM_MOE_SKIP_PADDING", True)
    for mod in (vllm.forward_context, core):
        monkeypatch.setattr(mod, "is_forward_context_available", lambda: True)
        monkeypatch.setattr(mod, "get_forward_context", lambda: context)
    monkeypatch.setattr(target, "_compiled_single_group", lambda: target._single_group_topk)

    def bind(r, quant=None):
        if quant is None:
            quant = object.__new__(FlashMegaMoEConfig)
        # Only bypass the existing availability guard during router construction.
        with patch.object(torch.cuda, "is_available", return_value=True):
            target.bind_native_fused_router(r, quant)

    return NS(config=cfg, ep=ep, context=context, bind=bind)


@pytest.mark.parametrize("dtype", [None, torch.int32, torch.int64])
@pytest.mark.parametrize("rows", [1, 6, 2318, 4608])
def test_instance_padding_capture_eplb_and_final_dtype(binding, rows, dtype):
    gen = torch.Generator().manual_seed(1215)
    logits = torch.randn((rows, 512), generator=gen)
    hidden = torch.empty((rows, 1536), dtype=torch.bfloat16)
    bias = torch.linspace(-.2, .2, 512)
    native, fast = router(bias), router(bias)
    binding.bind(fast)
    binding.bind(fast)
    assert native._compute_routing.__func__ is core.GroupedTopKRouter._compute_routing
    assert fast._compute_routing.__func__ is target._compute_single_group
    binding.context.is_padding = torch.arange(rows + 2) % 3 == 2
    logits[binding.context.is_padding[:rows]] = float("nan")
    expected = native.select_experts(hidden, logits, dtype)
    compare(fast.select_experts(hidden, logits, dtype), expected)
    captured = []
    fast.set_capture_fn(captured.append)
    fast._apply_eplb_mapping = lambda ids: torch.where(ids < 0, ids, 511 - ids)
    weights, physical = fast.select_experts(hidden, logits, dtype)
    assert len(captured) == 1 and captured[0].dtype == torch.int32
    assert torch.equal(captured[0], expected[1].int())
    compare((weights, physical), (expected[0], torch.where(
        expected[1] < 0, expected[1], 511 - expected[1])))


@pytest.mark.parametrize("case", [
    "default", "false", "string", "decoder", "pcp8", "tp2", "no_ep", "ep8",
    "wrong_model", "wrong_backend", "wrong_quant", "no_mega", "multi_group", "no_bias",
])
def test_no_binding_outside_opted_in_flash_producer(binding, case):
    cfg = binding.config
    p = cfg.parallel_config
    r = router(torch.zeros(512))
    quant = None
    if case == "default":
        del cfg.additional_config["hyv4_flash_single_group"]
    elif case == "false":
        cfg.additional_config["hyv4_flash_single_group"] = False
    elif case == "string":
        cfg.additional_config["hyv4_flash_single_group"] = "false"
    elif case == "decoder":
        p.prefill_context_parallel_size, p.data_parallel_size = 1, 16
    elif case == "pcp8":
        p.prefill_context_parallel_size = 8
    elif case == "tp2":
        p.tensor_parallel_size = 2
    elif case == "no_ep":
        p.enable_expert_parallel = False
    elif case == "ep8":
        binding.ep.world_size = 8
    elif case == "wrong_model":
        cfg.model_config.hf_text_config.model_type = "hy_v4"
    elif case == "wrong_backend":
        cfg.kernel_config.moe_backend = "deep_gemm"
    elif case == "wrong_quant":
        quant = object()
    elif case == "no_mega":
        cfg.additional_config["hy4_flash_megamoe"] = False
    elif case == "multi_group":
        r.num_expert_group = 2
    elif case == "no_bias":
        r.e_score_correction_bias = None
    binding.bind(r, quant)
    assert r._compute_routing.__func__ is core.GroupedTopKRouter._compute_routing
