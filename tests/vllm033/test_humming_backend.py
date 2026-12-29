# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for selection, import failure and the pre-IPC agreement."""
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das.dsv41 import humming_backend as h, humming_projections as proj
from hcu_vllm_das.environment import compressor_prefill_enabled


@pytest.fixture(autouse=True)
def config(monkeypatch):
    for name in ("HCU_DSV41_HUMMING", "HCU_DSV41_HUMMING_PROJECTIONS", "HCU_DSV41_HUMMING_EXTRA",
                 "HCU_DSV41_HUMMING_MEGAMOE", "HCU_DSV41_PREFILL_HUMMING_WQB"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.environment",
                        NS(optional_custom_ops_allowed=lambda: True,
                           compressor_prefill_enabled=compressor_prefill_enabled))
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.dsa_prefill_pages", NS(
        active_prefill_pages=Mock(), is_layer_split_mooncake_producer=lambda c: c.producer))
    monkeypatch.setattr(torch.version, "hip", "mock")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: NS(
        gcnArchName="gfx938:xnack-", multi_processor_count=64))
    return NS(model_config=NS(enforce_eager=True), producer=True,
              parallel_config=NS(prefill_context_parallel_size=8, tensor_parallel_size=1))


def model():
    return NS(layers=[NS() for _ in range(40)], start_layer=0, end_layer=40,
              decoder_replay_start=20, decoder_replay_layers=object())


@pytest.mark.parametrize("value", [None, "0", "false", "1"])
def test_direct_plan_collection(monkeypatch, value):
    import subprocess
    from pathlib import Path

    if value is None:
        monkeypatch.delenv("RUN_HUMMING_PREFILL_PLAN", raising=False)
    else:
        monkeypatch.setenv("RUN_HUMMING_PREFILL_PLAN", value)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    plan = Path(__file__).with_name("test_humming_prefill_plan.py")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "--noconftest",
         "-p", "no:cacheprovider", str(plan)],
        capture_output=True, text=True, timeout=60,
    )
    expected = 6 if value == "1" else 0
    assert result.returncode == (0 if expected else pytest.ExitCode.NO_TESTS_COLLECTED), (
        result.stdout, result.stderr)
    assert result.stdout.count("::test_humming_plan_splits_uneven_pcp8[") == expected


def test_modes(monkeypatch):
    assert h.mode("MEGAMOE") == h.mode("PROJECTIONS") == "auto"
    monkeypatch.setenv("HCU_DSV41_HUMMING_PROJECTIONS", "native")
    assert h.mode("PROJECTIONS") == "native" and h.mode("MEGAMOE") == "auto"
    monkeypatch.setenv("HCU_DSV41_HUMMING", "humming")
    assert h.mode("PROJECTIONS") == h.mode("MEGAMOE") == "humming"
    monkeypatch.setenv("HCU_DSV41_HUMMING", "typo")
    with pytest.raises(ValueError):
        h.mode("MEGAMOE")
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.environment",
                        NS(optional_custom_ops_allowed=lambda: False))
    assert h.mode("MEGAMOE") == "native"


@pytest.fixture
def target_ep(config, monkeypatch):
    config.kernel_config = NS(moe_backend="deep_gemm")
    group = NS(world_size=8, cpu_group=object())
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_ep_group=lambda: group))

    def gather(out, local, *, group):
        assert not torch.is_inference_mode_enabled()
        out[:] = [local] * 8

    spy = Mock(side_effect=gather)
    monkeypatch.setattr(torch.distributed, "all_gather_object", spy)
    return spy


@pytest.mark.parametrize("master,override", [("auto", "humming"), ("humming", "native")])
def test_strict_megamoe_rejects_ordinary_backend(config, monkeypatch, target_ep, master, override):
    monkeypatch.setenv("HCU_DSV41_HUMMING", master)
    monkeypatch.setenv("HCU_DSV41_HUMMING_MEGAMOE", override)
    monkeypatch.setenv("HCU_DSV41_HUMMING_PROJECTIONS", "native")
    with torch.inference_mode(), pytest.raises(
        RuntimeError, match="requires moe_backend=deep_gemm_mega_moe, got moe_backend=deep_gemm$"
    ):
        h.validate_megamoe_backend(config)
    target_ep.assert_called_once()


@pytest.mark.parametrize("master,override,allowed,backend", [
    ("auto", "auto", True, "deep_gemm"),
    ("auto", "native", True, "deep_gemm"),
    ("native", "humming", True, "deep_gemm"),
    ("humming", "humming", False, "deep_gemm"),
    ("auto", "humming", True, "deep_gemm_mega_moe"),
])
def test_megamoe_backend_allowed(config, monkeypatch, target_ep, master, override, allowed, backend):
    config.kernel_config.moe_backend = backend
    monkeypatch.setenv("HCU_DSV41_HUMMING", master)
    monkeypatch.setenv("HCU_DSV41_HUMMING_MEGAMOE", override)
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.environment",
                        NS(optional_custom_ops_allowed=lambda: allowed))
    h.validate_megamoe_backend(config)
    target_ep.assert_called_once()


@pytest.mark.parametrize("pcp", [1, 4])
def test_megamoe_backend_excludes_non_pcp8_and_draft(config, monkeypatch, target_ep, pcp):
    config.parallel_config.prefill_context_parallel_size = pcp
    if pcp == 1:
        config.additional_config = {"_hcu_dsv41_pcp_dspark_draft": {"pcp_size": 8}}
    monkeypatch.setenv("HCU_DSV41_HUMMING", "humming")
    h.validate_megamoe_backend(config)
    target_ep.assert_not_called()


@pytest.mark.parametrize("peer,match", [
    (("deep_gemm", "invalid mode"), "EP rank 5: invalid mode"),
    (("deep_gemm_mega_moe", None), "moe_backend differs"),
])
def test_megamoe_backend_peer_error(config, target_ep, peer, match):
    def gather(out, local, *, group):
        out[:] = [local] * 8
        out[5] = peer

    target_ep.side_effect = gather
    with pytest.raises(RuntimeError, match=match):
        h.validate_megamoe_backend(config)


def test_native_skips_probe(monkeypatch):
    monkeypatch.setenv("HCU_DSV41_HUMMING", "native")
    monkeypatch.setattr(h, "probe", lambda *_: pytest.fail("must not probe"))
    proj.bind_projections(None, None)


@pytest.mark.parametrize("exc", [ImportError, OSError, AttributeError, TypeError, RuntimeError])
def test_no_partial_registration_on_probe_failure(config, monkeypatch, exc):
    monkeypatch.setenv("HCU_DSV41_HUMMING_EXTRA", "none")
    monkeypatch.setattr(h, "probe_projections", Mock(side_effect=exc("missing ABI")))
    monkeypatch.setattr(proj.prefill_wqb, "bind", Mock())
    proj.bind_projections(model(), config)
    monkeypatch.setenv("HCU_DSV41_HUMMING", "humming")
    with pytest.raises(RuntimeError, match="missing ABI"):
        proj.bind_projections(model(), config)
    proj.prefill_wqb.bind.assert_not_called()


@pytest.mark.parametrize("op", ["hip_w8a8", "hip_megamoe"])
def test_optional_import_missing(monkeypatch, config, op):
    monkeypatch.setitem(sys.modules, "humming.ops." + op, None)
    loader = h.probe_projections if op == "hip_w8a8" else lambda: h.probe_mega("cuda:0")
    provider, reason = h.probe(config, None, loader)
    assert provider is None and "ModuleNotFoundError" in reason


def test_incompatible_signature(monkeypatch, config):
    monkeypatch.setitem(sys.modules, "humming.ops.hip_w8a8",
                        NS(pack_w8a8_n32=lambda x: x, hip_w8a8_gemm=lambda x: x))
    provider, reason = h.probe(config, None, h.probe_projections)
    assert provider is None and "TypeError" in reason


def test_main_wqb_needs_default_schedule(monkeypatch, config):
    def gemm(a, w, sx, sw, *, gemm_type, weight_format, output_dtype, schedule_id):
        pass

    monkeypatch.setitem(sys.modules, "humming.ops.hip_w8a8",
                        NS(pack_w8a8_n32=lambda x: x, hip_w8a8_gemm=gemm))
    monkeypatch.setattr(h, "_require_symbols", Mock())
    provider, reason = h.probe(config, None, h.probe_projections)
    assert provider is None and "TypeError" in reason and "schedule_id" in reason
    h._require_symbols.assert_not_called()


def test_mega_needs_default_close(monkeypatch, config):
    class Pool:
        def __init__(self, group, device, *, control_group):
            pass

        def get_prefill_plan(self, spec):
            pass

        def close(self, *, collective):
            pass

    layout = Mock()
    monkeypatch.setitem(sys.modules, "humming.ops.hip_megamoe", NS(
        HummingMegaMoEPool=Pool, HummingMegaMoEPrefillPlan=Mock(),
        MoESpec=Mock(), check_n32_weight=Mock(), query_layout_v2=layout))
    monkeypatch.setitem(sys.modules, "humming.ops.hip_w4a8", NS(pack_w4a8_n32=Mock()))
    provider, reason = h.probe(config, None, lambda: h.probe_mega("cuda:0"))
    assert provider is None and "TypeError" in reason and "collective" in reason
    layout.assert_not_called()


@pytest.mark.parametrize("case", ["arch", "cu", "consumer", "graph", "tp", "pcp", "offload"])
def test_unsupported_target_never_imports(monkeypatch, config, case):
    if case in ("arch", "cu"):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: NS(
            gcnArchName="gfx936" if case == "arch" else "gfx938",
            multi_processor_count=60 if case == "cu" else 64))
    elif case == "consumer":
        config.producer = False
    elif case == "graph":
        config.model_config.enforce_eager = False
    elif case == "tp":
        config.parallel_config.tensor_parallel_size = 2
    elif case == "pcp":
        config.parallel_config.prefill_context_parallel_size = 4
    else:
        config.offload_config = NS(uva=NS(cpu_offload_gb=1))
    provider, reason = h.probe(config, None, lambda: pytest.fail("unexpected import"))
    assert provider is None and reason


@pytest.mark.parametrize("rank", range(8))
def test_fallback_even_one_peer_missing(rank):
    votes = [("auto", None)] * 8
    assert h.agree(votes) == (True, None)
    votes[rank] = ("auto", "missing library")
    assert h.agree(votes) == (False, f"rank {rank}: missing library")
    with pytest.raises(RuntimeError, match=f"rank {rank}"):
        h.agree([("humming", reason) for _, reason in votes])


def test_mismatched_settings():
    with pytest.raises(RuntimeError, match="differs across EP ranks"):
        h.agree([("auto", None)] * 7 + [("native", None)])


@pytest.mark.parametrize("wqb,cut", [("0", 19), ("run", 0), ("check", 21)])
def test_invalid_prefix_rejected_before_probe(config, monkeypatch, wqb, cut):
    monkeypatch.setattr(h, "probe_projections", Mock())
    monkeypatch.setenv("HCU_DSV41_PREFILL_HUMMING_WQB", wqb)
    core = model()
    core.decoder_replay_start = cut
    proj.bind_projections(core, config)
    monkeypatch.setenv("HCU_DSV41_HUMMING_PROJECTIONS", "humming")
    with pytest.raises(RuntimeError, match="20-layer full-batch prefix"):
        proj.bind_projections(core, config)
    h.probe_projections.assert_not_called()


@pytest.fixture
def finalized_model(config, monkeypatch):
    class Method:
        def apply(self, *args):
            return "native"

        apply_prequantized = apply

    class Attention:
        def _wq_b_proj(self, *args):
            return "native"

    def linear():
        weight = torch.ones(32, 64, dtype=torch.int8).t()
        return NS(quant_method=Method(), bias=None, weight=weight, weight_scale=torch.ones(32, 1),
                  _hcu_int8_empty_state="ready", _hcu_int8_empty_witness=object())

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    monkeypatch.setattr(proj.prefill_wqb, "_matches", lambda *_: True)
    monkeypatch.setattr(proj.prefill_wqb, "_K", 64)
    monkeypatch.setattr(proj.prefill_wqb, "_N", 32)
    for name in proj._SPEC:
        monkeypatch.setitem(proj._SPEC, name, (32, 64, 34))
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.quantization.v41_int8_consumer",
                        NS(native_channel_int8_consumer=lambda *a, **kw: True))
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.int8_wq_b", NS(HcuDSV41Int8LinearMethod=Method))
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.fp4_indexer", NS(Fp4LayerSplitPcpAttention=Attention))
    monkeypatch.setitem(sys.modules, "vllm", NS(_custom_ops=NS(scaled_int8_quant=Mock())))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    def pack(weight):
        return weight.view(torch.int32).view(1, 1, 2, 64, 4)

    monkeypatch.setattr(h, "probe_projections", lambda: (pack, Mock()))
    core = model()
    for dec in core.layers:
        dec.attn = Attention()
        dec.attn.wq_b = linear()
        dec.attn.wo_b = linear()
        dec.attn.indexer = NS(wq_b=linear())
        fused = Mock()
        dec.ffn = NS(shared_experts=NS(gate_up_proj=linear(), down_proj=linear(),
                                       forward=fused, _hcu_shared_int8_forward=fused))
    return core


@pytest.mark.parametrize("wqb", [None, "run", "check", "0"])
@pytest.mark.parametrize("selection", ["auto", "humming"])
@pytest.mark.parametrize("replay", [True, False])
def test_projection_layout(config, monkeypatch, target_ep, finalized_model, wqb, selection, replay):
    monkeypatch.setenv("HCU_DSV41_HUMMING_EXTRA", "none")
    core = finalized_model
    if not replay:
        core.decoder_replay_start = 40
        core.decoder_replay_layers = None
    monkeypatch.setenv("HCU_DSV41_HUMMING_PROJECTIONS", selection)
    if wqb is not None:
        monkeypatch.setenv("HCU_DSV41_PREFILL_HUMMING_WQB", wqb)
    pack, gemm = h.probe_projections()
    spy = Mock(wraps=pack)
    monkeypatch.setattr(h, "probe_projections", Mock(return_value=(spy, gemm)))
    with torch.inference_mode():
        if not replay and selection == "humming":
            with pytest.raises(RuntimeError, match="EP rank 0: .*20-layer full-batch prefix"):
                proj.finalize_projections(core, config)
        else:
            proj.finalize_projections(core, config)
            assert target_ep.call_args.args[1] is None
    target_ep.assert_called_once()
    if not replay:
        h.probe_projections.assert_not_called()
    expected_packs = 63 if wqb == "0" else 83
    assert spy.call_count == (expected_packs if replay else 0)
    for i, dec in enumerate(core.layers):
        active = replay and i < 20
        mlp = dec.ffn.shared_experts
        assert ("_wq_b_proj" in vars(dec.attn)) == (active and wqb != "0")
        if active and wqb != "0":
            assert dec.attn._wq_b_proj.check == (wqb == "check")
        assert ("apply" in vars(dec.attn.wo_b.quant_method)) == active
        assert ("apply" in vars(mlp.gate_up_proj.quant_method)) == active
        assert ("apply_prequantized" in vars(mlp.down_proj.quant_method)) == active
        assert ("apply" in vars(dec.attn.indexer.wq_b.quant_method)) == (active and i in (2, 8, 14))


@pytest.mark.parametrize("selection", ["auto", "humming"])
@pytest.mark.parametrize("layout", ["strided", "negative", "device", "dtype", "shape", "missing"])
def test_weight_scale_rejected_before_pack(finalized_model, selection, layout):
    layer = finalized_model.layers[0].attn.wo_b
    n = layer.weight.shape[1]
    layer.weight_scale = {
        "strided": torch.ones(n, 2)[:, :1],
        "negative": torch._neg_view(torch.ones(n, 1)),
        "device": torch.ones(n, 1, device="meta"),
        "dtype": torch.ones(n, 1, dtype=torch.float16),
        "shape": torch.ones(1, n),
        "missing": None,
    }[layout]
    pack = Mock(wraps=h.probe_projections()[0])
    args = (layer, "wo_b", (pack, Mock()), None, None, selection, 0)
    if selection == "humming":
        with pytest.raises(RuntimeError, match="wo_b required.*unsupported CT layout"):
            proj._install(*args)
    else:
        assert not proj._install(*args)
    pack.assert_not_called()
    assert "apply" not in vars(layer.quant_method)


@pytest.mark.parametrize("vector", [True, False])
def test_weight_scale_rechecked_at_dispatch(finalized_model, monkeypatch, vector):
    layer = finalized_model.layers[0].attn.wo_b
    weight = layer.weight
    k, n = weight.shape
    if vector:
        layer.weight_scale = layer.weight_scale.flatten()
    layer.scheme = NS(kernel=object())
    layer._hcu_int8_empty_witness = NS(weight=weight, data_ptr=weight.data_ptr(),
                                       scheme=layer.scheme, kernel=layer.scheme.kernel)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: weight.device.index)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    pages = NS(complete_prompts=True, has_cached_prefix=False, transport_only=False)
    rows = 1024
    x = torch.empty(rows, k, dtype=torch.bfloat16)
    quant = Mock(return_value=(torch.empty_like(x, dtype=torch.int8), torch.ones(rows, 1), None))
    pack = Mock(wraps=h.probe_projections()[0])
    gemm = Mock(return_value=torch.empty(rows, n, dtype=torch.bfloat16))
    assert proj._install(layer, "wo_b", (pack, gemm), quant, lambda: pages, "humming", 0)
    assert layer.quant_method.apply(layer, x) is gemm.return_value
    layer.weight_scale = torch.ones(n, 2)[:, :1]
    assert layer.quant_method.apply(layer, x) == "native"
    pack.assert_called_once()
    quant.assert_called_once()
    gemm.assert_called_once()


def test_strict_requires_nonempty_registration(config, monkeypatch, finalized_model):
    monkeypatch.setenv("HCU_DSV41_HUMMING_EXTRA", "none")
    monkeypatch.setenv("HCU_DSV41_HUMMING_PROJECTIONS", "humming")
    monkeypatch.setenv("HCU_DSV41_PREFILL_HUMMING_WQB", "0")
    monkeypatch.setattr(proj, "_install", Mock(return_value=False))
    with pytest.raises(RuntimeError, match="no projections were registered"):
        proj.bind_projections(finalized_model, config)


@pytest.mark.parametrize("w16,w8,override", [
    (True, True, None), (False, False, None), (False, True, None), (True, False, None),
    (True, True, ("VLLM_HCU_DSV41_COMPRESSOR_PREFILL", "on")),
    (True, True, ("HCU_DISABLE_OPS", "other,vllm_compressor_gemm")),
])
def test_default_extra_projections(monkeypatch, config, finalized_model, w16, w8, override):
    from hcu_vllm_das.dsv41 import humming_extra as extra

    assert h.mode("PROJECTIONS") == "auto"
    for dec in finalized_model.layers:
        dec.engram = NS(wkv=NS(**vars(dec.attn.wo_b)))
        dec.engram.wkv.quant_method = type(dec.attn.wo_b.quant_method)()
    probe = Mock(return_value=object())
    if not w16:
        probe.side_effect = ModuleNotFoundError("humming")
    if not w8:
        monkeypatch.setattr(h, "probe_projections", Mock(side_effect=ModuleNotFoundError("humming")))
    monkeypatch.setattr(extra, "_probe", probe)
    monkeypatch.setattr(extra, "check_engram_abi", lambda: True)
    targets = []

    def target(model, name, index):
        targets.append((name, index))
        return NS(forward=Mock()), torch.empty(1)

    monkeypatch.setattr(extra, "_target", target)
    monkeypatch.setattr(extra, "_matrix", lambda *_: True)
    monkeypatch.setattr(extra, "_Dense", Mock())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: None)
    monkeypatch.delenv("VLLM_HCU_PREFILL_COMPRESSOR_GEMM", raising=False)
    monkeypatch.delenv("VLLM_HCU_COMPRESSOR_GEMM_MODE", raising=False)
    monkeypatch.delenv("VLLM_HCU_DSV41_COMPRESSOR_PREFILL", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    if override:
        monkeypatch.setenv(*override)
    proj.bind_projections(finalized_model, config)
    probe.assert_called_once()
    expected = [("router", i) for i in range(20)]
    if not override:
        expected += [("compressor", i) for i in (2, 8, 14)] + [("single_kv", 20)]
    assert sorted(targets) == (sorted(expected) if w16 else [])
    for index, dec in enumerate(finalized_model.layers):
        assert ("apply" in vars(dec.engram.wkv.quant_method)) == (w8 and index in (1, 14))


@pytest.mark.parametrize("compatible", [True, False])
def test_engram_only_hooks_qualified_layers(monkeypatch, config, finalized_model, compatible):
    from hcu_vllm_das.dsv41 import humming_extra

    def probe():
        if not compatible:
            raise ImportError("incompatible Engram")
        return True

    monkeypatch.setattr(humming_extra, "check_engram_abi", probe)
    monkeypatch.setenv("HCU_DSV41_HUMMING_EXTRA", "engram")
    for dec in finalized_model.layers:
        dec.engram = NS(wkv=NS(**vars(dec.attn.wo_b)))
        dec.engram.wkv.quant_method = type(dec.attn.wo_b.quant_method)()
    proj.bind_projections(finalized_model, config)
    for index, dec in enumerate(finalized_model.layers):
        assert ("apply" in vars(dec.engram.wkv.quant_method)) == (compatible and index in (1, 14))
        assert ("apply" in vars(dec.attn.wo_b.quant_method)) == (index < 20)


@pytest.mark.parametrize("selection", ["auto", "humming"])
@pytest.mark.parametrize("binding", ["skipped", "replaced", "bound"])
def test_down_packs_only_for_bound_fusion(config, monkeypatch, finalized_model, selection, binding):
    monkeypatch.setenv("HCU_DSV41_HUMMING_EXTRA", "none")
    monkeypatch.setenv("HCU_DSV41_HUMMING_PROJECTIONS", selection)
    for dec in finalized_model.layers:
        mlp = dec.ffn.shared_experts
        mlp.down_proj.weight.fill_(7)
        if binding == "skipped":
            del mlp._hcu_shared_int8_forward
        elif binding == "replaced":
            mlp.forward = Mock()
    pack, gemm = h.probe_projections()
    spy = Mock(wraps=pack)
    monkeypatch.setattr(h, "probe_projections", lambda: (spy, gemm))
    proj.bind_projections(finalized_model, config)
    down_count = 20 if binding == "bound" else 0
    assert sum(call.args[0][0, 0].item() == 7 for call in spy.call_args_list) == down_count
    assert spy.call_count == 63 + down_count
    for i, dec in enumerate(finalized_model.layers):
        method = dec.ffn.shared_experts.down_proj.quant_method
        assert ("apply_prequantized" in vars(method)) == (i < down_count)


@pytest.mark.parametrize("name", ["wq_b", "wo_b"])
@pytest.mark.parametrize("failure,mode,fatal", [
    ("tuple", "auto", False), ("layout", "auto", False), ("oom", "auto", False),
    ("assert", "auto", True), ("tuple", "humming", True), ("oom", "humming", True),
])
def test_projection_pack_failure(config, monkeypatch, finalized_model, name, failure, mode, fatal):
    monkeypatch.setenv("HCU_DSV41_HUMMING_EXTRA", "none")
    # Mark just the last eligible layer. The packer must never see CT storage.
    attn = finalized_model.layers[19].attn
    layer = getattr(attn, name)
    layer.weight.fill_(7)
    good, gemm = h.probe_projections()

    def pack(w):
        if w[0, 0] != 7:
            return good(w)
        w.zero_()
        if failure == "assert":
            raise AssertionError("pack failed")
        if failure == "oom":
            raise torch.OutOfMemoryError("pack OOM")
        return (w,) if failure == "tuple" else w

    monkeypatch.setenv("HCU_DSV41_HUMMING_PROJECTIONS", mode)
    monkeypatch.setattr(h, "probe_projections", lambda: (pack, gemm))
    group = NS(world_size=8, cpu_group=object())
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_ep_group=lambda: group))
    votes = []

    def gather(peers, local, *, group):
        votes.append(local)
        peers[5] = local

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    if fatal:
        with pytest.raises(RuntimeError, match=f"EP rank 5: .*layer 19 {name}:"):
            proj.finalize_projections(finalized_model, config)
    else:
        proj.finalize_projections(finalized_model, config)
        assert votes == [None]
    assert len(votes) == 1 and torch.all(layer.weight == 7)
    if name == "wq_b":
        assert "_wq_b_proj" not in vars(attn)
    else:
        assert "apply" not in vars(layer.quant_method)


def test_disabled_rank_still_receives_peer_error(config, monkeypatch):
    monkeypatch.setenv("HCU_DSV41_HUMMING", "native")
    group = NS(world_size=8, cpu_group=object())
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_ep_group=lambda: group))

    def gather(peers, local, *, group):
        assert local is None
        peers[5] = "layer 19 wo_b: AssertionError"

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="EP rank 5: layer 19 wo_b"):
        proj.finalize_projections(None, config)


@pytest.mark.parametrize("name", ["gate_up", "down", "wo_b", "indexer"])
def test_extra_projections_preserve_native_call(name):
    candidate = object.__new__(proj._Projection)
    candidate.original = Mock(return_value="native")
    candidate.name = name
    candidate.layer = NS()
    candidate.pages = lambda: None
    candidate.device = torch.device("cpu")
    x = torch.zeros(1)
    if name == "down":
        assert candidate.apply_prequantized(candidate.layer, x_q=x, x_scale=x) == "native"
        candidate.original.assert_called_once_with(candidate.layer, x, x)
    else:
        assert candidate.apply(candidate.layer, x, bias=None) == "native"
        candidate.original.assert_called_once_with(candidate.layer, x, None)


@pytest.mark.parametrize("missing", [True, False])
def test_mega_probe_cached_per_ep_session(config, missing):
    ep = NS()
    loader = Mock(side_effect=ImportError("not installed") if missing else None)
    for _ in range(40):
        provider, reason = h.probe(config, "cuda:0", loader, ep=ep)
        assert (provider is None) == missing and bool(reason) == missing
    assert loader.call_count == 1
    h.probe(config, "cuda:0", loader, ep=NS())
    assert loader.call_count == 2


@pytest.mark.parametrize("name,minimum", [
    ("gate_up", 1024), ("down", 1024), ("wo_b", 1024), ("indexer", 2048)])
@pytest.mark.parametrize("case", ["minimum", "above", 1152, 1153, 1536, 1537, 1664, 1792, 1793,
                                  4095, 4096, 4097, 16384])
def test_projection_threshold_and_schedule(monkeypatch, name, minimum, case):
    rows = {"minimum": minimum, "above": minimum + 1}.get(case, case)
    schedule = 35 if name == "gate_up" else 34
    assert proj._SPEC[name][2] == schedule
    monkeypatch.setitem(proj._SPEC, name, (32, 64, schedule))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    weight = torch.zeros(32, 64, dtype=torch.int8).t()
    scheme = NS(kernel=object())
    witness = NS(weight=weight, data_ptr=weight.data_ptr(), kernel=scheme.kernel, scheme=scheme)
    layer = NS(weight=weight, weight_scale=torch.ones(32, 1), scheme=scheme,
               _hcu_int8_empty_state="ready", _hcu_int8_empty_witness=witness)
    pages = NS(complete_prompts=True, has_cached_prefix=False, transport_only=False)
    original = Mock(return_value="native")
    q = torch.empty(rows, 64, dtype=torch.int8)
    sx = torch.ones(rows, 1)
    quant = Mock(return_value=(q, sx, None))
    pack = Mock(return_value=torch.zeros(1, 1, 2, 64, 4, dtype=torch.int32))
    gemm = Mock(return_value=torch.empty(rows, 32, dtype=torch.bfloat16))
    op = proj._Projection(name, layer, original, (pack, gemm), quant, lambda: pages)
    if rows < minimum or (name in ("gate_up", "wo_b") and rows in (1537, 1664, 1792)):
        assert op.apply(layer, torch.empty(rows, 64, dtype=torch.bfloat16)) == "native"
        original.assert_called_once()
        quant.assert_not_called()
        gemm.assert_not_called()
        return
    if name == "down":
        assert op.apply_prequantized(layer, q, sx) is gemm.return_value
        quant.assert_not_called()
        assert op.apply_prequantized(layer, q[:minimum-1], sx[:minimum-1]) == "native"
        assert op.apply_prequantized(layer, q, sx[:-1]) == "native"
        assert original.call_count == 2
    else:
        x = torch.empty(rows, 64, dtype=torch.bfloat16)
        assert op.apply(layer, x) is gemm.return_value
        assert op.apply(layer, x[:minimum-1]) == "native"
        original.assert_called_once()
        quant.assert_called_once()
    gemm.assert_called_once()
    assert gemm.call_args.args[2] is sx
    assert gemm.call_args.kwargs["schedule_id"] == (0 if rows <= 1152 else schedule)
    if name != "down":
        quant.return_value = (q, sx[:-1], None)
        with pytest.raises(RuntimeError, match="dynamic INT8"):
            op.apply(layer, x)
        gemm.assert_called_once()
