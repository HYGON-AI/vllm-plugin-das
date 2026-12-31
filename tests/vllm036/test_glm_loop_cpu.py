# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 slot, gate, quantization and MTP contracts on the 0.36 plugin."""
from inspect import unwrap
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models.glm_loop.common.layout import (
    check_glm_loop_gate_weights,
    compute_glm_loop_damp_beta,
    expand_glm_loop_config,
    remap_glm_loop_weight_name,
)
from hcu_vllm_das.models.glm_loop.registration import draft_override, rust_media_args


@pytest.mark.parametrize("reverse", [False, True])
def test_backport_graph_defaults_are_additive_and_reversible(monkeypatch, reverse):
    from vllm.config import vllm as core
    from hcu_vllm_das.graph_defaults import register_breakable_architectures
    from hcu_vllm_das.hy41_flash import _FLASH_ARCHES
    from hcu_vllm_das.models.glm_loop.registration import TARGETS

    from hcu_adapter.infra.native_namespace import bind_native
    from hcu_vllm_das.models.ling_csa.registration import BAILING_ARCHES

    def defaults():
        return frozenset({"native"})

    class Config:
        # A prior load_general_plugins() may already have registered every
        # group on the live Core class. Isolate this mock platform's policy.
        _uses_breakable_cudagraph_by_default = bind_native(
            unwrap(core.VllmConfig._uses_breakable_cudagraph_by_default),
            {"default_breakable_cudagraph_architectures": defaults},
        )

    hcu = type("HCU", (), {"__module__": "hcu_adapter.bridges.vllm"})
    module = NS(VllmConfig=Config, current_platform=hcu(),
                default_breakable_cudagraph_architectures=defaults)

    groups = [TARGETS, _FLASH_ARCHES, BAILING_ARCHES]
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    for names in reversed(groups) if reverse else groups:
        register_breakable_architectures(module, names)
    policy = Config._uses_breakable_cudagraph_by_default
    register_breakable_architectures(module, TARGETS)
    assert Config._uses_breakable_cudagraph_by_default is policy
    cfg = Config()
    cfg.compilation_config = NS()
    for arch in (*TARGETS, *_FLASH_ARCHES, *BAILING_ARCHES, "native", "other"):
        for outer, text in (([arch], []), ([], [arch])):
            cfg.model_config = NS(architectures=outer, hf_text_config=NS(architectures=text))
            assert policy(cfg) == (arch != "other")
    cfg.model_config = NS(architectures=["GlmLoopForConditionalGeneration"])
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    assert not core.VllmConfig._maybe_enable_breakable_cudagraph(cfg)
    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH")
    assert core.VllmConfig._maybe_enable_breakable_cudagraph(cfg)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not policy(cfg)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    module.current_platform = object()
    assert not policy(cfg)
    cfg.model_config = NS(architectures=["native"])
    assert policy(cfg)


@pytest.mark.parametrize("explicit", [False, True])
def test_packed_sparse_backend_selection(monkeypatch, explicit):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum as Backend
    from hcu_vllm_das.models.glm_loop import registration

    monkeypatch.setattr(registration.GlmMoeDsaForCausalLM, "verify_and_update_config",
                        staticmethod(lambda cfg: None))
    verify = registration.GlmLoopModelConfig.verify_and_update_config
    attention = NS(backend=Backend.FLASHMLA_SPARSE if explicit else None)
    cfg = NS(model_config=NS(hf_text_config=NS(loop_swa_window=128)),
             additional_config={}, attention_config=attention,
             cache_config=NS(cache_dtype="fp8_ds_mla"))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    with pytest.raises(ValueError, match="custom ops"):
        verify(cfg)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    verify(cfg)
    assert attention.backend is (Backend.FLASHMLA_SPARSE if explicit else None)
    assert attention.sparse_mla_force_mqa
    attention.backend = Backend.ROCM_AITER_MLA_SPARSE
    with pytest.raises(ValueError, match="requires FLASHMLA_SPARSE"):
        verify(cfg)


@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "fp8_e4m3", "fp8_e5m2"])
@pytest.mark.parametrize("explicit", [False, True])
def test_sparse_registration_preserves_core_selection(monkeypatch, dtype, explicit):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum as Backend
    from hcu_vllm_das.models.glm_loop import registration

    monkeypatch.setattr(registration.GlmMoeDsaForCausalLM, "verify_and_update_config",
                        staticmethod(lambda cfg: None))
    requested = Backend.FLASHMLA_SPARSE if explicit else None
    cfg = NS(model_config=NS(hf_text_config=NS(loop_swa_window=128)),
             additional_config={}, attention_config=NS(backend=requested),
             cache_config=NS(cache_dtype=dtype))
    # The platform validates explicit combinations, including E5M2, after
    # model config verification. Auto must reach it unchanged on every pass.
    for flag in ("0", "1"):
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", flag)
        registration.GlmLoopModelConfig.verify_and_update_config(cfg)
        assert cfg.attention_config.backend is requested
        assert cfg.cache_config.cache_dtype == dtype
        assert cfg.attention_config.sparse_mla_force_mqa


def test_glm_rust_image_processor_is_frontend_only():
    hf = NS(model_type="glm_loop", architectures=["GlmLoopForConditionalGeneration"],
            vision_config=NS())
    cfg = NS(hf_config=hf, multimodal_config=NS())
    payload = {"model": "/weights", "hf_overrides": {"custom": True}}
    build = rust_media_args(lambda args, model_config: payload)
    result = build(NS(), cfg)
    assert result == {"model": "/weights",
                      "hf_overrides": {"model_type": "glm5_next", "custom": True}}
    assert hf.model_type == "glm_loop"
    assert payload["hf_overrides"] == {"custom": True}
    assert build(NS(language_model_only=True), cfg) is payload
    assert build(NS(), None) is payload
    for key, value in (("model_type", "other"), ("architectures", ["Other"]),
                       ("vision_config", None)):
        other = NS(**{**vars(hf), key: value})
        assert build(NS(), NS(hf_config=other, multimodal_config=NS())) is payload
    for value in ({"model_type": "explicit"}, "custom"):
        payload["hf_overrides"] = value
        assert build(NS(), cfg) is payload
    payload.clear()
    assert build(NS(), cfg) == {"hf_overrides": {"model_type": "glm5_next"}}
    assert not payload
    cfg.multimodal_config = None
    assert build(NS(), cfg) is payload


def test_glm_render_detects_patch_reordering_and_wrong_placeholder():
    import base64
    import msgspec
    from tools.diagnostics.check_glm_image_render import compare

    def field(x):
        raw = msgspec.msgpack.Ext(3, bytes(x.view(torch.uint8).flatten().tolist()))
        return {"data": [str(x.dtype).removeprefix("torch."), list(x.shape), raw]}

    grid = torch.tensor([1, 2, 2])
    pixels = torch.arange(12).view(4, 3).bfloat16()
    payload = {"image_grid_thw": field(grid), "pixel_values": field(pixels)}
    encoded = base64.b64encode(msgspec.msgpack.encode(payload)).decode()
    slot = {"offset": 1, "length": 1, "is_embed": [True]}
    reply = {"token_ids": [10, 42, 11],
             "features": {"kwargs_data": {"image": [encoded]},
                          "mm_placeholders": {"image": [slot]}}}
    ref = {"image_grid_thw": grid[None, :], "pixel_values": pixels}
    assert compare(reply, ref, image_token_id=42) == 1
    with pytest.raises(AssertionError):
        compare(reply, {**ref, "pixel_values": pixels.flip(0)}, image_token_id=42)
    for ids in ([10, 11], [10, 41, 11], [42, 42, 11], [10, 42, 11, 42]):
        with pytest.raises(ValueError, match="placeholder"):
            compare({**reply, "token_ids": ids}, ref, image_token_id=42)
    for field, wrong in (("offset", -1), ("offset", True), ("offset", 2),
                         ("length", True), ("is_embed", [False]), ("is_embed", [1])):
        previous = slot[field]
        slot[field] = wrong
        with pytest.raises(ValueError, match="placeholder"):
            compare(reply, ref, image_token_id=42)
        slot[field] = previous


def text_config(cycles=2):
    return NS(model_type="glm_loop_text", num_hidden_layers=78,
              loop_prelude_layers=26, loop_layers=28, loop_cycles=cycles,
              loop_coda_layers=24, loop_swa_window=128, index_topk=2048,
              indexer_types=["full"] * 78, num_nextn_predict_layers=1,
              quantization_config={"ignored_layers": ["model.layers.26.mlp",
                                                      "model.layers.54.mlp"]})


@pytest.mark.parametrize("cycles", [2, 3])
def test_loop_slot_aliases_and_quantization(cycles):
    cfg = text_config(cycles)
    layout = expand_glm_loop_config(cfg)
    assert layout == expand_glm_loop_config(cfg)
    coda = 26 + cycles * 28
    assert cfg.num_hidden_layers == coda + 24
    assert layout.effective_to_physical == (
        tuple(range(26)) + tuple(range(26, 54)) * cycles + tuple(range(54, 78))
    )
    assert cfg.quantization_config["ignored_layers"] == [
        f"model.layers.{26 + i * 28}.mlp" for i in range(cycles + 1)
    ]
    for layer in range(78):
        name = f"model.layers.{layer}.mlp.gate.weight"
        target = layer if layer < 54 else layer + coda - 54
        assert remap_glm_loop_weight_name(name, layout) == f"model.layers.{target}.mlp.gate.weight"
    assert remap_glm_loop_weight_name("model.layers.78.eh_proj.weight", layout) is None


def test_gate_mapping_and_numerics():
    layout = expand_glm_loop_config(text_config())
    names = [remap_glm_loop_weight_name(f"loop_region_gate_1_{i}.{suffix}", layout)
             for i in range(2) for suffix in ("weight", "bias")]
    check_glm_loop_gate_weights(layout, names)
    with pytest.raises(RuntimeError, match="missing damp gates"):
        check_glm_loop_gate_weights(layout, names[:-1])
    gate = torch.nn.Linear(8, 1)
    x = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps)
    torch.testing.assert_close(compute_glm_loop_damp_beta(gate, x), gate(norm).sigmoid())


def test_draft_is_physical_and_does_not_mutate_target():
    cfg = NS(model_type="glm_loop", get_text_config=lambda: text,
             quantization_config={"quant_method": "compressed-tensors"})
    from hcu_vllm_das.models.glm_loop.config import GlmLoopTextConfig
    text = GlmLoopTextConfig(**vars(text_config()))
    expand_glm_loop_config(text)
    rewrite = draft_override(lambda config, overrides: overrides)
    draft = rewrite(cfg)
    assert draft.num_hidden_layers == 78 and text.num_hidden_layers == 106
    assert draft.architectures == ["GlmLoopMTPModel"] and draft.n_predict == 1
    assert draft.quantization_config == cfg.quantization_config
    assert draft.quantization_config is not cfg.quantization_config
    assert rewrite(NS(model_type="other"), {"x": 1}) == {"x": 1}
    assert rewrite(cfg, {"manual": True}) == {"manual": True}
    text.num_nextn_predict_layers = 0
    with pytest.raises(ValueError, match="num_nextn"):
        rewrite(cfg)


@pytest.mark.parametrize("reverse", [True, False])
def test_channel_indexer_recovers_bf16_rows(reverse):
    from hcu_vllm_das.quantization.indexer_weights import bf16_indexer_weights

    key = "model.layers.0.self_attn.indexer.wk.weight"
    matrix = torch.tensor([[3, -5], [7, -8]], dtype=torch.int8)
    scale = torch.tensor([[0.125], [0.25]])
    pair = [(key, matrix), (key + "_scale", scale)]
    other = ("model.layers.0.self_attn.indexer.wq_b.weight", matrix)
    result = dict(bf16_indexer_weights([other, *(pair[::-1] if reverse else pair)]))
    assert result[other[0]] is matrix
    torch.testing.assert_close(result[key], torch.tensor(
        [[0.375, -0.625], [1.75, -2.0]], dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="unpaired"):
        list(bf16_indexer_weights(pair[:1]))
    with pytest.raises(ValueError, match="per-output-channel"):
        list(bf16_indexer_weights([pair[0], (key + "_scale", scale.flatten())]))


@pytest.mark.parametrize("orphan", ["weight", "weight_scale"])
def test_loop_draft_can_skip_target_half_pair_before_remapping(monkeypatch, orphan):
    from hcu_vllm_das.models.glm_loop.hcu import mtp

    monkeypatch.setattr(mtp.DeepseekV32MTP, "load_weights", lambda self, weights: dict(weights))
    monkeypatch.setattr(mtp.DeepseekV32MTP, "is_unused_checkpoint_weight",
                        lambda self, name: name.startswith("model.layers.0."))
    model = object.__new__(mtp.GlmLoopMTP)
    torch.nn.Module.__init__(model)
    model.quant_config = None
    stem = "model.language_model.layers.0.self_attn.indexer.wk."
    draft = stem.replace(".0.", ".78.")
    weight = torch.tensor([[4, -2]], dtype=torch.int8)
    scale = torch.tensor([[0.25]])
    leftover = (stem + orphan, weight if orphan == "weight" else scale)
    loaded = model.load_weights([(draft + "weight_scale", scale), leftover, (draft + "weight", weight)])
    assert loaded[model._checkpoint_name(leftover[0])] is leftover[1]
    torch.testing.assert_close(loaded[model._checkpoint_name(draft + "weight")],
                               torch.tensor([[1., -0.5]], dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="unpaired"):
        model.load_weights([(draft + "weight", weight), leftover])


@torch.no_grad()
def test_loop_load_plan_preserves_coda_and_gate_ownership(monkeypatch):
    from hcu_vllm_das.models.glm_loop.hcu import model
    from vllm.distributed.weight_transfer.base import ParamMeta
    from vllm.model_executor.model_loader import reload, utils
    from vllm.model_executor.model_loader.reload import direct, lifecycle

    def load(self, weights):
        loaded = set()
        for name, tensor in weights:
            self.get_parameter(name).copy_(tensor)
            loaded.add(name)
        return loaded

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)
    monkeypatch.setattr(model.DeepseekV32ForCausalLM, "load_weights", load)
    monkeypatch.setattr(utils, "process_weights_after_loading",
                        lambda reader, *_: reader.process_weights_after_loading())
    cls = model.GlmLoopForCausalLM
    reader = object.__new__(cls)
    torch.nn.Module.__init__(reader)
    reader.quant_config = None
    module = reader.model = torch.nn.Module()
    module.loop_layout = expand_glm_loop_config(text_config())
    module.loop_damp_gates = torch.nn.ModuleList([torch.nn.Linear(3, 1) for _ in range(2)])
    idx = module
    for part in "layers.82.self_attn.indexer".split("."):
        idx.add_module(part, torch.nn.Module())
        idx = getattr(idx, part)
    fused = torch.zeros(3, 3, dtype=torch.bfloat16)
    for name, rows in (("wk", fused[:2]), ("weights_proj", fused[2:])):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(rows, requires_grad=False)
        idx.add_module(name, layer)
    prefix = "model.layers.54.self_attn.indexer."
    inputs = {prefix + "wk.weight": torch.ones(2, 3, dtype=torch.int8),
              prefix + "wk.weight_scale": torch.ones(2, 1),
              prefix + "weights_proj.weight": torch.ones(1, 3, dtype=torch.bfloat16)}
    inputs.update({f"loop_region_gate_1_{n}": torch.ones_like(t)
                   for n, t in module.loop_damp_gates.named_parameters()})
    direct.track_loaded_params(reader)
    reader.load_weights(inputs.items())
    direct.record_checkpoint_layout(reader)
    reader.process_weights_after_loading()
    for step in (1, 2):
        reload.start_reload(reader)
        if step == 1:
            metadata = [ParamMeta(k, v.dtype, tuple(v.shape)) for k, v in inputs.items()]
            plan = reload.plan_loads(reader, metadata)
            assert plan.get_dest(prefix + "weights_proj.weight") is None
            assert all(plan.get_dest(k) is None for k in inputs if k.startswith("loop_region_gate_"))
        reader._hcu_ple_weight_update("start")
        inputs[prefix + "wk.weight_scale"].fill_(step)
        inputs["loop_region_gate_1_1.bias"].fill_(-step)
        reload.load_planned(reader, plan, inputs.items())
        reader._hcu_ple_weight_update("validate")
        reload.finish_reload(reader, NS(), torch.device("cpu"))
        reader._hcu_ple_weight_update("end")
        assert module.loop_damp_gates[1].bias.item() == -step
        assert torch.all(fused[:2] == step) and torch.all(fused[2:] == 1)


@pytest.mark.parametrize("draft", [True, False])
@pytest.mark.parametrize("scale_first", [True, False])
def test_loop_update_pairs_before_remapping(monkeypatch, draft, scale_first):
    from hcu_vllm_das.models.glm_loop.common.multimodal import GlmLoopForConditionalGeneration
    from hcu_vllm_das.models.glm_loop.hcu import model, mtp

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    base = mtp.DeepseekV32MTP if draft else model.DeepseekV32ForCausalLM
    monkeypatch.setattr(base, "load_weights", lambda self, weights: dict(weights))
    reader = object.__new__(mtp.GlmLoopMTP if draft else model.GlmLoopForCausalLM)
    torch.nn.Module.__init__(reader)
    reader.quant_config = None
    if draft:
        monkeypatch.setattr(base, "is_unused_checkpoint_weight",
                            lambda self, name: not name.startswith("model.layers.78."))
        key = "model.language_model.layers.78.self_attn.indexer.wk.weight"
        expected = reader._checkpoint_name(key)
        root = reader
    else:
        reader.model = NS(loop_layout=expand_glm_loop_config(text_config()))
        key = "model.layers.54.self_attn.indexer.wk.weight"
        expected = key.replace(".54.", ".82.")
        root = object.__new__(GlmLoopForConditionalGeneration)
        torch.nn.Module.__init__(root)
        root.language_model = reader
    pair = [(key, torch.tensor([[4, -2]], dtype=torch.int8)),
            (key + "_scale", torch.tensor([[0.25]]))]
    if scale_first:
        pair.reverse()
    hook = root._hcu_ple_weight_update
    hook("start")
    assert not reader.load_weights(pair[:1])
    loaded = reader.load_weights(pair[1:])
    hook("validate")
    hook("end")
    assert set(loaded) == {expected}
    torch.testing.assert_close(loaded[expected], torch.tensor([[1., -0.5]], dtype=torch.bfloat16))
    hook("start")
    assert not reader.load_weights(pair[:1])
    if not draft:
        gates = [(f"loop_region_gate_1_{i}.{part}", torch.ones(1))
                 for i in range(2) for part in ("weight", "bias")]
        reader.load_weights(gates[:1])
    with pytest.raises(ValueError, match="unpaired"):
        hook("validate")
    hook("abort")
    if not draft:
        hook("start")
        reader.load_weights(gates[1:])
        hook("validate")
        with pytest.raises(RuntimeError, match="missing damp gates"):
            reader.process_weights_after_loading()
        hook("abort")
    with pytest.raises(ValueError, match="unpaired"):
        reader.load_weights(pair[1:])


@pytest.mark.parametrize("tp_size,expected", [(1, False), (8, True)])
def test_defer_only_tensor_parallel_output(monkeypatch, tp_size, expected):
    from hcu_vllm_das.models.glm_loop.hcu import model

    moe = NS(skip_final_all_reduce=False, moe_parallel_config=NS(
        use_mori_epv1_kernels=False, use_mori_epv2_kernels=False,
    ))
    monkeypatch.setattr(model, "GlmLoopHCUAttention", lambda **kw: torch.nn.Identity())
    monkeypatch.setattr(model, "DeepseekV2MoE", lambda **kw: NS(experts=NS(moe_config=moe)))
    monkeypatch.setattr(model, "RMSNorm", lambda *args, **kw: torch.nn.Identity())
    vllm = NS(quant_config=None, parallel_config=NS(tensor_parallel_size=tp_size))
    cfg = NS(hidden_size=6144, n_routed_experts=256, first_k_dense_replace=3,
             rms_norm_eps=1e-5)
    model.GlmLoopHCUDecoderLayer(vllm, "model.layers.3", config=cfg)
    assert moe.skip_final_all_reduce is expected


def test_local_mla_respects_master_and_native_metadata(monkeypatch):
    import sys
    from hcu_vllm_das.models.glm_loop.hcu.local_sparse import local_sparse_provider

    cfg = NS(cache_config=NS(cache_dtype="auto"))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert local_sparse_provider(cfg) is None
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")
    monkeypatch.setitem(sys.modules, "aiter", NS(get_mla_metadata_info_v1=lambda: None))
    assert local_sparse_provider(cfg) is None
    monkeypatch.setitem(sys.modules, "aiter", NS())
    parallel = NS(prefill_context_parallel_size=2, decode_context_parallel_size=1)
    cfg = NS(parallel_config=parallel, cache_config=NS(cache_dtype="fp8_ds_mla"))
    with pytest.raises(ValueError, match="PCP1"):
        local_sparse_provider(cfg)
    parallel.prefill_context_parallel_size = 1
    with pytest.raises(ValueError, match="BF16"):
        local_sparse_provider(cfg)


def test_e5m2_requires_local_cache_even_with_native_metadata(monkeypatch):
    import sys
    from hcu_vllm_das.models.glm_loop.hcu.local_sparse import local_sparse_provider

    parallel = NS(prefill_context_parallel_size=1, decode_context_parallel_size=1)
    cfg = NS(parallel_config=parallel, cache_config=NS(cache_dtype="fp8_e5m2"))
    monkeypatch.setitem(sys.modules, "aiter", NS(get_mla_metadata_info_v1=lambda: None))
    provider = object()
    monkeypatch.setitem(sys.modules, "flash_mla.flash_mla_interface",
                        NS(flash_mla_sparse_fwd=provider))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    with pytest.raises(ValueError, match="fp8_e5m2"):
        local_sparse_provider(cfg)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")
    assert local_sparse_provider(cfg) is provider
    parallel.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="DCP1"):
        local_sparse_provider(cfg)
    cfg.cache_config.cache_dtype = "fp8_e4m3"
    assert local_sparse_provider(cfg) is None


def test_glm_loop_hcu_banks_use_actual_page_stride(monkeypatch):
    """A padded cache has more physical rows per page than its logical block size."""
    from hcu_vllm_das.models.glm_loop.hcu import banks

    seen = []

    def convert(requests, table, ids, **kwargs):
        seen.append(kwargs["BLOCK_STRIDE_ROWS"])
        return ids, torch.ones(ids.shape[0], dtype=torch.int32)

    monkeypatch.setattr(banks, "convert_logical_to_global_index", convert)
    monkeypatch.setattr(banks, "_compact_dcp_indices", lambda ids, counts: (counts, ids))
    impl = banks.SparseBanks(NS())
    meta = NS(block_size=64, req_id_per_token=torch.zeros(1), block_table=torch.zeros(1, 2))
    for width, stride in ((2048, 2), (128, 3)):
        kv = torch.empty(3 * stride, 64, 576, dtype=torch.bfloat16)[::stride]
        impl.build_sparse_bank_csr(impl.prepare_sparse_bank(width), kv,
                                   torch.zeros(1, width, dtype=torch.int32), meta)
    assert seen == [128, 192]
