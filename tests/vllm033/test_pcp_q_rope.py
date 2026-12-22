# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Contracts for the optional in-place PCP query rotation."""

from hcu_vllm_das.adapter_api import adapter_module as _adapter_module
from types import SimpleNamespace

import pytest
import torch
from test_pcp_merge_contracts import prefill_runtime_targets  # noqa: F401

hcu_config = _adapter_module('hcu_config')
from hcu_adapter.kernels import pcp_fork, pcp_rope_policy
from hcu_vllm_das import inverse_rope_hcu, pcp_q_rope, v41_pcp, v41_pcp_activation


@pytest.fixture
def isolated_q_rope(monkeypatch):
    for name in ("_q_rope_provider", "_q_rope_binding", "_q_rope_failure"):
        monkeypatch.setattr(pcp_fork, name, None)
    monkeypatch.setenv("HCU_VLLM_PCP_IMPL", "native")
    monkeypatch.setenv("VLLM_HCU_DSV41_PCP_ATTENTION", "1")
    monkeypatch.setenv("HCU_DISABLE_OPS", "")
    monkeypatch.delenv(pcp_rope_policy.MODE_VARIABLE, raising=False)
    monkeypatch.setattr(pcp_rope_policy, "_process_arch", lambda _pid: "gfx938")
    monkeypatch.setattr(hcu_config, "load", lambda: {
        "ops": {"vllm_inverse_rope": "stock"}, "overrides": {},
    })


def test_q_rope_policy(monkeypatch, isolated_q_rope):
    ops = {}
    monkeypatch.setattr(hcu_config, "load", lambda: {"ops": ops, "overrides": {}})
    monkeypatch.setenv("HCU_DISABLE_OPS", "")
    assert pcp_fork.q_rope_selected()
    ops[pcp_fork.Q_ROPE_OP] = "stock"
    assert not pcp_fork.q_rope_selected()
    ops[pcp_fork.Q_ROPE_OP] = "hcu"
    assert pcp_fork.q_rope_selected()
    for op in (pcp_fork.Q_ROPE_OP, pcp_fork.OP_NAME):
        monkeypatch.setenv("HCU_DISABLE_OPS", op)
        assert not pcp_fork.q_rope_selected()


def test_compile_factor_distinguishes_the_two_rope_policies(
        monkeypatch, isolated_q_rope):
    activation = v41_pcp_activation
    ops = {"vllm_inverse_rope": "stock", pcp_fork.Q_ROPE_OP: "stock"}
    monkeypatch.setattr(hcu_config, "load", lambda: {"ops": ops, "overrides": {}})
    monkeypatch.setattr(activation, "pcp_enabled", lambda: True)
    monkeypatch.setattr(activation, "host_enabled", lambda: False)
    monkeypatch.setattr(activation, "fp4_selected", lambda: False)
    monkeypatch.setattr(activation, "_profile_policy", lambda: True)

    stock = (True, False, True)
    assert activation.policy_factor() == stock
    ops[pcp_fork.Q_ROPE_OP] = "hcu"
    assert activation.policy_factor() == (*stock, "q_rope_hcu")
    ops["vllm_inverse_rope"] = "hcu"
    assert activation.policy_factor() == (*stock, "hcu", "q_rope_hcu")
    monkeypatch.setenv("HCU_DISABLE_OPS", pcp_fork.Q_ROPE_OP)
    assert activation.policy_factor() == (*stock, "hcu")


def test_initializer_warms_once_and_reuses_only_the_original_table(monkeypatch):
    original = torch.arange(3 * 64, dtype=torch.float32).view(3, 64)
    baseline = original.clone()
    calls = []
    load_count = []

    def operator(*args):
        calls.append(args)

    def load_operator():
        load_count.append(True)
        return operator

    monkeypatch.setattr(pcp_q_rope, "_supports_table", lambda _: True)
    monkeypatch.setattr(pcp_q_rope, "load_operator", load_operator)
    try:
        prepare = pcp_q_rope.initialize(original)
        assert pcp_q_rope.initialize(original) is prepare
        assert load_count == [True]

        def unexpected_init(*args):
            pytest.fail("real prefill retried startup preparation")

        monkeypatch.setattr(pcp_q_rope, "load_operator", unexpected_init)
        monkeypatch.setattr(pcp_q_rope, "forward_table", unexpected_init)
        q = torch.zeros(2, 64, 512, dtype=torch.bfloat16)
        positions = torch.tensor([0, 1])
        with torch.inference_mode():
            assert prepare(q, positions, original.clone()) is None
            rotate = prepare(q, positions, original)
            assert rotate is not None
            rotate()
        q_view, used_positions, table = calls[0]
        assert q_view.data_ptr() == q[..., -64:].data_ptr()
        assert used_positions is positions
        torch.testing.assert_close(original, baseline, rtol=0, atol=0)
        torch.testing.assert_close(table[:, :32], baseline[:, :32], rtol=0, atol=0)
        torch.testing.assert_close(table[:, 32:], -baseline[:, 32:], rtol=0, atol=0)
    finally:
        pcp_q_rope.initialize.cache_clear()


def test_query_and_inverse_rope_share_the_operator(monkeypatch, tmp_path):
    from torch.utils import cpp_extension

    loads = []
    def operator(*args, **kwargs):
        pass

    monkeypatch.setattr(torch.version, "hip", "cpu-contract")
    monkeypatch.setattr(cpp_extension, "_get_build_directory", lambda *args: str(tmp_path))
    monkeypatch.setattr(cpp_extension, "load", lambda **kwargs: loads.append(kwargs))
    monkeypatch.setattr(torch.library, "register_fake", lambda name: lambda fn: fn)
    monkeypatch.setattr(torch.ops.hcu_vllm_das, "deepseek_v4_inv_rope", operator, raising=False)
    monkeypatch.setattr(pcp_q_rope.registry, "_RECORDS", {})
    monkeypatch.setattr(pcp_q_rope.registry, "_BOUND", {})
    inverse_rope_hcu.load_operator.cache_clear()
    pcp_q_rope.load_operator.cache_clear()
    try:
        assert inverse_rope_hcu.load_operator() is operator
        assert pcp_q_rope.load_operator().func is operator
        assert pcp_q_rope.registry.get(pcp_fork.Q_ROPE_OP)["implementation"] == "hcu"
        assert len(loads) == 1
    finally:
        pcp_q_rope.load_operator.cache_clear()
        inverse_rope_hcu.load_operator.cache_clear()


@pytest.mark.parametrize("eager", [True, False])
def test_plugin_binds_provider_for_owned_eager_attention(monkeypatch, isolated_q_rope, eager):
    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

    monkeypatch.setattr(v41_pcp, "_bound", False)
    for field in ("_reference", "_engram_validator", "_forward_context_resolver"):
        monkeypatch.setattr(pcp_fork, field, None)
    monkeypatch.setattr(hcu_config, "load", lambda: {
        "ops": {"vllm_inverse_rope": "stock", pcp_fork.Q_ROPE_OP: "hcu"}, "overrides": {},
    })
    monkeypatch.setenv("HCU_DISABLE_OPS", "")
    monkeypatch.setattr(pcp_fork, "validate_config", lambda cfg: True)
    monkeypatch.setattr(
        DeepseekV41ROCMAiterMLAAttention, "__init__",
        lambda self, *args, **kwargs: torch.nn.Module.__init__(self),
    )

    cls = v41_pcp.attention_class()
    config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=eager))
    attn = cls(vllm_config=config)
    assert attn._initialize_q_rope is (pcp_q_rope.initialize if eager else None)
    assert attn._prepare_q_rope is None


@pytest.mark.parametrize("route", [
    "prefill", "stock", "padding", "mixed", "profile", "unsupported", "cold",
    "drift-before-profile", "drift-after-profile",
])
def test_owned_prefill_routes_q_and_keeps_native_kv(monkeypatch, isolated_q_rope, route):
    from vllm import distributed
    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

    calls = []
    native_q = object()

    def native(self, q, kv, positions, metadata):
        calls.append("native")
        return native_q

    monkeypatch.setattr(DeepseekV41ROCMAiterMLAAttention, "_fused_qnorm_rope_kv_insert", native)
    cls = pcp_fork.build_classes()["attention"]
    attn = cls.__new__(cls)
    torch.nn.Module.__init__(attn)
    q = torch.zeros(2, 64, 512, dtype=torch.bfloat16)
    positions = torch.tensor([0, 1])
    kv = torch.zeros(2, 512, dtype=torch.bfloat16)
    gathered = torch.cat((kv, kv))
    slots = torch.arange(4) + 64
    cache_positions = torch.arange(4) + 256
    cos_sin = torch.zeros(300, 64, dtype=torch.float32)
    cache = torch.empty(1, 64, 584, dtype=torch.uint8)
    metadata = {"swa": SimpleNamespace(
        num_prefill_tokens=2, num_decode_tokens=int(route == "mixed"),
        cache_slot_mapping=slots, cache_positions=cache_positions, block_size=64,
    )}
    if route == "profile":
        metadata = None

    def prepare(query, pos, table):
        assert query is q and pos is positions and table is cos_sin
        calls.append("prepare")
        if route == "unsupported":
            return None

        def rotate():
            calls.append("rotate")
            query[..., -64:].fill_(1)

        return rotate

    def gather(arg, dim):
        assert arg is kv and arg.is_contiguous() and dim == 0
        calls.append("gather")
        return gathered

    def insert(*args):
        assert all(x is y for x, y in zip(args[:5], (
            gathered, cache, slots, cache_positions, cos_sin,
        ), strict=True))
        assert args[5:] == (64, None, False)
        calls.append("kv_insert")

    monkeypatch.setattr(distributed, "get_pcp_group", lambda: SimpleNamespace(all_gather=gather))
    monkeypatch.setattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert", insert, raising=False)
    def initialize(table):
        assert table is cos_sin
        calls.append("initialize")
        return prepare

    attn._initialize_q_rope = None if route == "stock" else initialize
    attn._prepare_q_rope = None
    attn.use_pcp = True
    monkeypatch.setattr(cls, "accepts_unnormed_unroped_query", property(lambda self: False))
    attn.n_local_heads = 64
    attn.padded_heads = 128 if route == "padding" else 64
    attn.rope_head_dim = 64
    attn.rotary_emb = SimpleNamespace(is_neox_style=False, cos_sin_cache=cos_sin)
    attn.swa_cache_layer = SimpleNamespace(prefix="swa", kv_cache=cache)
    attn.kv_mxfp8 = False
    attn.kv_cache_torch_dtype = torch.uint8

    drift = route.startswith("drift-")
    if drift:
        from hcu_adapter.bridges import vllm_pcp

        monkeypatch.setattr(hcu_config, "load", lambda: {
            "ops": {"vllm_inverse_rope": "stock", pcp_fork.Q_ROPE_OP: "hcu"}, "overrides": {},
        })
        monkeypatch.setattr(vllm_pcp, "_failure", None)
        monkeypatch.setattr(vllm_pcp, "_publication", None)
        monkeypatch.setattr(vllm_pcp, "_lifecycle", vllm_pcp.ProcessLocalLifecycle(
            runtime_action="vllm-pcp", error_type=vllm_pcp.PcpCompatibilityError))
        monkeypatch.setattr(vllm_pcp.registry, "register", lambda **kwargs: None)
        assert vllm_pcp.install()
        pcp_fork.set_q_rope_provider(initialize)
        vllm_pcp.require_healthy()

    if route in ("prefill", "mixed", "profile", "unsupported", "drift-after-profile"):
        assert attn._fused_qnorm_rope_kv_insert(q, kv, positions, None) is native_q
        assert calls == ["initialize", "native"]
        assert torch.count_nonzero(q) == 0
        calls.clear()

    if drift:
        monkeypatch.setenv("HCU_DISABLE_OPS", pcp_fork.Q_ROPE_OP)
        with pytest.raises(vllm_pcp.PcpCompatibilityError, match="restart process"):
            vllm_pcp.require_healthy()
        monkeypatch.setenv("HCU_DISABLE_OPS", "")
        with pytest.raises(vllm_pcp.PcpCompatibilityError, match="restart process"):
            vllm_pcp.require_healthy()
        with pytest.raises(pcp_fork.PcpAttentionError, match="restart process"):
            attn._fused_qnorm_rope_kv_insert(q, kv, positions, metadata)
        assert calls == []
        return

    result = attn._fused_qnorm_rope_kv_insert(q, kv, positions, metadata)
    if route == "prefill":
        assert result is q
        assert calls == ["prepare", "gather", "kv_insert", "rotate"]
        assert torch.count_nonzero(q[..., :-64]) == 0
        assert torch.all(q[..., -64:] == 1)
    else:
        assert result is native_q
        assert calls == (["prepare", "native"] if route == "unsupported" else ["native"])
        assert torch.count_nonzero(q) == 0


@pytest.mark.parametrize("route", ["fresh", "continued", "missing", "unknown", "replay", "expired"])
@pytest.mark.parametrize("width", [None, 4, 8])
def test_layer_split_short_extend_requires_current_prefill_plan(monkeypatch, route, width):
    from hcu_vllm_das import dsa_cache_layer_split
    monkeypatch.setattr(dsa_cache_layer_split, "_state", (width, (), 0) if width else None)
    from hcu_vllm_das.dsa_prefill_pages import PrefillPages, prefill_pages_scope
    from hcu_vllm_das.v41_pcp_layer_split import LayerSplitAttentionMixin

    prefix = "layer.swa_cache"
    layer = SimpleNamespace(swa_cache_layer=SimpleNamespace(prefix=prefix))
    metadata = {prefix: SimpleNamespace(num_decode_tokens=6, num_prefill_tokens=4096)}
    pages = PrefillPages({prefix: ()}, {}, transport_only=route == "continued")
    if route != "unknown":
        pages.swa_history_by_prefix[prefix] = None
    if route == "replay":
        pages.swa_replay_by_prefix[prefix] = ()
        pages.swa_replay_history_by_prefix[prefix] = ()
        replay = SimpleNamespace(forward_context=SimpleNamespace(attn_metadata=metadata))
        pages.replay_layers = SimpleNamespace(first_swa_prefix="first", replay_batch=replay)
    check = LayerSplitAttentionMixin._pcp_short_extends_are_prefill
    with prefill_pages_scope(None if route == "missing" else pages):
        if route != "expired":
            assert check(layer, metadata) == (width == 8 and route in ("fresh", "continued"))
    assert not check(layer, metadata)
    assert metadata[prefix].num_decode_tokens == 6


# Activation also publishes process-wide prefill hooks. Restore them at teardown.
@pytest.mark.usefixtures("prefill_runtime_targets")
@pytest.mark.parametrize("change", ["policy", "provider"])
def test_plugin_owner_latches_q_rope_binding_drift(monkeypatch, isolated_q_rope, change):
    from hcu_adapter.extensions import ExtensionCommitError, ExtensionContext
    from hcu_vllm_das import v41_pcp_activation as activation
    from vllm import envs
    from vllm.model_executor.models import ModelRegistry

    monkeypatch.setattr(v41_pcp, "_bound", False)
    for field in ("_reference", "_engram_validator", "_forward_context_resolver"):
        monkeypatch.setattr(pcp_fork, field, None)
    for field, value in (("_state", None), ("_failure", None), ("_publishing", False)):
        monkeypatch.setattr(activation, field, value)
    monkeypatch.setattr(activation, "_is_hcu", lambda: True)
    monkeypatch.setattr(activation, "_install_profile_worker", lambda: None)
    monkeypatch.setattr(hcu_config, "load", lambda: {
        "ops": {"vllm_inverse_rope": "stock", pcp_fork.Q_ROPE_OP: "hcu"}, "overrides": {},
    })
    monkeypatch.setenv("VLLM_HCU_DSV41_PCP_ATTENTION", "1")
    monkeypatch.setenv("VLLM_HCU_DSV41_ENGRAM_HOST", "0")
    monkeypatch.setenv("HCU_VLLM_FP4_INDEXER_IMPL", "stock")
    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    envs.environment_variables.pop(activation._FACTOR, None)

    context = ExtensionContext("0.5.22", "0.33.0")
    activation.activate_extension(context)
    q_rope_factor = activation.policy_factor()
    assert q_rope_factor[-1] == "q_rope_hcu"
    assert pcp_fork._q_rope_provider is pcp_q_rope.initialize
    if change == "policy":
        monkeypatch.setenv("HCU_DISABLE_OPS", pcp_fork.Q_ROPE_OP)
        assert activation.policy_factor() == q_rope_factor[:-1]
    else:
        monkeypatch.setattr(pcp_fork, "_q_rope_provider", lambda cache: None)
    with pytest.raises(ExtensionCommitError, match="restart process"):
        activation.check_health()

    monkeypatch.setenv("HCU_DISABLE_OPS", "")
    monkeypatch.setattr(pcp_fork, "_q_rope_provider", pcp_q_rope.initialize)
    with pytest.raises(ExtensionCommitError, match="restart process"):
        activation.activate_extension(context)
    with pytest.raises(pcp_fork.PcpAttentionError, match="restart process"):
        pcp_fork.require_q_rope_healthy()


def test_loader_preserves_forward_q_rounding(monkeypatch):
    calls = []

    def operator(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(inverse_rope_hcu, "load_operator", lambda: operator)
    monkeypatch.setattr(pcp_q_rope.registry, "register", lambda *args, **kwargs: None)
    pcp_q_rope.load_operator.cache_clear()
    try:
        rotate = pcp_q_rope.load_operator()
        rotate("rope", "positions", "table")
        assert calls == [(("rope", "positions", "table"), {"fuse_cosine": False})]
    finally:
        pcp_q_rope.load_operator.cache_clear()


@pytest.mark.parametrize("case", [
    "owner_prefill",
    "non_owner_prefill",
    "non_owner_bare",
    "owner_replay",
    "owner_mirrored_replay",
])
def test_layer_split_non_owner_copied_swa_metadata_excludes_short_extend(monkeypatch, case):
    from vllm.forward_context import override_forward_context
    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention
    from hcu_vllm_das import dsa_cache_layer_split
    from hcu_vllm_das.dsa_prefill_pages import PrefillPages, prefill_pages_scope
    from hcu_vllm_das.v41_pcp_layer_split import LayerSplitAttentionMixin

    cls = pcp_fork.build_classes()["attention"]

    class SyntheticLayerSplit(LayerSplitAttentionMixin, cls):
        pass

    prefix = "model.layers.0.attn.swa_cache"
    layer = SyntheticLayerSplit.__new__(SyntheticLayerSplit)
    torch.nn.Module.__init__(layer)
    layer.swa_cache_layer = SimpleNamespace(
        prefix=prefix, kv_cache=torch.zeros(1, 64, 584, dtype=torch.uint8))
    layer.rotary_emb = SimpleNamespace(is_neox_style=False, cos_sin_cache=torch.ones(257, 64))
    layer.use_pcp = True
    layer.kv_mxfp8 = False
    layer.kv_cache_torch_dtype = torch.uint8
    layer.n_local_heads = layer.padded_heads = 64
    layer.rope_head_dim = 64
    layer._initialize_q_rope = None

    calls = []
    short_extend_calls = []

    def fake_prepare(q, positions, cos_sin):
        calls.append("prepare")
        return lambda *a, **kw: calls.append("rotate")

    fake_prepare.short_extend = lambda q, positions, cos_sin: short_extend_calls.append(q.shape[0])
    layer._prepare_q_rope = fake_prepare
    layer._packed_query = lambda tensor, *args: calls.append(("tile", tensor.shape[0])) or tensor
    from vllm import distributed
    monkeypatch.setattr(cls, "accepts_unnormed_unroped_query", property(lambda self: False))
    monkeypatch.setattr(
        DeepseekV41ROCMAiterMLAAttention,
        "_fused_qnorm_rope_kv_insert",
        lambda self, q, kv, positions, meta: (calls.append(("native", meta is base_meta)), q)[1],
    )
    monkeypatch.setattr(distributed, "get_pcp_group", lambda: SimpleNamespace(
        all_gather=lambda tensor, dim: calls.append("gather") or tensor))
    monkeypatch.setattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert",
                        lambda *args: calls.append("insert"), raising=False)

    pos = torch.arange(257)
    swa = SimpleNamespace(
        num_prefill_tokens=251,
        num_decode_tokens=6,
        cache_slot_mapping=torch.arange(257, dtype=torch.int32),
        cache_positions=pos,
        block_size=64,
    )
    base_meta = {prefix: swa}
    if case.startswith("non_owner"):
        # On a non-owner PCP rank, this rank does not own `prefix` in `by_prefix`,
        # so LayerSplit copies metadata via `owner_swa_write_metadata`.
        pages = PrefillPages({}, {})
    else:
        pages = PrefillPages({prefix: ()}, {})
        pages.swa_history_by_prefix[prefix] = None
    if case in ("owner_replay", "owner_mirrored_replay"):
        replay = SimpleNamespace(forward_context=SimpleNamespace(attn_metadata=base_meta))
        pages.replay_layers = SimpleNamespace(first_swa_prefix="other", replay_batch=replay)
        if case == "owner_mirrored_replay":
            pages.swa_replay_by_prefix[prefix] = ()
            pages.swa_replay_history_by_prefix[prefix] = ()

    owner_rank = dsa_cache_layer_split.swa_cache_owner_rank(prefix, 8)
    rank = owner_rank if case.startswith("owner") else 1 - owner_rank
    monkeypatch.setattr(dsa_cache_layer_split, "_state", (8, 0, rank))
    monkeypatch.setattr(pcp_fork, "_forward_context_resolver", None)

    q = torch.zeros(257, 64, 512, dtype=torch.bfloat16)
    kv = torch.zeros(257, 512, dtype=torch.bfloat16)

    with prefill_pages_scope(pages):
        if case == "non_owner_bare":
            layer._fused_qnorm_rope_kv_insert(q, kv, pos, base_meta)
        else:
            with override_forward_context(SimpleNamespace(attn_metadata=base_meta)):
                layer._fused_qnorm_rope_kv_insert(q, kv, pos, base_meta)

    if case == "owner_prefill":
        assert calls == ["prepare", "gather", "insert"]
        assert short_extend_calls == [257]
        assert pages.local_swa_write == (prefix, base_meta)
    elif case == "owner_mirrored_replay":
        assert calls == ["native"] or calls == [("native", True)]
        assert short_extend_calls == []
    else:
        assert calls == [("native", case == "owner_replay")]
        assert short_extend_calls == []
        assert pages.local_swa_write is None


@pytest.mark.parametrize("rows", [257, 320])
def test_packed_launch_uses_query_device_and_restores_caller(monkeypatch, rows):
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    current = 0
    streams = {0: "caller", 3: "non-default"}
    launches = []

    @contextmanager
    def device(target):
        nonlocal current
        previous, current = current, target.index
        try:
            yield
        finally:
            current = previous

    kernel = MagicMock()
    kernel.__getitem__.return_value.side_effect = lambda *a, **kw: launches.append(
        (current, streams[current]))
    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(pcp_q_rope, "_packed_forward_kernel", kernel)
    q = SimpleNamespace(shape=(rows, 8), device=torch.device("cuda:3"))
    pcp_q_rope._packed_forward(q, object(), object())
    kernel.__getitem__.assert_called_once_with((rows * 8,))
    assert launches == [(3, "non-default")] and current == 0
