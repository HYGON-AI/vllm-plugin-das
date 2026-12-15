# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for device-test isolation and provider qualification."""
from types import SimpleNamespace

import pytest

from hcu_vllm_das import gdn_backend, gdn_decode, gdn_prefill
from tests.vllm033 import test_gdn_decode as decode_contracts
from tests.vllm033 import test_gdn_prefill as prefill_contracts
from tests.vllm033.gdn_device_utils import (
    assert_executed, canonical_gdn_runtime, track_required_kernels,
)


@pytest.fixture(autouse=True)
def isolated_state(monkeypatch):
    for module in (gdn_prefill, gdn_decode):
        for name, value in (
            ("_installed", None), ("_installing", False),
            ("_failure", None), ("_plan_state", None),
        ):
            monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(gdn_backend, "_captured_config_triton_prefill", None)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "hcu-aiter")
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", "hcu-aiter")


@pytest.mark.parametrize("incoming", ["fresh", "active", "triton", "failed"])
@pytest.mark.parametrize("raise_in_test", [False, True])
def test_device_scope_restores_all_incoming_publications_and_state(
    monkeypatch, incoming, raise_in_test,
):
    chunk, prefill_modules = prefill_contracts._make_fake_core([])
    decode_qwen, decode_modules = decode_contracts._make_fake_core(
        [], registry=prefill_modules[gdn_prefill._CUSTOM_OP_MODULE].op_registry_oot)
    qwen = prefill_modules[gdn_prefill._CHUNK_OP_MODULE]
    vars(qwen).update(vars(decode_qwen))
    decode_modules[gdn_decode._CUSTOM_OP_MODULE].op_registry.update(
        prefill_modules[gdn_prefill._CUSTOM_OP_MODULE].op_registry
    )
    qwen.GDN_AITER_TRITON_AVAILABLE = True
    modules = {**prefill_modules, **decode_modules, gdn_decode._TARGET_MODULE: qwen}
    aiter = prefill_contracts._make_fake_aiter([])
    vars(aiter).update(vars(decode_contracts._make_fake_aiter([])))
    boltops = prefill_contracts._make_fake_boltops([])
    vars(boltops).update(vars(decode_contracts._make_fake_boltops([])))
    importer = modules.__getitem__

    def install():
        for module in (gdn_prefill, gdn_decode):
            module.install(importer=importer, aiter_importer=lambda _: aiter,
                           boltops_importer=lambda _: boltops)

    if incoming == "triton":
        monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "triton")
        monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", "triton")
    if incoming in ("active", "triton"):
        install()
    if incoming == "failed":
        for module in (gdn_prefill, gdn_decode):
            module._failure = "incoming admission failure"
    gdn_backend._captured_config_triton_prefill = True
    published = [
        (owner, name, getattr(owner, name))
        for owner, names in (
            (chunk, gdn_prefill._PREFILL_OPS),
            (qwen, (*gdn_decode._DECODE_OPS, "_resolve_gdn_prefill_backend",
                    "GDN_AITER_TRITON_AVAILABLE")),
            (gdn_prefill, ("_installed", "_installing", "_failure", "_plan_state")),
            (gdn_decode, ("_installed", "_installing", "_failure", "_plan_state")),
            (gdn_backend, ("_captured_config_triton_prefill",)),
        ) for name in names
    ]
    registry = modules[gdn_prefill._CUSTOM_OP_MODULE].op_registry_oot
    old_oot = dict(registry)

    def execute():
        with canonical_gdn_runtime(importer):
            assert gdn_backend._captured_config_triton_prefill is None
            assert "ChunkGatedDeltaRule" not in registry
            for owner, leaves in (
                (chunk, gdn_prefill._CANONICAL_LEAVES),
                (qwen, gdn_decode._CANONICAL_LEAVES),
            ):
                for name, leaf in leaves:
                    assert getattr(owner, name) is getattr(importer(leaf), name)
            with monkeypatch.context() as policy:
                policy.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "hcu-aiter")
                policy.setenv("VLLM_HCU_GDN_DECODE_BACKEND", "hcu-aiter")
                install()
                gdn_prefill.check_health()
                gdn_decode.check_health()
                registry["UnrelatedOp"] = "preserved"
                if raise_in_test:
                    raise RuntimeError("test body failed")

    if raise_in_test:
        with pytest.raises(RuntimeError, match="test body failed"):
            execute()
    else:
        execute()
    assert all(getattr(owner, name) is value for owner, name, value in published)
    assert registry == {**old_oot, "UnrelatedOp": "preserved"}
    if incoming in ("active", "triton"):
        gdn_prefill.check_health()
        gdn_decode.check_health()


@pytest.mark.parametrize("provider", ["hcu-aiter", "hcu-boltops"])
@pytest.mark.parametrize("missing", ["module", "kernel"])
def test_qualification_rejects_missing_required_provider(monkeypatch, provider, missing):
    def importer(name):
        if missing == "module":
            raise ModuleNotFoundError(name=name)
        return SimpleNamespace()

    with pytest.raises(AssertionError, match="required provider"):
        track_required_kernels(monkeypatch, provider, ("chunk_fwd_o",), importer)


def test_qualification_requires_an_actual_call_and_preserves_the_audited_abi(monkeypatch):
    module = prefill_contracts._make_fake_boltops([])
    counts = track_required_kernels(
        monkeypatch, "hcu-boltops", ("recompute_w_u_fwd",), lambda _: module,
    )
    with pytest.raises(AssertionError, match="did not execute"):
        assert_executed(counts)
    assert module.recompute_w_u_fwd(None, None, None, None, None) == (
        "boltops_w", "boltops_u"
    )
    assert_executed(counts)
    # The resolver must still admit the transparent counter's original ABI.
    assert gdn_backend.make_boltops_gdn_resolver(
        "recompute_w_u_fwd", importer=lambda _: module,
    )() is not None


@pytest.mark.parametrize("stage", ["prefill", "decode"])
@pytest.mark.parametrize("backend", ["triton", "hcu-aiter"])
@pytest.mark.parametrize("reenter_from", ["core", "vendor"])
def test_suppressed_recursive_activation_cannot_publish_bindings(
    monkeypatch, stage, backend, reenter_from,
):
    target = gdn_prefill if stage == "prefill" else gdn_decode
    contracts = prefill_contracts if stage == "prefill" else decode_contracts
    owner, modules = contracts._make_fake_core([])
    aiter = contracts._make_fake_aiter([])
    boltops = contracts._make_fake_boltops([])
    monkeypatch.setenv(f"VLLM_HCU_GDN_{stage.upper()}_BACKEND", backend)
    names = target._PREFILL_OPS if stage == "prefill" else target._DECODE_OPS
    originals = {name: getattr(owner, name) for name in names}
    did_reenter = []

    def reenter_once():
        if did_reenter:
            return
        did_reenter.append(True)
        # A native module may catch an import-time activation error. The outer
        # installer must still honor the latched failure before publication.
        with pytest.raises(RuntimeError, match="recursive HCU GDN"):
            target.install()

    def importer(name):
        if reenter_from == "core":
            reenter_once()
        return modules[name]

    def vendor(name):
        reenter_once()
        return aiter

    kwargs = dict(importer=importer, aiter_importer=vendor,
                  boltops_importer=lambda _: boltops)
    # Explicit Triton intentionally does not import optional vendors.
    if reenter_from == "vendor" and backend == "triton":
        target.install(**kwargs)
        assert not did_reenter
        return
    with pytest.raises(RuntimeError, match="recursive HCU GDN"):
        target.install(**kwargs)
    assert all(getattr(owner, name) is original for name, original in originals.items())
    assert target._installed is None
    if stage == "prefill":
        assert modules[gdn_prefill._CUSTOM_OP_MODULE].op_registry_oot == {}
    with pytest.raises(RuntimeError, match="recursive HCU GDN"):
        target.check_health()


@pytest.mark.parametrize("stage", ["prefill", "decode"])
def test_dispatch_and_cache_use_the_same_preflight_exports(stage):
    target = gdn_prefill if stage == "prefill" else gdn_decode
    contracts = prefill_contracts if stage == "prefill" else decode_contracts
    calls = []
    owner, modules = contracts._make_fake_core(calls)
    aiter = contracts._make_fake_aiter(calls)
    boltops = contracts._make_fake_boltops(calls)
    imports = []

    def importer(name):
        imports.append(name)
        if name == gdn_backend._AITER_MODULE:
            return aiter if imports.count(name) <= 2 else SimpleNamespace()
        return boltops

    assert target.install(importer=modules.__getitem__, aiter_importer=importer,
                          boltops_importer=importer)
    identity = target.compile_identity()
    assert identity.count("=hcu-aiter:") == 2
    assert imports.count(gdn_backend._AITER_MODULE) == 2
    snapshot = list(imports)
    if stage == "prefill":
        tensor = contracts._FakeCudaTensor((1, 64, 16, 128))
        owner.chunk_gated_delta_rule_fwd_h(tensor, tensor, tensor)
        short = contracts._FakeCudaTensor((1, 64, 16, 64))
        owner.chunk_gated_delta_rule_fwd_h(short, short, short)
    else:
        owner.fused_sigmoid_gating_delta_rule_update(**contracts._sigmoid_tensors())
        owner.fused_sigmoid_gating_delta_rule_update(
            **contracts._sigmoid_tensors(head_k_dim=48)
        )
    assert [name.split("_")[0] for name, _ in calls] == ["aiter", "boltops"]
    assert target.compile_identity() == identity
    assert imports == snapshot


@pytest.mark.parametrize(
    "missing", ["ait", "aiter.op", "aiter.ops.fl", "aiter.ops.fla.native"]
)
def test_missing_aiter_dependency_is_not_an_absent_provider(missing):
    def importer(name):
        raise ModuleNotFoundError(name=missing)

    with pytest.raises(ModuleNotFoundError) as error:
        gdn_backend.make_aiter_gdn_resolver("chunk_fwd_o", importer)()
    assert error.value.name == missing


@pytest.mark.parametrize("kind", ["coroutine", "generator", "async_generator"])
def test_gdn_abi_rejects_non_synchronous_entry_points(kind):
    prefix = "async " if kind in ("coroutine", "async_generator") else ""
    body = "return None" if kind == "coroutine" else "yield None"
    namespace = {}
    exec(f"{prefix}def kernel(q, k):\n    {body}\n", namespace)
    with pytest.raises(gdn_backend.GdnAbiError, match="must be synchronous"):
        gdn_backend.require_exact_signature(
            namespace["kernel"], kind, positional=("q", "k"),
        )
