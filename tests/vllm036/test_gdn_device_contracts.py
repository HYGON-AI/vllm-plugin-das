# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for device-test isolation and provider qualification."""
from functools import partial, wraps
from types import SimpleNamespace

import pytest

from hcu_vllm_das import gdn_backend, gdn_decode, gdn_prefill
from tests.vllm036 import test_gdn_decode as decode_contracts
from tests.vllm036 import test_gdn_prefill as prefill_contracts
from tests.vllm036.gdn_device_utils import (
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


def _joint_runtime():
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
    return chunk, qwen, modules, aiter, boltops


@pytest.mark.parametrize("incoming", ["fresh", "active", "triton", "failed"])
@pytest.mark.parametrize("raise_in_test", [False, True])
def test_device_scope_restores_all_incoming_publications_and_state(
    monkeypatch, incoming, raise_in_test,
):
    chunk, qwen, modules, aiter, boltops = _joint_runtime()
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


@pytest.mark.parametrize("case", [
    "active", "checkpoint_abi", "core_triton", "boltops", "prefill_abi",
    "decode_abi", "slot_conflict",
    "registration_failure", "model_triton_registration_failure",
    "rollback_failure", "triton_late_failure",
])
def test_optional_adapter_activation_preserves_gdn_ownership(monkeypatch, case):
    from hcu_adapter.extensions import ExtensionCommitError, ExtensionStatus, activate_extensions
    from hcu_vllm_das import extension, gdn_conv1d
    from tests.vllm036.test_extension import context, successful_importer

    chunk, qwen, modules, aiter, boltops = _joint_runtime()
    monkeypatch.delenv("VLLM_HCU_GDN_PREFILL_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_HCU_MAMBA_PREFILL_CHECKPOINT", raising=False)
    config = {"gdn_prefill_backend": "triton"} if case == "core_triton" else {}
    gdn_backend.record_prefill_config(SimpleNamespace(additional_config=config))
    if case == "checkpoint_abi":
        aiter.chunk_gated_delta_rule_fwd_vllm_hip_blockdim64 = prefill_contracts._checkpoint_fwd_h
    if case == "core_triton":
        boltops.chunk_gated_delta_rule_fwd_h = lambda wrong: None
    if case == "model_triton_registration_failure":
        import vllm.config as vllm_config

        triton_config = SimpleNamespace(additional_config={"gdn_prefill_backend": "triton"})
        monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none", lambda: triton_config)
    registry = modules[gdn_decode._CUSTOM_OP_MODULE].op_registry_oot
    registry["UnrelatedOp"] = object()
    target = qwen.QwenGatedDeltaNetAttention
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_RMS_NORM", "0")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D", "1")
    for name in ("_installed", "_failure", "_kernel"):
        monkeypatch.setattr(gdn_conv1d, name, None)
    monkeypatch.setattr(gdn_conv1d, "_installing", False)
    monkeypatch.setattr(extension, "_activated", False)
    for name in ("_provider_health", "_gdn_conv1d_module", "_gdn_prefill_module", "_gdn_decode_module"):
        monkeypatch.setattr(extension, name, None)

    def official(x, weight, bias, conv_states, query_start_loc, cache_indices=None,
                 has_initial_state=None, activation="silu", pad_slot_id=-1,
                 null_block_id=0, metadata=None, validate_data=False):
        raise AssertionError("activation must not execute conv1d")

    qwen.causal_conv1d_fn = official
    modules[gdn_conv1d._CANONICAL] = SimpleNamespace(causal_conv1d_fn=official)
    modules["vllm.v1.attention.backends.utils"] = SimpleNamespace(PAD_SLOT_ID=-1, NULL_BLOCK_ID=0)
    vendor_imports = []

    def importer(name):
        if name in (gdn_backend._AITER_MODULE, gdn_backend._BOLTOPS_MODULE):
            vendor_imports.append(name)
            return aiter if name == gdn_backend._AITER_MODULE else boltops
        return modules[name]

    stages = (gdn_conv1d, gdn_prefill, gdn_decode)
    for stage in stages:
        monkeypatch.setattr(stage, "install", partial(stage.install, importer=importer))
    imports = []
    base = successful_importer(imports)

    def load(name):
        for stage in stages:
            if name == stage.__name__:
                return stage
        if case == "triton_late_failure" and name == "hcu_vllm_das.rms_norm":
            raise RuntimeError("injected late failure")
        return base(name)

    monkeypatch.setattr(extension, "_import_module", load)
    if case in ("boltops", "triton_late_failure"):
        backend = "hcu-boltops" if case == "boltops" else "triton"
        for stage_name in ("PREFILL", "DECODE"):
            monkeypatch.setenv(f"VLLM_HCU_GDN_{stage_name}_BACKEND", backend)
    if case in ("boltops", "prefill_abi", "core_triton"):
        aiter.chunk_gated_delta_rule_fwd_vllm_hip_blockdim64 = lambda wrong: None
    if case in ("boltops", "decode_abi"):
        aiter.vllm_fused_sigmoid_gating_delta_rule_update = lambda wrong: None
    if case == "slot_conflict":
        registry[target.__name__] = object()
    if case in ("registration_failure", "model_triton_registration_failure", "rollback_failure"):
        def fail_registration(replacement):
            assert gdn_conv1d.check_owned() and gdn_prefill.check_owned()
            if case == "model_triton_registration_failure":
                assert gdn_backend._captured_config_triton_prefill is True
            registry[target.__name__] = object() if case == "rollback_failure" else replacement
            raise RuntimeError("injected registration failure")
        monkeypatch.setattr(target, "register_oot", staticmethod(fail_registration))

    saved = [(owner, name, value) for owner in (chunk, qwen) for name, value in vars(owner).items()]
    original_registry = dict(registry)
    checks = []
    point = SimpleNamespace(name="das_hcu", load=lambda: extension.extension_spec)

    def activate():
        return activate_extensions(context(), [point],
                                   health_check_sink=lambda report, check: checks.append(check))

    if case in ("rollback_failure", "triton_late_failure"):
        with pytest.raises(ExtensionCommitError, match="rollback failed|injected late failure"):
            activate()
    else:
        report, = activate()
        if case in ("active", "boltops", "checkpoint_abi", "core_triton"):
            assert report.status is ExtensionStatus.ACTIVE, report.reason
            assert all(stage.check_owned() for stage in stages)
            assert checks == [extension.check_health]
            checks[0]()
            if case == "checkpoint_abi":
                from hcu_vllm_das import mamba_prefill_checkpoint as checkpoint
                from hcu_vllm_das.rms_provider import ProcessLocalLifecycle

                monkeypatch.setenv("VLLM_HCU_MAMBA_PREFILL_CHECKPOINT", "1")
                target.get_prefill_checkpoint_alignment = lambda self: None
                target.get_kv_cache_spec = lambda self, config: None
                target._forward_core = lambda self: None
                qwen.fla_chunk_gated_delta_rule = lambda **kwargs: None
                inner = qwen.causal_conv1d_fn
                assert checkpoint.patch_gdn(qwen)
                outer = qwen.causal_conv1d_fn
                assert outer.__wrapped__ is inner
                host = ProcessLocalLifecycle(runtime_action="test-host")
                host.record_extension_reports((report,))
                host.record_extension_health(report, checks[0])
                host.require_extension_healthy("lightop-rms-norm")
                for foreign in (inner, wraps(inner)(lambda *args: None)):
                    qwen.causal_conv1d_fn = foreign
                    with pytest.raises(RuntimeError, match="no longer owned"):
                        checks[0]()
                qwen.causal_conv1d_fn = outer
                outer.__wrapped__ = official
                with pytest.raises(RuntimeError, match="no longer owned"):
                    checks[0]()
                outer.__wrapped__ = inner
                checks[0]()
            if case in ("active", "checkpoint_abi", "core_triton"):
                tensor = prefill_contracts._FakeCudaTensor((1, 64, 16, 128))
                expected = "triton_h" if case == "core_triton" else "aiter_h"
                assert chunk.chunk_gated_delta_rule_fwd_h(tensor, tensor, tensor)[0] == expected
                assert "=hcu-aiter:" in gdn_decode.compile_identity()
            if case == "boltops":
                tensor = prefill_contracts._FakeCudaTensor((1, 64, 16, 128))
                assert chunk.chunk_gated_delta_rule_fwd_h(tensor, tensor, tensor)[0] == "boltops_h"
                result = qwen.fused_sigmoid_gating_delta_rule_update(**decode_contracts._sigmoid_tensors())
                assert result[0] == "boltops_out"
                assert "=hcu-boltops:" in gdn_prefill.compile_identity()
                assert "=hcu-boltops:" in gdn_decode.compile_identity()
                assert gdn_backend._AITER_MODULE not in vendor_imports
            return
        assert report.status is ExtensionStatus.FAILED
        assert ("incompatible parameters" if case.endswith("_abi") else
                "foreign owner" if case == "slot_conflict" else
                "injected registration failure") in report.reason
        assert "vllm.envs" not in imports
    assert not checks and not extension._activated
    if case == "model_triton_registration_failure":
        assert gdn_backend._captured_config_triton_prefill is False
    assert all(getattr(owner, name) is value for owner, name, value in saved)
    assert all(stage._installed is None and not stage._installing for stage in stages)
    assert gdn_decode._plan_state is None and gdn_prefill._plan_state is None
    if case != "rollback_failure":
        assert registry == original_registry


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
    gdn_backend.record_prefill_config(SimpleNamespace(additional_config={}))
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
