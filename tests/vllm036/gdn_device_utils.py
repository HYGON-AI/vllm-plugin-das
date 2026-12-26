# SPDX-License-Identifier: Apache-2.0
"""Scoped device doubles, Core baselines and native-call evidence for GDN tests."""
from contextlib import contextmanager, nullcontext
from functools import wraps
import importlib
import inspect
from types import SimpleNamespace


class CpuKernelTorch:
    """Stub CUDA only for the CPU kernel, leaving Dynamo's device probes intact."""

    def __init__(self, torch):
        self._torch = torch
        self.cuda = SimpleNamespace(
            device=lambda device: nullcontext(),
            get_device_properties=lambda device: SimpleNamespace(multi_processor_count=64),
        )

    def __getattr__(self, name):
        return getattr(self._torch, name)


@contextmanager
def canonical_gdn_runtime(importer=importlib.import_module):
    """Restore every GDN publication and its admission state as one unit.

    A previous test may already have activated the Plugin. Canonical leaf
    functions are required both for installation and an independent reference.
    Restore the exact incoming objects, including the resolver and OOT slot,
    even if the test fails; unrelated custom-op registrations are preserved.
    """
    from hcu_vllm_das import gdn_backend, gdn_decode, gdn_prefill

    chunk = importer(gdn_prefill._TARGET_MODULE)
    qwen = importer(gdn_decode._TARGET_MODULE)
    custom_op = importer(gdn_prefill._CUSTOM_OP_MODULE)
    registry = custom_op.op_registry_oot
    missing = object()
    oot = {name: registry.get(name, missing)
           for name in ("ChunkGatedDeltaRule", gdn_decode._ATTENTION_CLASS)}
    saved = []

    def replace(owner, name, value):
        saved.append((owner, name, getattr(owner, name, missing)))
        setattr(owner, name, value)

    token = gdn_backend._scoped_triton_prefill.set(None)
    try:
        replace(custom_op, "op_registry_oot", registry)
        for module in (gdn_prefill, gdn_decode):
            for name, value in (
                ("_installed", None), ("_installing", False),
                ("_failure", None), ("_plan_state", None),
            ):
                replace(module, name, value)
        replace(gdn_backend, "_captured_config_triton_prefill", None)
        for owner, leaves in (
            (chunk, gdn_prefill._CANONICAL_LEAVES),
            (qwen, gdn_decode._CANONICAL_LEAVES),
        ):
            for name, leaf_module in leaves:
                replace(owner, name, getattr(importer(leaf_module), name))
        replace(qwen, "_resolve_gdn_prefill_backend",
                inspect.unwrap(qwen._resolve_gdn_prefill_backend))
        replace(qwen, "GDN_AITER_TRITON_AVAILABLE", False)
        for name in oot:
            registry.pop(name, None)
        yield
    finally:
        for name, value in oot.items():
            if value is missing:
                registry.pop(name, None)
            else:
                registry[name] = value
        for owner, name, value in reversed(saved):
            if value is missing:
                if hasattr(owner, name):
                    delattr(owner, name)
            else:
                setattr(owner, name, value)
        gdn_backend._scoped_triton_prefill.reset(token)


def track_required_kernels(monkeypatch, provider, ops, importer=importlib.import_module):
    """Fail on unavailable vendors and count calls into audited native exports."""
    from hcu_vllm_das import gdn_backend as backend

    assert provider in (backend.AITER, backend.BOLTOPS)
    is_aiter = provider == backend.AITER
    module_name = backend._AITER_MODULE if is_aiter else backend._BOLTOPS_MODULE
    try:
        module = importer(module_name)
    except ModuleNotFoundError as error:
        raise AssertionError(f"required provider {provider} is unavailable") from error
    counts = dict.fromkeys(ops, 0)
    for op in ops:
        make_resolver = (
            backend.make_aiter_gdn_resolver if is_aiter
            else backend.make_boltops_gdn_resolver
        )
        assert make_resolver(op, importer=importer)() is not None, (
            f"required provider {provider} has no audited kernel for {op}"
        )
        attribute = backend._AITER_CONTRACTS[op][0] if is_aiter else op
        original = getattr(module, attribute)

        def instrument(function, name):
            @wraps(function)
            def call(*args, **kwargs):
                counts[name] += 1
                return function(*args, **kwargs)
            return call

        monkeypatch.setattr(module, attribute, instrument(original, op))
    return counts


def assert_executed(counts):
    assert counts and all(value > 0 for value in counts.values()), (
        f"required native kernels did not execute: {counts}"
    )
