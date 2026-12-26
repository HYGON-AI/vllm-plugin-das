# SPDX-License-Identifier: Apache-2.0
"""Portable contracts for conv1d admission, routing and metadata safety."""
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
import sys

import pytest
import torch

from hcu_vllm_das import gdn_conv1d as provider


class CudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data)

    @property
    def is_cuda(self):
        return True


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(provider, "_installed", None)
    monkeypatch.setattr(provider, "_installing", False)
    monkeypatch.setattr(provider, "_failure", None)
    monkeypatch.setattr(provider, "_kernel", None)
    monkeypatch.setattr(provider, "_resolving", False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    native_calls, official_calls, imports = [], [], []
    native_result, official_result = object(), object()

    def official(x, weight, bias, conv_states, query_start_loc, cache_indices=None,
                 has_initial_state=None, activation="silu", pad_slot_id=-1,
                 null_block_id=0, metadata=None, validate_data=False):
        official_calls.append((x, weight, bias, conv_states, query_start_loc,
                               cache_indices, has_initial_state, activation,
                               pad_slot_id, null_block_id, metadata, validate_data))
        return official_result

    def native(x, weight, bias=None, initial_states=None, query_start_loc=None,
               cache_indices=None, has_initial_state=None, seq_lens_cpu=None,
               activation=None, pad_slot_id=-1):
        native_calls.append(dict(x=x, cache_indices=cache_indices,
                                 seq_lens_cpu=seq_lens_cpu, activation=activation))
        return native_result

    owner = SimpleNamespace(causal_conv1d_fn=official)
    modules = {
        provider._OWNER: owner,
        provider._CANONICAL: SimpleNamespace(causal_conv1d_fn=official),
        "vllm.v1.attention.backends.utils": SimpleNamespace(PAD_SLOT_ID=-1, NULL_BLOCK_ID=0),
    }
    def load():
        imports.append(True)
        return native
    original_loader = provider._hcu_conv1d_fn
    monkeypatch.setattr(provider, "_hcu_conv1d_fn", load)
    inputs = dict(
        x=CudaTensor(torch.zeros(4, 7)), weight=CudaTensor(torch.zeros(4, 4)),
        bias=None, conv_states=CudaTensor(torch.zeros(4, 4, 3)),
        query_start_loc=CudaTensor(torch.tensor([0, 3, 7], dtype=torch.int32)),
        cache_indices=CudaTensor(torch.tensor([0, 2], dtype=torch.int32)),
        has_initial_state=CudaTensor(torch.tensor([True, False])),
    )
    return SimpleNamespace(owner=owner, modules=modules, native=native,
                           official=official, inputs=inputs, imports=imports,
                           native_calls=native_calls, official_calls=official_calls,
                           native_result=native_result, official_result=official_result,
                           original_loader=original_loader)


@pytest.mark.parametrize("slots,stride,claimed", [
    (210, 20_471_808, True),   # Last addressable BLNHC block is 209.
    (211, 20_471_808, False),
    (747, 20_471_808, False),
    (3, (2**32 - 12) // 2, True),
    (3, (2**32 - 12) // 2 + 1, False),  # The row fits, its tail does not.
])
def test_conv1d_state_span_in_elements(runtime, monkeypatch, slots, stride, claimed):
    assert provider.install(importer=runtime.modules.__getitem__)
    # Exercise huge strided views without allocating their backing storage.
    inputs = {
        k: CudaTensor(v.to("meta")) if isinstance(v, torch.Tensor) else v
        for k, v in runtime.inputs.items()
    }
    states = torch.empty_strided((slots, 4, 3), (stride, 1, 4), device="meta")
    inputs["conv_states"] = CudaTensor(states)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    result = runtime.owner.causal_conv1d_fn(**inputs)
    if claimed:
        assert result is runtime.native_result
        assert len(runtime.native_calls) == 1
    else:
        assert result is runtime.official_result
        assert not runtime.imports
        assert runtime.official_calls[0][3] is inputs["conv_states"]
        assert runtime.official_calls[0][5] is inputs["cache_indices"]


def test_conv1d_serialized_admission_and_out_of_place_null_mapping(runtime):
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(lambda _: provider.install(importer=runtime.modules.__getitem__), range(32)))
    assert runtime.imports == []
    assert not runtime.native_calls
    indices = runtime.inputs["cache_indices"]
    before = indices.clone()
    assert runtime.owner.causal_conv1d_fn(**runtime.inputs) is runtime.native_result
    assert runtime.imports == [True]
    call = runtime.native_calls[-1]
    assert call["cache_indices"].tolist() == [-1, 2]
    assert torch.equal(indices, before)
    assert call["cache_indices"].data_ptr() != indices.data_ptr()
    provider.check_health()


@pytest.mark.parametrize("first_slot,null_id,expected", [
    (1, 0, [1, 5]), (0, 0, [-1, 5]), (1, None, [1, 5]), (1, -1, [1, 5]),
])
def test_mtp3_column_view_reaches_vendor_without_mutating_table(
    runtime, first_slot, null_id, expected,
):
    assert provider.install(importer=runtime.modules.__getitem__)
    table = CudaTensor(torch.arange(1, 9, dtype=torch.int32).reshape(2, 4))
    table[0, 0] = first_slot
    before = table.clone()
    indices = table[:, 0]
    assert indices.stride() == (4,)
    inputs = dict(runtime.inputs, cache_indices=indices, null_block_id=null_id,
                  conv_states=CudaTensor(torch.zeros(9, 4, 3)))
    assert runtime.owner.causal_conv1d_fn(**inputs) is runtime.native_result
    assert not runtime.official_calls
    vendor_indices = runtime.native_calls[0]["cache_indices"]
    assert vendor_indices.is_contiguous()
    assert vendor_indices.tolist() == expected
    assert torch.equal(table, before)


@pytest.mark.parametrize("bad", ["metadata_dtype", "metadata_shape", "indices_dtype",
    "indices_shape", "initial_dtype", "initial_shape", "weight_shape", "bias_shape",
    "state_shape", "invalid_null", "invalid_pad", "nonunit_stride", "validation_layout",
    "cpu_input"])
def test_conv1d_unclaimed_metadata_preserves_the_official_call(runtime, bad):
    values = dict(runtime.inputs)
    if bad == "metadata_dtype": values["query_start_loc"] = values["query_start_loc"].float()
    if bad == "metadata_shape": values["query_start_loc"] = values["query_start_loc"].view(1, 3)
    if bad == "indices_dtype": values["cache_indices"] = values["cache_indices"].float()
    if bad == "indices_shape": values["cache_indices"] = values["cache_indices"][:1]
    if bad == "initial_dtype": values["has_initial_state"] = values["has_initial_state"].float()
    if bad == "initial_shape": values["has_initial_state"] = values["has_initial_state"][:1]
    if bad == "weight_shape": values["weight"] = CudaTensor(torch.zeros(3, 4))
    if bad == "bias_shape": values["bias"] = CudaTensor(torch.zeros(3))
    if bad == "state_shape": values["conv_states"] = CudaTensor(torch.zeros(4, 3, 3))
    if bad == "invalid_null": values["null_block_id"] = True
    if bad == "invalid_pad": values["pad_slot_id"] = True
    if bad == "nonunit_stride": values["x"] = CudaTensor(torch.zeros(8, 14)[::2, ::2])
    if bad == "validation_layout": values["validate_data"] = True
    if bad == "cpu_input": values["x"] = torch.zeros(4, 7)
    assert provider.install(importer=runtime.modules.__getitem__)
    assert runtime.owner.causal_conv1d_fn(**values) is runtime.official_result
    assert not runtime.native_calls
    assert not runtime.imports
    assert runtime.official_calls[-1][0] is values["x"]


def test_conv1d_capture_uses_a_static_bound_without_host_copy(runtime, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(provider, "_seq_lens_cpu", lambda _: (_ for _ in ()).throw(AssertionError()))
    assert provider.install(importer=runtime.modules.__getitem__)
    assert runtime.owner.causal_conv1d_fn(**runtime.inputs) is runtime.native_result
    assert runtime.native_calls[-1]["seq_lens_cpu"] == [7]


def test_conv1d_foreign_owner_is_rejected_before_publication(runtime):
    runtime.owner.causal_conv1d_fn = lambda wrong: None
    with pytest.raises(RuntimeError, match="foreign owner|incompatible parameters"):
        provider.install(importer=runtime.modules.__getitem__)
    assert provider._installed is None
    assert not runtime.imports


def test_conv1d_core_abi_drift_is_rejected_without_loading_vendor(runtime):
    foreign = lambda wrong: None
    runtime.owner.causal_conv1d_fn = foreign
    runtime.modules[provider._CANONICAL].causal_conv1d_fn = foreign
    with pytest.raises(RuntimeError, match="incompatible parameters"):
        provider.install(importer=runtime.modules.__getitem__)
    assert provider._installed is None
    assert not runtime.imports


def test_conv1d_reentry_failure_cannot_be_suppressed(runtime, monkeypatch):
    def importer(name):
        with pytest.raises(RuntimeError, match="recursive"):
            provider.install(importer=runtime.modules.__getitem__)
        return runtime.modules[name]
    with pytest.raises(RuntimeError, match="recursive"):
        provider.install(importer=importer)
    assert runtime.owner.causal_conv1d_fn is runtime.official
    with pytest.raises(RuntimeError, match="recursive"):
        provider.check_health()


def test_conv1d_repeated_install_checks_ownership(runtime):
    assert provider.install(importer=runtime.modules.__getitem__)
    runtime.owner.causal_conv1d_fn = runtime.official
    with pytest.raises(RuntimeError, match="no longer owned"):
        provider.install(importer=runtime.modules.__getitem__)


def test_conv1d_concurrent_first_calls_admit_the_vendor_once(runtime):
    assert provider.install(importer=runtime.modules.__getitem__)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(
            lambda _: runtime.owner.causal_conv1d_fn(**runtime.inputs), range(32)))
    assert all(value is runtime.native_result for value in results)
    assert runtime.imports == [True]
    assert len(runtime.native_calls) == 32
    assert not runtime.official_calls


@pytest.mark.parametrize("failure", ["missing_module", "missing_export", "bad_abi"])
def test_conv1d_first_use_failure_is_latched_without_official_fallback(
    runtime, monkeypatch, failure,
):
    loads = []
    if failure == "missing_module":
        monkeypatch.setitem(sys.modules, "causal_conv1d", None)
    elif failure == "missing_export":
        monkeypatch.setitem(sys.modules, "causal_conv1d", ModuleType("causal_conv1d"))

    def load():
        loads.append(True)
        return (lambda wrong: None) if failure == "bad_abi" else runtime.original_loader()
    monkeypatch.setattr(provider, "_hcu_conv1d_fn", load)
    assert provider.install(importer=runtime.modules.__getitem__)
    provider.check_health()
    assert not loads
    for _ in range(2):
        with pytest.raises(RuntimeError, match="provider admission failed"):
            runtime.owner.causal_conv1d_fn(**runtime.inputs)
    assert loads == [True]
    assert provider._kernel is None
    assert not runtime.native_calls and not runtime.official_calls
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D", "0")
    with pytest.raises(RuntimeError, match="provider admission failed"):
        provider.check_health()
    with pytest.raises(RuntimeError, match="provider admission failed"):
        provider.install(importer=runtime.modules.__getitem__)


def test_conv1d_disabled_call_never_resolves_vendor(runtime, monkeypatch):
    assert provider.install(importer=runtime.modules.__getitem__)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D", "0")
    assert runtime.owner.causal_conv1d_fn(**runtime.inputs) is runtime.official_result
    assert not runtime.imports
    provider.check_health()


def test_conv1d_swallowed_recursive_admission_cannot_publish_kernel(runtime, monkeypatch):
    def load():
        with pytest.raises(RuntimeError, match="recursive.*admission"):
            runtime.owner.causal_conv1d_fn(**runtime.inputs)
        return runtime.native
    monkeypatch.setattr(provider, "_hcu_conv1d_fn", load)
    assert provider.install(importer=runtime.modules.__getitem__)
    with pytest.raises(RuntimeError, match="recursive.*admission"):
        runtime.owner.causal_conv1d_fn(**runtime.inputs)
    assert provider._kernel is None
    assert not runtime.native_calls and not runtime.official_calls
    with pytest.raises(RuntimeError, match="recursive.*admission"):
        provider.check_health()


def test_conv1d_fork_reset_refuses_inherited_incomplete_admission(runtime, monkeypatch):
    monkeypatch.setattr(provider, "_resolving", True)
    provider._after_fork_child()
    with pytest.raises(RuntimeError, match="inherited incomplete"):
        provider.check_health()
