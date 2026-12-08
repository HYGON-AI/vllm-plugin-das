# SPDX-License-Identifier: Apache-2.0
"""Portable contracts for conv1d admission, routing and metadata safety."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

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
                           native_result=native_result, official_result=official_result)


def test_conv1d_serialized_admission_and_out_of_place_null_mapping(runtime):
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(lambda _: provider.install(importer=runtime.modules.__getitem__), range(32)))
    assert runtime.imports == [True]
    assert not runtime.native_calls
    indices = runtime.inputs["cache_indices"]
    before = indices.clone()
    assert runtime.owner.causal_conv1d_fn(**runtime.inputs) is runtime.native_result
    call = runtime.native_calls[-1]
    assert call["cache_indices"].tolist() == [-1, 2]
    assert torch.equal(indices, before)
    assert call["cache_indices"].data_ptr() != indices.data_ptr()
    provider.check_health()


@pytest.mark.parametrize("bad", ["metadata_dtype", "metadata_shape", "indices_dtype",
    "indices_shape", "initial_dtype", "initial_shape", "weight_shape", "bias_shape",
    "state_shape", "invalid_null", "invalid_pad", "nonunit_stride", "validation_layout"])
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
    assert provider.install(importer=runtime.modules.__getitem__)
    assert runtime.owner.causal_conv1d_fn(**values) is runtime.official_result
    assert not runtime.native_calls
    assert runtime.official_calls[-1][0] is values["x"]


def test_conv1d_capture_uses_a_static_bound_without_host_copy(runtime, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(provider, "_seq_lens_cpu", lambda _: (_ for _ in ()).throw(AssertionError()))
    assert provider.install(importer=runtime.modules.__getitem__)
    assert runtime.owner.causal_conv1d_fn(**runtime.inputs) is runtime.native_result
    assert runtime.native_calls[-1]["seq_lens_cpu"] == [7]


@pytest.mark.parametrize("bad", ["core", "vendor"])
def test_conv1d_abi_drift_is_rejected_before_publication(runtime, monkeypatch, bad):
    original = runtime.owner.causal_conv1d_fn
    if bad == "core":
        foreign = lambda wrong: None
        runtime.owner.causal_conv1d_fn = foreign
    else:
        monkeypatch.setattr(provider, "_hcu_conv1d_fn", lambda: (lambda wrong: None))
    with pytest.raises(RuntimeError, match="foreign owner|incompatible parameters"):
        provider.install(importer=runtime.modules.__getitem__)
    assert provider._installed is None
    if bad == "vendor": assert runtime.owner.causal_conv1d_fn is original


def test_conv1d_reentry_failure_cannot_be_suppressed(runtime, monkeypatch):
    def load():
        with pytest.raises(RuntimeError, match="recursive"):
            provider.install(importer=runtime.modules.__getitem__)
        return runtime.native
    monkeypatch.setattr(provider, "_hcu_conv1d_fn", load)
    with pytest.raises(RuntimeError, match="recursive"):
        provider.install(importer=runtime.modules.__getitem__)
    assert runtime.owner.causal_conv1d_fn is runtime.official
    with pytest.raises(RuntimeError, match="recursive"):
        provider.check_health()


def test_conv1d_repeated_install_checks_ownership(runtime):
    assert provider.install(importer=runtime.modules.__getitem__)
    runtime.owner.causal_conv1d_fn = runtime.official
    with pytest.raises(RuntimeError, match="no longer owned"):
        provider.install(importer=runtime.modules.__getitem__)
