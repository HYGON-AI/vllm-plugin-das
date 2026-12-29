# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from types import SimpleNamespace

import pytest
from hcu_vllm_das import qwen4_ipc_agrs as ipc


@pytest.fixture
def packaged(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_HCU_IPC_AGRS_LIB", raising=False)
    monkeypatch.setattr(ipc, "__file__", str(tmp_path / "qwen4_ipc_agrs.py"))
    monkeypatch.setattr(ipc.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ipc.torch.cuda, "current_device", lambda: 0)
    props = SimpleNamespace(gcnArchName="gfx936:sramecc+")
    monkeypatch.setattr(ipc.torch.cuda, "get_device_properties", lambda _: props)
    library = tmp_path / "_gfx936" / "libipc_agrs_v1.so"
    library.parent.mkdir()
    library.touch()
    return library, props


def test_library_priority(packaged, monkeypatch, tmp_path):
    library, _ = packaged
    assert ipc._default_lib_path() == library
    override = tmp_path / "custom.so"
    monkeypatch.setenv("VLLM_HCU_IPC_AGRS_LIB", str(override))
    assert ipc._default_lib_path() == override
    monkeypatch.delenv("VLLM_HCU_IPC_AGRS_LIB")
    library.unlink()
    assert ipc._default_lib_path() == Path("~/.local/lib/vllm-hcu/libipc_agrs_v1.so").expanduser()


def test_non_gfx936_workers_skip_packaged_binary_and_build(packaged, monkeypatch, tmp_path):
    _, props = packaged
    props.gcnArchName = "gfx928"
    assert ipc._default_lib_path() is None
    override = tmp_path / "custom.so"
    monkeypatch.setenv("VLLM_HCU_IPC_AGRS_LIB", str(override))
    assert ipc._default_lib_path() is None
    override.touch()
    assert ipc._default_lib_path() == override


@pytest.mark.parametrize("backend", ["auto", "triton", "aiter"])
def test_int8_carrier_requires_matching_experts(backend):
    scheme = {
        "weights": SimpleNamespace(type="int", num_bits=8, symmetric=True, dynamic=False),
        "input_activations": SimpleNamespace(
            type="int", num_bits=8, symmetric=True, dynamic=True, strategy="token"
        ),
    }
    schemes = {"Linear": scheme}
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=backend),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_moe")),
        quant_config=SimpleNamespace(target_scheme_map=schemes),
    )
    assert ipc._can_dispatch_int8(config) is (backend == "aiter")
    schemes["RoutedExperts"] = {}
    assert not ipc._can_dispatch_int8(config)
    schemes["RoutedExperts"] = scheme
    scheme["weights"].num_bits = 4
    assert not ipc._can_dispatch_int8(config)
    config.quant_config = None
    assert not ipc._can_dispatch_int8(config)
