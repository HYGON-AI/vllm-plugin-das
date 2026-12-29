# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hcu_vllm_das import hy41_flash as flash


def _model(enabled=True, layers=5):
    config = SimpleNamespace(num_nextn_predict_layers=0,
                             dfly_enable_logit_correction=enabled,
                             dfly_num_hidden_layers=layers)
    return SimpleNamespace(config=config, _seen_weights=set())


def _core(self, weights):
    for name, value in weights:
        if name.startswith("model.dfly_layers."):
            raise ValueError(f"Undeclared auxiliary Flash weight: {name}")
        yield name, value


def test_draft_filter_preserves_target_and_audit():
    model = _model()
    target = ("model.layers.0.weight", object())
    stream = [(key, object()) for key in flash._CORRECTION]
    assert len(stream) == 7
    load = flash._target_loader(_core)
    assert list(load(model, iter([*stream, target]))) == [target]
    assert model._seen_weights == flash._CORRECTION
    with pytest.raises(ValueError, match="Duplicate Flash"):
        list(load(model, stream))


@pytest.mark.parametrize("enabled,layers,leaf", [
    (False, 5, "down_proj.weight"),
    (True, 0, "slot_scale"),
    (True, 5, "unknown.weight"),
    (True, 5, "down_proj.weight_scale"),
])
def test_unknown_or_undeclared_stays_with_core(enabled, layers, leaf):
    name = "model.dfly_layers.logit_correction." + leaf
    with pytest.raises(ValueError, match="Undeclared auxiliary"):
        list(flash._target_loader(_core)(_model(enabled, layers), [(name, None)]))


class _AcceleratorFailure(RuntimeError):
    error_code = 2


def _engram_test_allocator(monkeypatch):
    from hcu_vllm_das import engram_host

    stub = SimpleNamespace(empty=Mock(), AcceleratorError=_AcceleratorFailure)
    monkeypatch.setattr(flash.hcu_env, "vllm_custom_ops_allowed", lambda: True)
    register = Mock()
    monkeypatch.setattr(engram_host, "allocate_registered", register)
    return engram_host.PinnedTableTorch(stub), stub.empty, register


@pytest.mark.parametrize("shape,dtype", [((3, 5), "bfloat16"), (7, "bfloat16"),
                                        ((2, 8), "float8_e4m3fn")])
def test_engram_pinned_oom_preserves_layout(monkeypatch, shape, dtype):
    import torch

    proxy, native, register = _engram_test_allocator(monkeypatch)
    expected = torch.empty(shape, dtype=getattr(torch, dtype))
    kwargs = dict(dtype=expected.dtype, device=torch.device("cpu"), pin_memory=True)
    register.return_value = torch.zeros(expected.nbytes, dtype=torch.uint8)
    native.return_value = expected
    assert proxy.empty(shape, **kwargs) is expected
    register.assert_not_called()
    native.side_effect = _AcceleratorFailure("localized error")
    result = proxy.empty(shape, **kwargs)
    register.assert_called_once_with(expected.nbytes)
    assert result.dtype == expected.dtype and result.shape == expected.shape
    assert result.data_ptr() == register.return_value.data_ptr()
    assert result.is_contiguous()


@pytest.mark.parametrize("case", ["disabled", "device", "pageable", "other-code",
                                  "untyped", "layout", "zero", "registration"])
def test_engram_pinned_oom_preserves_errors(monkeypatch, case):
    import torch

    proxy, native, register = _engram_test_allocator(monkeypatch)
    error = RuntimeError("out of memory") if case == "untyped" else _AcceleratorFailure()
    if case == "other-code":
        error.error_code = 1
    native.side_effect = error
    monkeypatch.setattr(flash.hcu_env, "vllm_custom_ops_allowed", lambda: case != "disabled")
    failed = RuntimeError("registration failed")
    register.side_effect = failed
    kwargs = dict(dtype=torch.bfloat16, device="cuda" if case == "device" else "cpu",
                  pin_memory=case != "pageable")
    if case == "layout":
        kwargs["layout"] = torch.sparse_coo
    with pytest.raises(RuntimeError) as caught:
        proxy.empty((0 if case == "zero" else 2, 3), **kwargs)
    if case == "registration":
        assert caught.value is failed and failed.__context__ is error
        register.assert_called_once_with(12)
    else:
        assert caught.value is error
        register.assert_not_called()


def test_master_switch(monkeypatch):
    calls = []
    monkeypatch.setattr(flash.post_import, "on_module_loaded", lambda *a: calls.append(a))
    monkeypatch.setattr(flash.hcu_env, "vllm_custom_ops_allowed", lambda: False)
    flash.install()
    assert not calls
    monkeypatch.setattr(flash.hcu_env, "vllm_custom_ops_allowed", lambda: True)
    flash.install()
    assert calls == [
        ("vllm.config.vllm", flash._bind_graph_policy),
        ("vllm.models.hy_v4_flash.amd.model", flash._bind),
        ("vllm.models.hy_v4_flash.common.engram", flash._bind_engram),
        ("vllm.models.hy_v4_flash.common.vl_model", flash._bind_text_positions),
    ]


def test_text_positions_only_on_inherited_flash_method(monkeypatch):
    class Standard:
        def get_mrope_input_positions(self, input_tokens, mm_features):
            return input_tokens, mm_features

    class Flash(Standard):
        pass

    runtime = SimpleNamespace(is_hcu_platform=lambda: False)
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.models.hy_v4_flash.runtime", runtime)
    module = SimpleNamespace(HYV4VLForConditionalGeneration=Standard,
                             HYV4FlashVLForConditionalGeneration=Flash)
    native = Standard.get_mrope_input_positions
    monkeypatch.setattr(flash.hcu_env, "vllm_custom_ops_allowed", lambda: True)
    flash._bind_text_positions(module)
    assert Flash.get_mrope_input_positions is native
    runtime.is_hcu_platform = lambda: True
    flash._bind_text_positions(module)
    selected = Flash.get_mrope_input_positions
    assert selected is not native and Standard.get_mrope_input_positions is native
    flash._bind_text_positions(module)
    assert Flash.get_mrope_input_positions is selected

    class LengthOnly:
        def __len__(self):
            return 65536

    torch = SimpleNamespace(long=object(), arange=Mock())
    monkeypatch.setitem(sys.modules, "torch", torch)
    positions, delta = Flash().get_mrope_input_positions(LengthOnly(), [])
    torch.arange.assert_called_once_with(65536, dtype=torch.long, device="cpu")
    torch.arange.return_value.expand.assert_called_once_with(3, -1)
    assert positions is torch.arange.return_value.expand.return_value and delta == 0
    features = [object()]
    assert Flash().get_mrope_input_positions([42], features) == ([42], features)
    monkeypatch.setattr(flash.hcu_env, "vllm_custom_ops_allowed", lambda: False)
    assert Flash().get_mrope_input_positions([42], []) == ([42], [])

    # Keep a future Flash-specific implementation in control.
    monkeypatch.setattr(flash.hcu_env, "vllm_custom_ops_allowed", lambda: True)

    def custom(*args):
        raise AssertionError

    Flash.get_mrope_input_positions = custom
    flash._bind_text_positions(module)
    assert Flash.get_mrope_input_positions is custom


def _check_installed_positions(enabled, checkpoint=None):
    import torch
    from vllm.models.hy_v4.common.vl_model import HYV4VLForConditionalGeneration
    from vllm.models.hy_v4_flash.common.vl_model import HYV4FlashVLForConditionalGeneration
    from vllm.v1.worker.gpu.mm.rope import RopeState

    cls = HYV4FlashVLForConditionalGeneration
    if checkpoint:
        from vllm.engine.arg_utils import EngineArgs
        from vllm.model_executor.model_loader.utils import get_model_architecture

        config = EngineArgs(model=checkpoint, language_model_only=True).create_model_config()
        cls, arch = get_model_architecture(config)
        assert cls is HYV4FlashVLForConditionalGeneration, arch
        assert config.get_multimodal_config().language_model_only
        assert config.uses_mrope and config.mrope_num_dims == 3
        print(f"{arch} language_model_only=True mrope_num_dims=3 quant={config.quantization}")

    native = HYV4VLForConditionalGeneration.get_mrope_input_positions
    selected = cls.get_mrope_input_positions
    assert (selected is not native) == enabled
    writes = []
    state = SimpleNamespace(
        num_dims=3, prefill_delta=SimpleNamespace(np={}),
        prefill_positions=SimpleNamespace(stage_write=lambda *args: writes.append(args)),
    )
    model = object.__new__(cls)
    for length, offset in ((0, None), (1, 2), (65536, None), (31, -4)):
        tokens = list(range(length))
        expected, delta = native(None, tokens, [])
        actual, got_delta = selected(None, tokens, [])
        torch.testing.assert_close(actual, expected)
        assert got_delta == delta == 0
        if enabled:
            assert actual.stride(0) == 0
        writes.clear()
        RopeState.init_prefill_positions(state, 1, model, tokens, [], offset)
        assert state.prefill_delta.np[1] == (offset or 0)
        assert [(row, start) for row, start, _ in writes] == [(3, 0), (4, 0), (5, 0)]
        shifted = (expected + (offset or 0)).clamp_min(0)
        for axis, (_, _, values) in enumerate(writes):
            torch.testing.assert_close(torch.from_numpy(values), shifted[axis])
        if checkpoint:
            print(f"tokens={length} delta={offset} axes_verified={len(writes)} "
                  f"storage_bytes={actual.untyped_storage().nbytes()} "
                  f"native_bytes={expected.untyped_storage().nbytes()}")


def _check_installed_engram(enabled):
    import torch
    from unittest.mock import patch
    from vllm.models.hy_v4_flash.common import engram
    from hcu_vllm_das.engram_host import PinnedTableTorch

    cls = engram.FlashEmbedding
    assert engram.torch is torch
    if not enabled:
        assert cls.__init__.__globals__["torch"] is torch
        assert cls._load_shard.__globals__["torch"] is torch
        return
    load = cls._load_shard
    flash._bind_engram(engram)
    assert cls._load_shard is load
    proxy = load.__globals__["torch"]
    assert isinstance(proxy, PinnedTableTorch)
    assert cls.__init__.__globals__["torch"] is proxy

    # Induce a failure in the private allocator only. Registration, slicing,
    # copying, UVA reads and reloading use the installed implementation.
    owner = object.__new__(cls)
    torch.nn.Module.__init__(owner)
    owner.embedding = torch.nn.Module()
    owner.embedding.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    owner.embedding.register_parameter("weight_scale_inv", None)
    owner.vocab_start, owner.vocab_end = 2, 6
    owner.num_embeddings, owner.dim = 8, 16
    owner.cpu_offload, owner.fp8 = True, False
    value = torch.arange(128, dtype=torch.bfloat16).view(8, 16)
    native = SimpleNamespace(**vars(torch))
    native.empty = Mock(side_effect=_AcceleratorFailure())
    native.AcceleratorError = _AcceleratorFailure
    with patch.object(proxy, "_native", native):
        for delta in (0, 16):
            data = value + delta
            owner.load_weights([("embedding.weight", data)])
            assert owner.embedding.weight.is_pinned()
            view, scale = owner.tables()
            assert view.is_cuda and scale is None
            assert torch.equal(view.cpu(), data[2:6])
        assert native.empty.call_count == 1


@pytest.mark.hcu
@pytest.mark.parametrize("enabled", [True, False])
def test_installed_decoder_binding(enabled):
    env = os.environ.copy()
    env.pop("HCU_ADAPTER_HOST", None)
    env.pop("VLLM_PLUGINS", None)
    if enabled:
        env.pop("VLLM_HCU_USE_CUSTOM_OPS", None)
    else:
        env["VLLM_HCU_USE_CUSTOM_OPS"] = "0"
    subprocess.run([sys.executable, "-P", __file__, str(int(enabled))],
                   env=env, check=True, timeout=180)


if __name__ == "__main__":
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from hcu_vllm_das.models.hy_v4_flash.runtime import is_hcu_platform
    from vllm.config import VllmConfig
    from vllm.config.vllm import default_breakable_cudagraph_architectures
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.models.hy_v4_flash.amd import model

    assert is_hcu_platform(), "The decoder binding test requires a visible HCU"
    assert len(sys.argv) in (2, 3) and sys.argv[1] in ("0", "1")
    _check_installed_positions(sys.argv[1] == "1", *sys.argv[2:])
    _check_installed_engram(sys.argv[1] == "1")
    defaults = default_breakable_cudagraph_architectures()
    for arch in (*flash._FLASH_ARCHES, "HYV4ForCausalLM", "Qwen3ForCausalLM"):
        expected = arch in defaults or (sys.argv[1] == "1" and arch in flash._FLASH_ARCHES)
        for outer, text in (([arch], []), ([], [arch])):
            model_config = SimpleNamespace(
                architectures=outer, hf_text_config=SimpleNamespace(architectures=text)
            )
            context = SimpleNamespace(model_config=model_config)
            assert VllmConfig._uses_breakable_cudagraph_by_default(context) is expected
    for arch in ("HYV4FlashForCausalLM", "HYV4FlashVLForConditionalGeneration"):
        assert ModelRegistry.models[arch].module_name == "vllm.models.hy_v4_flash"
    init = model.HYV4FlashDecoderLayer.__init__
    native = model.HYV4FlashAttention
    assert native.__module__ == "vllm.models.hy_v4_flash.amd.attention"
    selected = init.__globals__["HYV4FlashAttention"]
    if sys.argv[1] == "1":
        from hcu_vllm_das.models.hy_v4_flash.attention import HYV4FlashAttention

        assert selected is HYV4FlashAttention
        flash.install()
        assert model.HYV4FlashDecoderLayer.__init__ is init
        loader = model.HYV4FlashForCausalLM._target_weights
        owner = _model()
        target = ("model.norm.weight", object())
        declared = ("model.dfly_layers.logit_correction.slot_scale", object())
        assert list(loader(owner, [declared, target])) == [target]
        with pytest.raises(ValueError, match="Duplicate Flash"):
            list(loader(owner, [declared]))
        with pytest.raises(ValueError, match="Undeclared auxiliary"):
            list(loader(_model(False), [declared]))
    else:
        assert selected is native
