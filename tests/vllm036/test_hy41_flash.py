# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
import sys
from types import SimpleNamespace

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
    ]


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
