# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest

from hcu_vllm_das import deepseek_mtp_checkpoint as checkpoint


@pytest.fixture
def hcu(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    platform = SimpleNamespace(is_rocm=lambda: True, device_name="hcu")
    monkeypatch.setitem(sys.modules, "vllm.platforms", SimpleNamespace(current_platform=platform))
    return platform


def test_lazy_activation_preserves_core_ownership_and_master_switch(monkeypatch, hcu):
    watched = {}
    monkeypatch.setattr(checkpoint.post_import, "on_module_loaded", watched.__setitem__)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    checkpoint.install()
    assert not watched
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    checkpoint.install()
    bind = watched["vllm.model_executor.models.deepseek_mtp"]

    class Draft:
        config = SimpleNamespace(architectures=["DeepSeekMTPModel"])

    module = SimpleNamespace(DeepSeekMTP=Draft)
    bind(module)  # No mapper on a different Core revision.
    assert not hasattr(Draft, "is_unused_checkpoint_weight")
    module.get_spec_layer_idx_from_weight_name = lambda config, name: None
    hcu.device_name = "cuda"
    bind(module)
    assert not hasattr(Draft, "is_unused_checkpoint_weight")
    hcu.device_name = "hcu"
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    bind(module)
    assert not hasattr(Draft, "is_unused_checkpoint_weight")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    native = object()
    Draft.is_unused_checkpoint_weight = native
    bind(module)
    assert Draft.is_unused_checkpoint_weight is native
    del Draft.is_unused_checkpoint_weight
    bind(module)
    hook = Draft.is_unused_checkpoint_weight
    bind(module)
    assert Draft.is_unused_checkpoint_weight is hook

    class Derived(Draft):
        pass

    target = "model.layers.0.mlp.gate.weight"
    assert Draft().is_unused_checkpoint_weight(target)
    assert not Derived().is_unused_checkpoint_weight(target)
    alias = Draft()
    alias.config = SimpleNamespace(architectures=["DeepseekV32MTPModel"])
    assert not alias.is_unused_checkpoint_weight(target)
    # An explicit draft takes precedence, even when self.config looks eligible.
    instance = Draft()
    spec = SimpleNamespace()
    instance.vllm_config = SimpleNamespace(speculative_config=spec)
    for other in (SimpleNamespace(hf_config=alias.config), SimpleNamespace(),
                  SimpleNamespace(hf_config=SimpleNamespace(architectures=[]))):
        spec.draft_model_config = other
        assert not instance.is_unused_checkpoint_weight(target)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not Draft().is_unused_checkpoint_weight(target)


@pytest.mark.parametrize("separate", [False, True])
def test_core_draft_shards_keep_pp_embedding_aliases_and_scales(monkeypatch, tmp_path, separate):
    import torch
    from safetensors.torch import save_file
    from vllm.model_executor.model_loader.weight_utils import filter_safetensors_files_by_weight_name
    from vllm.model_executor.models import deepseek_mtp as mtp
    from vllm.platforms import current_platform

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")
    monkeypatch.setattr(mtp, "fused_moe_make_expert_params_mapping", lambda *a, **kw: [])

    # Exercise Core's loader with tiny parameter sinks instead of constructing a MoE.
    class Draft:
        config = SimpleNamespace(architectures=["DeepSeekMTPModel"], num_hidden_layers=3,
                                 num_nextn_predict_layers=2, n_routed_experts=1)
        model = SimpleNamespace(mtp_start_layer_idx=3)
        fused_shared_expert_layers = set()
        load_weights = mtp.DeepSeekMTP.load_weights
        _rewrite_spec_layer_name = mtp.DeepSeekMTP._rewrite_spec_layer_name

    checkpoint._bind(SimpleNamespace(
        DeepSeekMTP=Draft,
        get_spec_layer_idx_from_weight_name=mtp.get_spec_layer_idx_from_weight_name,
    ))
    draft = Draft()
    if separate:
        # V2 selects the class using draft_model_config, but DeepSeekMTP.__init__
        # receives the target VllmConfig. Core uses self.config for layer numbering.
        target = SimpleNamespace(architectures=["DeepseekV3ForCausalLM"], num_hidden_layers=3,
                                 num_nextn_predict_layers=2, n_routed_experts=1)
        draft.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=target),
            speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["DeepSeekMTPModel"]))),
        )
        draft.config = draft.vllm_config.model_config.hf_config
    shards = (
        ("model.layers.2.mlp.gate.weight", "lm_head.weight"),
        ("model.layers.30.hnorm.weight", "model.layers.5.enorm.weight"),
        ("model.embed_tokens.weight",),
        ("model.layers.0.enorm.weight", "model.layers.3.shared_head.head.weight"),
        ("layers.3.hnorm.weight",),
        ("model.language_model.layers.3.enorm.weight",),
        ("model.layers.4.self_attn.k_proj.weight_scale",),
    )
    files = []
    for i, keys in enumerate(shards):
        files.append(str(tmp_path / f"{i}.safetensors"))
        save_file({key: torch.ones(1) for key in keys}, files[-1])
    accepted = []
    param = SimpleNamespace(weight_loader=lambda _, name: accepted.append(name))
    draft.named_parameters = lambda: [
        (key.replace("layers.4.", "layers.4.mtp_block."), param)
        for keys in shards for key in keys
    ]
    names = [key for keys in shards for key in keys]
    draft.load_weights((key, key) for key in names)
    unused = draft.is_unused_checkpoint_weight
    assert "model.embed_tokens.weight" in accepted
    assert accepted == [name for name in names if not unused(name)]
    assert filter_safetensors_files_by_weight_name(files, unused) == files[2:]
    assert filter_safetensors_files_by_weight_name(files[:2], unused) == files[:2]
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert filter_safetensors_files_by_weight_name(files, unused) == files
