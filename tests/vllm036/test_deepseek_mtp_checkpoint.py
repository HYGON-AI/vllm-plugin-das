# SPDX-License-Identifier: Apache-2.0
import sys
from inspect import unwrap
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hcu_vllm_das import mtp_checkpoint as checkpoint


@pytest.fixture
def hcu(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    platform = SimpleNamespace(is_rocm=lambda: True, device_name="hcu")
    monkeypatch.setitem(sys.modules, "vllm.platforms", SimpleNamespace(current_platform=platform))
    return platform


def test_v4_draft_shards_use_core_filter_and_keep_checkpoint_aliases(tmp_path, monkeypatch, hcu):
    import torch
    from safetensors.torch import save_file
    from vllm.model_executor.model_loader.weight_utils import filter_safetensors_files_by_weight_name
    from vllm.model_executor.models import utils

    class Draft:
        config = SimpleNamespace(num_hidden_layers=7, num_nextn_predict_layers=2)
        model = SimpleNamespace(mtp_start_layer_idx=7, num_mtp_layers=2)

    checkpoint.bind_v4_filter(utils, Draft)
    unused = Draft().is_unused_checkpoint_weight
    files = []
    for i, names in enumerate((
        ("layers.0.ffn.w1.weight", "model.layers.6.attn.weight_scale"),
        ("layers.4.ffn.w1.weight", "mtp.0.emb.tok_emb.weight"),
        ("mtp.1.head.weight", "mtp.1.ffn.w2.weight_scale"),
        ("model.layers.7.ffn.w1.weight",),
        ("layers.8.ffn.w3.weight",),
    )):
        path = tmp_path / f"{i}.safetensors"
        save_file({name: torch.ones(1) for name in names}, str(path))
        files.append(str(path))
    assert filter_safetensors_files_by_weight_name(files, unused) == files[1:]
    assert not unused("model.language_model.layers.8.attn.scale")
    assert not unused("model.mtp.0.head.weight")
    native = Draft.is_unused_checkpoint_weight
    checkpoint.bind_v4_filter(utils, Draft)
    assert Draft.is_unused_checkpoint_weight is native
    Draft.model.num_mtp_layers = 1
    assert not unused("layers.1.ffn.w1.weight")
    Draft.model.num_mtp_layers = 2
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert filter_safetensors_files_by_weight_name(files, unused) == files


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


def test_ct_exclusions_use_core_draft_mapping_only(monkeypatch):
    from hcu_adapter.infra import registry
    from vllm.models.hy_v4.nvidia import mtp
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")
    watched = {}
    monkeypatch.setattr(checkpoint.post_import, "on_module_loaded", watched.__setitem__)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    checkpoint.install()
    bind = watched[mtp.__name__]
    attrs = ("ignored_layers", "exclude_modules")
    monkeypatch.setattr(mtp, "_MTP_QUANT_EXCLUSION_ATTRS", attrs)

    def replace(owner, name, value, *, namespace, expected):
        assert getattr(owner, name) is expected is attrs
        monkeypatch.setattr(owner, name, value)

    monkeypatch.setattr(registry, "replace", replace)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    bind(mtp)
    assert mtp._MTP_QUANT_EXCLUSION_ATTRS is attrs
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    bind(mtp)
    bind(mtp)
    assert mtp._MTP_QUANT_EXCLUSION_ATTRS == (*attrs, "ignore")
    original = ["model.mtp_layers.0.self_attn.linear_gate",
                "model.mtp_layers.1.mlp.gate", "model.layers.0.mlp.gate"]
    target = SimpleNamespace(ignore=original.copy())
    draft = mtp._remap_mtp_quant_exclusions(target, 23, 2)
    assert target.ignore == original
    assert draft.ignore == original + ["model.layers.23.self_attn.linear_gate",
                                       "model.layers.24.mlp.gate"]
    # The other projections still require their checkpoint scales.
    assert "model.layers.23.self_attn.q_a_proj" not in draft.ignore
    target.ignored_layers = ["model.mtp_layers.0.norm"]
    draft = mtp._remap_mtp_quant_exclusions(target, 23, 2)
    assert draft.ignored_layers[-1] == "model.layers.23.norm"
    assert draft.ignore == original


def test_core_mtp_still_rejects_a_missing_fp8_projection_scale():
    import torch
    from vllm.models.hy_v4.nvidia.mtp import HYV4MTP

    # Exercise Core's checkpoint rewrite and scale coverage without allocating
    # the whole draft model. Only the second projection is quantized.
    draft = HYV4MTP.__new__(HYV4MTP)
    torch.nn.Module.__init__(draft)
    draft.config = SimpleNamespace(num_hidden_layers=23, n_routed_experts=0)
    draft.quant_config = SimpleNamespace(ignore=["model.layers.23.self_attn.linear_gate"])
    params = {
        "linear_gate.weight": torch.ones(1, dtype=torch.bfloat16),
        "o_proj.weight": torch.ones(1).to(torch.float8_e4m3fn),
        "o_proj.weight_scale": torch.ones(1),
    }
    prefix = "model.layers.23.mtp_block.self_attn."
    draft.named_parameters = lambda: [(prefix + k, torch.empty_like(v)) for k, v in params.items()]
    weights = [("model.mtp_layers.0.self_attn." + k, v) for k, v in params.items()]
    with pytest.raises(ValueError, match=r"Missing MTP checkpoint weight scales: .*o_proj\.weight_scale"):
        draft.load_weights(weights[:-1])
    assert draft.load_weights(weights) == {prefix + k for k in params}


def _write_shards(tmp_path, shards):
    import torch
    from safetensors.torch import save_file

    files = []
    for i, keys in enumerate(shards):
        files.append(str(tmp_path / f"{i}.safetensors"))
        save_file({key: torch.ones(1) for key in keys}, files[-1])
    return files


def test_minimax_requires_actual_draft_layers_on_complete_load_only(monkeypatch, hcu):
    watched = {}
    monkeypatch.setattr(checkpoint.post_import, "on_module_loaded", watched.__setitem__)
    checkpoint.install()

    class Draft:
        # Core reports post-mapping parameter names, not checkpoint keys.
        model = SimpleNamespace(layers={"0": object(), "1": object()})

        def _map_checkpoint_name(self, key):
            if key.startswith("shared."):
                return "lm_head.weight"
            return key.removeprefix("draft.") if key.startswith("draft.") else None

        def load_weights(self, weights):
            return {mapped for key in weights if (mapped := self._map_checkpoint_name(key))}

    module = SimpleNamespace(MiniMaxM3MTP=Draft, weight_update_active=lambda: False)
    bind = watched["vllm.models.minimax_m3.amd.mtp"]
    bind(module)
    load = Draft.load_weights
    bind(module)
    assert Draft.load_weights is load
    draft = Draft()
    first = "draft.model.layers.0.norm.weight"
    second = "draft.model.layers.1.norm.weight"
    assert draft.is_unused_checkpoint_weight("target.weight")
    assert not draft.is_unused_checkpoint_weight("shared.weight")
    assert not draft.is_unused_checkpoint_weight(second)
    assert draft.load_weights(iter([second, first])) == {
        "model.layers.0.norm.weight", "model.layers.1.norm.weight",
    }
    for keys in ([], ["shared.weight"], [first, first, "draft.model.layers.10.norm.weight"]):
        with pytest.raises(ValueError, match="MTP.*1"):
            draft.load_weights(iter(keys))
    module.weight_update_active = lambda: True
    assert draft.load_weights([first]) == {"model.layers.0.norm.weight"}
    module.weight_update_active = lambda: False
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not draft.is_unused_checkpoint_weight("target.weight")
    assert not draft.load_weights([])


@pytest.mark.parametrize("prefix", ["", "language_model."])
def test_minimax_native_loader_rejects_shared_only_shards(monkeypatch, tmp_path, prefix):
    import torch
    from vllm.model_executor.model_loader.weight_utils import filter_safetensors_files_by_weight_name
    from vllm.models.minimax_m3.amd import mtp
    from vllm.platforms import current_platform

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")
    monkeypatch.setattr(mtp, "fused_moe_make_expert_params_mapping", lambda *a, **kw: [])

    class Draft(torch.nn.Module):
        load_weights = unwrap(mtp.MiniMaxM3MTP.load_weights)
        _map_checkpoint_name = mtp.MiniMaxM3MTP._map_checkpoint_name

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_local_experts=1)
            self._tracks_own_embed = True
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleDict({"0": torch.nn.LayerNorm(1, bias=False)})
            self.model.embed_tokens = torch.nn.LayerNorm(1, bias=False)
            self.lm_head = torch.nn.LayerNorm(1, bias=False)

    checkpoint._bind_minimax(SimpleNamespace(MiniMaxM3MTP=Draft,
                                             weight_update_active=mtp.weight_update_active))
    draft = Draft()
    shared = [prefix + "model.embed_tokens.weight", prefix + "lm_head.weight"]
    layer = prefix + "model.mtp.layers.0.weight"
    files = _write_shards(tmp_path, [("target.weight",), shared, ("target.other", layer)])
    keep = filter_safetensors_files_by_weight_name(files, draft.is_unused_checkpoint_weight)
    assert keep == files[1:]
    with pytest.raises(ValueError, match="MTP.*0"):
        draft.load_weights((key, torch.ones(1)) for key in shared)
    assert draft.load_weights([(layer, torch.ones(1))]) == {"model.layers.0.weight"}


@pytest.mark.parametrize("separate", [False, True])
def test_core_draft_shards_keep_pp_embedding_aliases_and_scales(monkeypatch, tmp_path, separate):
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
    files = _write_shards(tmp_path, shards)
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


def _hy_bind(monkeypatch):
    watched = {}
    monkeypatch.setattr(checkpoint.post_import, "on_module_loaded", watched.__setitem__)
    checkpoint.install()
    return watched["vllm.model_executor.models.hy_v3_mtp"]


def test_hy_v3_lazy_binding_preserves_native_and_checks_draft_range(monkeypatch, hcu):
    bind = _hy_bind(monkeypatch)

    class Draft:
        config = SimpleNamespace(architectures=["HYV3MTPModel"], num_hidden_layers=3,
                                 num_nextn_predict_layers=2)
        model = SimpleNamespace(mtp_start_layer_idx=3, num_mtp_layers=2)

    module = SimpleNamespace(HYV3MTP=Draft)
    bind(module)
    assert not hasattr(Draft, "is_unused_checkpoint_weight")
    module.get_spec_layer_idx_from_weight_name = lambda config, name: None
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

    target = "model.layers.0.mlp.gate.weight"
    assert Draft().is_unused_checkpoint_weight(target)
    draft = Draft()
    for start, count in ((4, 2), (3, 1)):
        draft.model = SimpleNamespace(mtp_start_layer_idx=start, num_mtp_layers=count)
        assert not draft.is_unused_checkpoint_weight(target)
    for start, count in ((0, 2), (3, 0), (3, None)):
        draft.model = SimpleNamespace(mtp_start_layer_idx=start, num_mtp_layers=count)
        draft.config = SimpleNamespace(architectures=["HYV3MTPModel"], num_hidden_layers=start,
                                       num_nextn_predict_layers=count)
        assert not draft.is_unused_checkpoint_weight(target)
    draft = Draft()
    draft.config = SimpleNamespace()
    assert not draft.is_unused_checkpoint_weight(target)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not Draft().is_unused_checkpoint_weight(target)


@pytest.mark.parametrize("architecture", ["HYV3MTPModel", "HYV3ForCausalLM"])
def test_hy_v3_core_draft_shards_keep_shared_head_and_all_spec_layers(
    monkeypatch, tmp_path, architecture,
):
    from vllm.model_executor.model_loader.weight_utils import filter_safetensors_files_by_weight_name
    from vllm.model_executor.models import hy_v3_mtp as mtp
    from vllm.platforms import current_platform

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")

    class Draft:
        config = SimpleNamespace(architectures=[architecture], num_hidden_layers=3,
                                 num_nextn_predict_layers=2, num_attention_heads=4,
                                 tie_word_embeddings=False)
        model = SimpleNamespace(mtp_start_layer_idx=3, num_mtp_layers=2)
        quant_config = None
        load_weights = mtp.HYV3MTP.load_weights
        _rewrite_spec_layer_name = mtp.HYV3MTP._rewrite_spec_layer_name
        _split_qkv_weight = mtp.HYV3MTP._split_qkv_weight

        def named_modules(self):
            return []

    _hy_bind(monkeypatch)(SimpleNamespace(
        HYV3MTP=Draft,
        get_spec_layer_idx_from_weight_name=mtp.get_spec_layer_idx_from_weight_name,
    ))
    draft = Draft()
    shards = (
        ("model.layers.0.mlp.gate.weight", "model.layers.2.self_attn.o_proj.weight"),
        ("model.layers.30.hnorm.weight", "model.layers.5.enorm.weight"),
        ("model.embed_tokens.weight",),
        ("lm_head.weight",),
        ("model.layers.3.enorm.weight",),
        ("model.layers.4.self_attn.o_proj.weight",),
        ("model.layers.1.mlp.gate.weight", "model.layers.4.hnorm.weight"),
        ("layers.3.hnorm.weight", "model.language_model.layers.4.enorm.weight"),
    )
    files = _write_shards(tmp_path, shards)
    accepted = []
    param = SimpleNamespace(weight_loader=lambda _, name: accepted.append(name))
    draft.named_parameters = lambda: [
        ("model.embed_tokens.weight", param),
        ("model.layers.3.shared_head.head.weight", param),
        ("model.layers.3.enorm.weight", param),
        ("model.layers.4.mtp_block.self_attn.o_proj.weight", param),
        ("model.layers.4.hnorm.weight", param),
        ("layers.3.hnorm.weight", param),
        ("model.language_model.layers.4.enorm.weight", param),
    ]
    names = [key for keys in shards for key in keys]
    draft.load_weights((key, key) for key in names)
    unused = draft.is_unused_checkpoint_weight
    assert accepted[:2] == ["model.embed_tokens.weight", "lm_head.weight"]
    assert accepted == [name for name in names if not unused(name)]
    assert filter_safetensors_files_by_weight_name(files, unused) == files[2:]
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert filter_safetensors_files_by_weight_name(files, unused) == files


@pytest.fixture
def hy_v3_draft(monkeypatch):
    import torch
    from vllm.model_executor.models import hy_v3_mtp as mtp
    from vllm.platforms import current_platform

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")
    cls = mtp.HYV3MTP
    original = getattr(cls, "is_unused_checkpoint_weight", None)
    if original is not None:
        assert original.__module__ in (mtp.__name__, checkpoint.__name__)
    try:
        _hy_bind(monkeypatch)(mtp)
        hook = cls.is_unused_checkpoint_weight
        if original is not None:
            assert hook is original
        else:
            assert hook.__module__ == checkpoint.__name__
        # Keep the real class and descriptor lookup without building the model.
        draft = cls.__new__(cls)
        torch.nn.Module.__init__(draft)
        draft.config = SimpleNamespace(num_hidden_layers=3, num_nextn_predict_layers=1)
        draft.model = SimpleNamespace(mtp_start_layer_idx=3, num_mtp_layers=1)
        yield draft
    finally:
        if original is None and "is_unused_checkpoint_weight" in vars(cls):
            del cls.is_unused_checkpoint_weight


@pytest.mark.parametrize("mode", ["lazy", "prefetch", "multithread"])
def test_hy_v3_default_loader_filters_before_reading(monkeypatch, tmp_path, hy_v3_draft, mode):
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader import default_loader, weight_utils

    shards = (
        ("model.layers.0.self_attn.o_proj.weight",),
        ("model.embed_tokens.weight",),
        ("lm_head.weight",),
        ("model.layers.2.mlp.gate.weight", "model.layers.3.enorm.weight"),
    )
    files = _write_shards(tmp_path, shards)
    config = SimpleNamespace(model=str(tmp_path), revision=None)
    threaded = mode == "multithread"
    loader = default_loader.DefaultModelLoader(LoadConfig(
        load_format="safetensors", use_tqdm_on_load=False,
        safetensors_load_strategy="lazy" if threaded else mode,
        model_loader_extra_config={"enable_multithread_load": True, "num_threads": 2}
        if threaded else {},
    ))
    monkeypatch.setattr(default_loader, "maybe_download_from_modelscope", lambda *a: None)
    # Record the prefetch boundary instead of spawning a background reader.
    prefetched = []
    monkeypatch.setattr(weight_utils, "_prefetch_all_checkpoints",
                        lambda paths, **kwargs: prefetched.extend(paths))
    iterator = ("multi_thread_safetensors_weights_iterator" if threaded
                else "safetensors_weights_iterator")
    with patch.object(default_loader, iterator, wraps=getattr(default_loader, iterator)) as read:
        names = sorted(key for key, _ in loader.get_all_weights(config, hy_v3_draft))
    read.assert_called_once()
    assert sorted(read.call_args.args[0]) == files[1:]
    assert prefetched == (files[1:] if mode == "prefetch" else [])
    # A mixed shard is read in full. HYV3MTP.load_weights discards its target key.
    assert names == sorted(key for keys in shards[1:] for key in keys)
