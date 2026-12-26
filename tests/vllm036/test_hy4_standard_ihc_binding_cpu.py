# SPDX-License-Identifier: Apache-2.0
"""Compose the iHC policy with admitted eager and Graph standard backbones."""
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.models.hy4_standard import attention, model
from vllm.models.hy_v4.amd import model as native_model


@pytest.mark.parametrize("eager,selected,expected", [
    (True, False, "native"), (True, True, "tuned"),
    (False, False, "native"), (False, True, "tuned"),
])
def test_standard_target_composes_ihc_policy(monkeypatch, eager, selected, expected):
    from hcu_vllm_das import hy4_ihc_launch as ihc
    from hcu_vllm_das.models.hy4_standard import pd_runtime
    if not eager:
        import torch
        import vllm.platforms
        monkeypatch.setattr(vllm.platforms, "current_platform", NS(device_name="hcu"))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_properties",
                            lambda device: NS(gcnArchName="gfx938"))

    cfg = NS(model_config=NS(enforce_eager=eager), lora_config=None,
             attention_config=NS(hisparse_config=None), speculative_config=NS(method="dfly"))
    calls = []
    monkeypatch.setattr(model, "check_stock_model_anchors", lambda: None)
    monkeypatch.setattr(model, "require_execution_mode", lambda cfg: None)
    monkeypatch.setattr(pd_runtime, "runtime_role", lambda cfg: None)
    monkeypatch.setattr(ihc, "selected", lambda cfg: selected)
    def native_init(self, **kw):
        choices = {model.HYV4StandardDecoderLayer: 'native',
                   model.HYV4StandardTunedDecoderLayer: 'tuned'}
        calls.append((choices[self.decoder_layer_cls], kw))
        self.dfly_enabled = kw['vllm_config'].speculative_config.method == 'dfly'

    monkeypatch.setattr(native_model.HYV4Model, "__init__", native_init)
    instance = model.HYV4StandardModel.__new__(model.HYV4StandardModel)
    model.HYV4StandardModel.__init__(instance, vllm_config=cfg, prefix="language_model")
    assert calls == [(expected, {"vllm_config": cfg, "prefix": "language_model"})]
    assert instance.dfly_enabled


def test_standard_tuned_decoder_keeps_attention_and_native_owners():
    from hcu_vllm_das import hy4_ihc_launch as ihc

    decoder = model.HYV4StandardTunedDecoderLayer
    assert decoder.__init__.__code__ is model._STOCK_DECODER_INIT.__code__
    assert decoder.attention_cls is attention.HYV4StandardAttention
    assert decoder.__init__.__globals__["HYV4HCLayer"] is ihc.TunedHCLayer
    assert decoder._forward_ihc is ihc.TunedDecoder._forward_ihc
    assert decoder.forward is native_model.HYV4DecoderLayer.forward
    assert model.HYV4StandardModel.tuned_decoder_layer_cls is decoder
    assert model._STOCK_DECODER_INIT.__globals__["HYV4HCLayer"] is ihc.hc.HYV4HCLayer
    model.check_stock_model_anchors()


def test_static_tuned_constructor_keeps_the_static_moe_owner():
    from hcu_vllm_das.models import hy4_static
    from hcu_vllm_das.models.hy4_standard import static

    decoder = static.HYV4StandardStaticModel.tuned_decoder_layer_cls
    assert decoder.__init__.__globals__["HYV4MoEFused"] is hy4_static.HcuHY4StaticMoE


def test_static_tuned_decoder_constructs_a_real_static_moe_leaf(monkeypatch):
    import torch
    from vllm.config import CompilationConfig, set_current_vllm_config
    from hcu_vllm_das.models import hy4_static
    from hcu_vllm_das.models.hy4_standard import static

    decoder = static.HYV4StandardStaticModel.tuned_decoder_layer_cls
    ordinary_moe = decoder.__init__.__globals__["HYV4MoEFused"]
    calls = []

    def leaf(label):
        def initialize(self, *args, **kwargs):
            torch.nn.Module.__init__(self)
            calls.append(label)
        return initialize

    monkeypatch.setattr(attention.HYV4StandardAttention, "__init__", leaf("attention"))
    monkeypatch.setattr(hy4_static.HcuHY4StaticMoE, "__init__", leaf("static-moe"))
    if ordinary_moe is not hy4_static.HcuHY4StaticMoE:
        monkeypatch.setattr(ordinary_moe, "__init__", leaf("ordinary-moe"))
    monkeypatch.setitem(decoder.__init__.__globals__, "HYV4HCLayer",
                        lambda *args, **kwargs: torch.nn.Identity())
    hf = NS(hidden_size=8, num_attention_heads=1, qk_nope_head_dim=2,
            qk_rope_head_dim=2, v_head_dim=2, q_lora_rank=2, kv_lora_rank=2,
            rms_norm_eps=1e-6, mlp_layer_types=["dense", "sparse"])
    cfg = NS(compilation_config=CompilationConfig(mode=0, custom_ops=["none"]))
    with set_current_vllm_config(cfg):
        layer = decoder(config=hf, vllm_config=cfg, prefix="model.layers.1")
    assert isinstance(layer.self_attn, attention.HYV4StandardAttention)
    assert isinstance(layer.mlp, hy4_static.HcuHY4StaticMoE)
    assert calls == ["attention", "static-moe"]
