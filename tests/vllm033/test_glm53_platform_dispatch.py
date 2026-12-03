"""Production dispatch and Core checkpoint reload storage contracts; CPU only."""
from types import SimpleNamespace as NS
import pytest
import torch
from hcu_vllm_das import glm53_fp8_moe as owner

@pytest.mark.parametrize('family,quant', [('glm_moe_dsa',None),('deepseek_mtp',None),('glm_moe_dsa','other')])
def test_unadmitted_configs_use_core_platform_entry(monkeypatch,family,quant):
    import vllm.models.deepseek_v32 as core
    cfg=NS(model_config=NS(hf_config=NS(model_type=family),quantization=quant),
           speculative_config=NS(target_model_config=NS(hf_config=NS(model_type='deepseek_v32'))),
           kernel_config=NS(moe_backend='aiter'))
    calls=[]
    sentinel=object()
    def stock(**kw):
        calls.append(kw)
        return sentinel
    monkeypatch.setattr(core,'GlmMoeDsaForCausalLM',stock)
    monkeypatch.setattr(core,'DeepseekV32MTP',stock)
    for cls in (owner.Glm53ForCausalLM,owner.Glm53MTP):
        assert cls(vllm_config=cfg,prefix='original') is sentinel
    assert calls==[dict(vllm_config=cfg,prefix='original')]*2

def test_admitted_config_keeps_specialized_owner(monkeypatch):
    cfg=object()
    monkeypatch.setattr(owner,'local_config',lambda _:object())
    assert isinstance(owner.Glm53ForCausalLM.__new__(owner.Glm53ForCausalLM,vllm_config=cfg),owner.Glm53ForCausalLM)
    assert isinstance(owner.Glm53MTP.__new__(owner.Glm53MTP,vllm_config=cfg),owner.Glm53MTP)

