# SPDX-License-Identifier: Apache-2.0
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import patch_qwen35_qk as patch


def make_target():
    module = ModuleType(patch.TARGET_MODULE)

    class Rope:
        dtype = torch.bfloat16
        mrope_interleaved = True
        is_neox_style = True
        mrope_section = [11, 11, 10]
        rotary_dim = 64

    class Block:
        def __init__(self, **overrides):
            self.config = NS(model_type='qwen3_5_moe_text')
            self.rotary_emb = Rope()
            self.attn_output_gate = True
            self.use_fused_qk_norm_rope_gate = False
            self.num_heads, self.num_kv_heads = 16, 2
            self.q_size, self.kv_size, self.head_dim = 4096, 512, 256
            for name in ('q_norm', 'k_norm'):
                setattr(self, name, NS(variance_epsilon=1e-6,
                                      weight=torch.ones(256, dtype=torch.bfloat16)))
            self.__dict__.update(overrides)

        def _project_qkv_gate(self, qkv, positions):
            raise AssertionError('registration does not run attention')

    module.MRotaryEmbedding = Rope
    module.Qwen3NextAttention = Block
    return module


def test_disabled(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_QWEN35_QK", raising=False)
    assert not patch.apply(ModuleType(patch.TARGET_MODULE))


@pytest.mark.parametrize("arch,expected", [("gfx936:sramecc+", True),
                                           ("gfx938", False), ("", False)])
def test_arch_and_registration(monkeypatch, arch, expected):
    monkeypatch.setenv("VLLM_HCU_QWEN35_QK", "1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: NS(gcnArchName=arch))
    target = make_target()
    assert patch.apply(target)
    assert not patch.apply(target)
    block = target.Qwen3NextAttention
    assert block().use_fused_qk_norm_rope_gate is expected
    assert not block(num_kv_heads=4).use_fused_qk_norm_rope_gate
    assert block(use_fused_qk_norm_rope_gate=True).use_fused_qk_norm_rope_gate


@pytest.mark.parametrize("key,value", [
    ("config.model_type", "qwen3_next"), ("head_dim", 128), ("attn_output_gate", False),
    ("q_size", 2048), ("kv_size", 256), ("num_heads", 8), ("num_kv_heads", 1),
    ("rotary_emb.mrope_interleaved", False), ("rotary_emb.rotary_dim", 128),
    ("rotary_emb.is_neox_style", False), ("rotary_emb.mrope_section", [10, 11, 11]),
    ("rotary_emb.dtype", torch.float16), ("rotary_emb", None),
    ("k_norm.weight", torch.ones(256)), ("q_norm.weight", torch.ones(128, dtype=torch.bfloat16)),
    ("k_norm.variance_epsilon", 1e-5),
])
def test_contract_guard(key, value):
    module = make_target()
    block = module.Qwen3NextAttention()
    assert patch.eligible(block, module.MRotaryEmbedding)
    base, _, attr = key.rpartition('.')
    setattr(getattr(block, base) if base else block, attr, value)
    assert not patch.eligible(block, module.MRotaryEmbedding)
