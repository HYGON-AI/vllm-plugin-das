# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import torch

from hcu_vllm_das import qwen4_new_kernels as kernels
from hcu_vllm_das import qwen4_skinny_lm_head as skinny


def test_master_veto(monkeypatch):
    from hcu_vllm_das import qwen4_aiter_ops, qwen4_fast_metadata
    from hcu_vllm_das.attention import qwen4_qsa

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_PREPARE", "flash_attn")
    monkeypatch.setenv("VLLM_HCU_QWEN4_HC_TP1", "boltops")
    monkeypatch.setenv("VLLM_HCU_QWEN4_AITER_OPS", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", None)
    assert qwen4_aiter_ops.prebuilt.__wrapped__(
        torch.device("cuda"), "moe_op", "masked_moe_sum", "masked_moe_sum",
        "VLLM_HCU_MASKED_MOE_SUM_LIB",
    ) is None
    assert kernels._load_hc_combine_mix_tp1.__wrapped__() is None
    assert kernels._load_boltops_hc_combine_norm.__wrapped__() is None
    assert kernels._load_gdn_conv_ssm_mtp_decode.__wrapped__() is None
    assert qwen4_qsa._load_e5m2_fused_prepare.__wrapped__() is None
    assert skinny._load_skinny_lm_head_lib.__wrapped__() is None
    assert qwen4_fast_metadata._load_fast_metadata_lib.__wrapped__() is None


def test_gdn_aot_key_tracks_resolved_provider(monkeypatch):
    from vllm import envs
    from vllm.compilation.caching import aot_compile_hash_factors

    config = SimpleNamespace(compute_hash=lambda: "same-model")
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    monkeypatch.setattr(envs, "VLLM_USE_MEGA_AOT_ARTIFACT", False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setitem(sys.modules, "gdn_conv_ssm_mtp_decode", None)
    monkeypatch.setattr(kernels, "_load_gdn_conv_ssm_mtp_decode",
                        kernels._load_gdn_conv_ssm_mtp_decode.__wrapped__)
    monkeypatch.setattr(kernels, "_load_gdn_conv_ssm_mtp_nt", lambda: None)
    monkeypatch.setenv("VLLM_HCU_QWEN4_FUSED_GDN_DECODE", "0")
    assert kernels._resolve_gdn_decode() is None
    core = aot_compile_hash_factors(config)
    monkeypatch.setenv("VLLM_HCU_QWEN4_FUSED_GDN_DECODE", "1")
    assert kernels._resolve_gdn_decode() is None
    assert core == aot_compile_hash_factors(config)
    nt = SimpleNamespace(_hcu_nt=True)
    monkeypatch.setattr(kernels, "_load_gdn_conv_ssm_mtp_nt", lambda: nt)
    assert kernels._resolve_gdn_decode() is nt
    assert core != aot_compile_hash_factors(config)


def test_skinny_is_instance_scoped_and_rejects_empty_or_quantized(monkeypatch):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    class Processor:
        head_dtype = None
        soft_cap = None
        scale = 1.0

        def _apply_head(self, *args):
            return "core"

        get_top_tokens = _apply_head

    class Model:
        def __init__(self):
            self.logits_processor = Processor()

    for module, name, cls in (
        ("vllm.model_executor.layers.logits_processor", "LogitsProcessor", Processor),
        ("vllm.models.qwen4_exp.amd.model", "Qwen4ExpForCausalLM", Model),
        ("vllm.models.qwen4_exp.amd.mtp", "Qwen4ExpMTP", Model),
    ):
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**{name: cls}))
    monkeypatch.setenv("VLLM_HCU_SKINNY_LM_HEAD", "1")
    monkeypatch.setattr(skinny, "_load_skinny_lm_head_lib", lambda: (1, 2))
    monkeypatch.setattr(skinny, "_register_custom_ops", lambda *args: None)
    monkeypatch.setattr(skinny, "_install_dp2_draft_lockstep_hooks", lambda: None)
    monkeypatch.setattr(torch.ops.hcu_das_qwen4, "skinny_lm_head_gemm",
                        lambda *args: "hip", raising=False)
    monkeypatch.setattr(torch.ops.hcu_das_qwen4, "skinny_lm_head_argmax",
                        lambda *args: (None, "hip"), raising=False)
    skinny.install_skinny_lm_head()
    processor = Model().logits_processor
    head = SimpleNamespace(
        tp_size=1,
        shard_indices=SimpleNamespace(num_org_vocab_padding=0, org_vocab_start_index=0),
        weight=torch.empty((124160, 2048), dtype=torch.bfloat16, device="meta"),
        quant_method=object.__new__(UnquantizedEmbeddingMethod),
    )
    x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(4, 2048),
                        numel=lambda: 8192)

    def check(proc, expected):
        assert proc._apply_head(head, x, None) == expected
        assert proc.get_top_tokens(head, x, None) == expected

    check(Processor(), "core")
    check(processor, "hip")
    head.quant_method = object()
    check(processor, "core")
    head.quant_method = object.__new__(UnquantizedEmbeddingMethod)
    x.numel = lambda: 0
    check(processor, "core")
    assert skinny._select_gemm_variant(0, 248320) == 0
    assert skinny._select_argmax_cfg(0, 248320) == (0, 0)
