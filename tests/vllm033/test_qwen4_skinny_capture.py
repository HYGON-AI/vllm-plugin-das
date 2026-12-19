# SPDX-License-Identifier: Apache-2.0
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.mark.parametrize("adaptive,local", [(True, False), (False, False), (False, True)])
def test_skinny_capture_preserves_core_sampling_policy(monkeypatch, adaptive, local):
    from hcu_vllm_das import qwen4_skinny_lm_head as skinny

    class Draft:
        use_local_argmax_reduction = local
        enable_adaptive_verification = adaptive
        speculative_config = SimpleNamespace(draft_sample_method="greedy")
        model = SimpleNamespace(get_top_tokens=lambda: None)

        def capture(self):
            return self.use_local_argmax_reduction

        _prefill = _generate_draft = capture

    module = ModuleType("vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator")
    module.TargetDependentARSpeculator = Draft
    monkeypatch.setitem(sys.modules, module.__name__, module)
    skinny._install_dp2_draft_lockstep_hooks()
    assert getattr(Draft.capture, "_hcu_dp2_lm_head", False)
    assert Draft().capture() is local


@pytest.mark.parametrize("case", [
    "eligible", "unbound", "tp2", "invariant", "no_local", "dp1",
    "no_split", "no_ipc", "quantized", "padding", "soft_cap",
])
def test_dp2_capture_only_initializes_eligible_heads(monkeypatch, case):
    import torch
    from hcu_vllm_das import qwen4_skinny_lm_head as skinny
    from vllm import envs
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    class Processor:
        soft_cap = 1.0 if case == "soft_cap" else None
        scale = 1.0
        head_dtype = None

    class Model:
        def __init__(self):
            self.logits_processor = Processor()
            self.lm_head = SimpleNamespace(
                tp_size=2 if case == "tp2" else 1,
                quant_method=(object() if case == "quantized"
                              else object.__new__(UnquantizedEmbeddingMethod)),
                weight=torch.empty((248320, 2048), device="meta", dtype=torch.bfloat16),
                shard_indices=SimpleNamespace(num_org_vocab_padding=int(case == "padding")),
            )

    class Draft:
        dp_size = 1 if case == "dp1" else 2
        use_local_argmax_reduction = case != "no_local"
        device = torch.device("cuda:0")

        def capture(self):
            return "captured"

        _prefill = _generate_draft = capture

    module = ModuleType("vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator")
    module.TargetDependentARSpeculator = Draft
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", case == "invariant")
    monkeypatch.setenv("VLLM_HCU_DP_VOCAB_SPLIT_LM_HEAD", "0" if case == "no_split" else "1")
    monkeypatch.setenv("VLLM_HCU_IPC_AGRS", "0" if case == "no_ipc" else "1")
    calls = []
    monkeypatch.setattr(skinny, "_init_dp2_lm_head_comm", calls.append)
    if case != "unbound":
        skinny._bind_qwen4_processor(Model, Processor, lambda self: None, lambda self: None)
    skinny._install_dp2_draft_lockstep_hooks()
    draft = Draft()
    draft.model = Model()
    assert draft.capture() == "captured"
    assert calls == ([draft.device] if case == "eligible" else [])
