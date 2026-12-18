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
