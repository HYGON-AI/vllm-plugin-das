# SPDX-License-Identifier: Apache-2.0
"""Expose Core's optional vocab-parallel draft argmax on HCU Qwen4 MTP."""


def _get_top_tokens(self, hidden_states, spec_step_idx: int = 0):
    # Qwen4 uses the same lm_head and LogitsProcessor for every draft step.
    return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)


def install():
    from vllm.models.qwen4_exp.amd.mtp import Qwen4ExpMTP

    if not hasattr(Qwen4ExpMTP, "get_top_tokens"):
        Qwen4ExpMTP.get_top_tokens = _get_top_tokens
