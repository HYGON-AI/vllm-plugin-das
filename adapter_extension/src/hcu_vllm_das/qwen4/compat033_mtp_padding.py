# SPDX-License-Identifier: Apache-2.0
"""Initialize Qwen4 MTP rejection padding before native prefill preparation.

The 0.33 AR preparer keeps the target batch's padded query lengths, but
copies inputs and positions only for accepted rows. QSA updates its state
for the full metadata shape, including rejected tails. Seed those tails
with in-range target values; the native preparer still writes every valid
shifted input, bonus token, position, and sample index.
"""
from functools import wraps

_calls = 0


def audit():
    return {"qwen4_prefill_calls": _calls, "initialized_fields": ["input_ids", "positions"]}


def initialize_prefill_padding(input_buffers, input_batch):
    num_tokens = input_batch.num_tokens
    input_buffers.input_ids[:num_tokens].copy_(input_batch.input_ids[:num_tokens])
    input_buffers.positions[:num_tokens].copy_(input_batch.positions[:num_tokens])


def install():
    from packaging.version import Version
    import vllm

    if Version(vllm.__version__).release[:2] != (0, 33):
        return
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
        TargetDependentARSpeculator,
    )

    original = TargetDependentARSpeculator.propose
    if getattr(original, "_hcu_qwen4_initialized_padding", False):
        return

    @wraps(original)
    def propose(self, input_batch, *args, **kwargs):
        global _calls
        if type(self.model).__name__ == "Qwen4ExpMTP":
            initialize_prefill_padding(self.input_buffers, input_batch)
            _calls += 1
        return original(self, input_batch, *args, **kwargs)

    propose._hcu_qwen4_initialized_padding = True
    TargetDependentARSpeculator.propose = propose
