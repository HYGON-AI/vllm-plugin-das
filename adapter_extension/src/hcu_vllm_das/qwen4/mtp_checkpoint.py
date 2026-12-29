# SPDX-License-Identifier: Apache-2.0
"""Let Core skip target-only safetensors shards before materializing the draft."""

from hcu_adapter.infra import hcu_env


def install():
    from vllm.models.qwen4_exp.amd import mtp

    draft = mtp.Qwen4ExpMTP
    if hasattr(draft, "is_unused_checkpoint_weight") or not hcu_env.vllm_custom_ops_allowed():
        return
    remap = getattr(mtp, "_remap_mtp_weight_name", None)
    if not callable(remap):
        return

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        if not hcu_env.vllm_custom_ops_allowed():
            return False
        # Match Qwen4ExpMTP.load_weights before the mapper. Both of these
        # modules are shared with the target, including checkpoint aliases.
        mapped = remap(name)
        return mapped is None or mapped.startswith(("lm_head.", "model.embed_tokens."))

    draft.is_unused_checkpoint_weight = is_unused_checkpoint_weight
