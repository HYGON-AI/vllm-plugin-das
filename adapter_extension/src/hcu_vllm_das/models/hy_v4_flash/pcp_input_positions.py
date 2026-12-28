"""Prepare the actual PCP coordinates once inside the parent input path."""


def install_single_prepare(state, prepare):
    rope = state.rope_state
    if rope is None:
        return False
    original = rope.prepare_positions
    state._pcp_rope_batch = None

    def prepare_positions(*args, **kwargs):
        active = state._pcp_rope_batch
        if active is None:
            return original(*args, **kwargs)
        batch, requests = active
        return prepare(rope, batch, requests)

    rope.prepare_positions = prepare_positions
    state._single_pcp_rope = True
    return True


def install_text_axes(rope, model):
    """Text axes equal logical token positions; preserve media through fallback."""
    import torch
    from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
    from .vl_model import HYV4FlashVLForConditionalGeneration

    if rope is None or rope.num_dims != 3 or type(model) is not HYV4FlashVLForConditionalGeneration:
        return False
    flags = UvaBackedTensor(rope.max_num_reqs, dtype=torch.int32)
    original = rope.init_prefill_positions
    original_apply = rope.apply_staged_writes

    def init(req_idx, active_model, prefill_token_ids, mm_features):
        if (mm_features or type(active_model) is not HYV4FlashVLForConditionalGeneration
                or not 0 < len(prefill_token_ids) <= rope.max_model_len):
            flags.np[req_idx] = 0
            return original(req_idx, active_model, prefill_token_ids, mm_features)
        flags.np[req_idx] = 1
        rope.prefill_delta.np[req_idx] = 0

    def apply():
        original_apply()
        flags.copy_to_uva()

    rope.init_prefill_positions = init
    rope.apply_staged_writes = apply
    rope._hcu_flash_text_flags = flags
    return True
