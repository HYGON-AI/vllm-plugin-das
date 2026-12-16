"""Keep host-dynamic HT communication outside breakable capture segments."""

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture


@eager_break_during_capture
def apply_ht_out(output, kernel, hidden_states, w1, w2, *args,
                 shared_output=None, **kwargs):
    result = kernel.apply(hidden_states, w1, w2, *args, **kwargs)
    if (not isinstance(result, torch.Tensor) or result.shape != output.shape
            or result.dtype != output.dtype or result.device != output.device):
        raise RuntimeError("V4 HT breakpoint requires a finalized shape-preserving tensor")
    output.copy_(result)
    if shared_output is not None:
        shared_result = kwargs["shared_experts"].output
        if (shared_result.shape != shared_output.shape
                or shared_result.dtype != shared_output.dtype
                or shared_result.device != shared_output.device):
            raise RuntimeError("V4 HT shared output differs from its static buffer")
        shared_output.copy_(shared_result)


def apply_ht_capture(kernel, hidden_states, w1, w2, *args, **kwargs):
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder

    shared_experts = kwargs.get("shared_experts")
    shared_input = kwargs.get("shared_experts_input")
    shared_output = None
    if shared_experts is not None and shared_experts._determine_shared_experts_order(
            shared_input) == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED:
        if shared_experts.enable_dbo:
            raise RuntimeError("V4 HT breakpoint does not support DBO shared outputs")
        if shared_experts._output[shared_experts._output_idx] is not None:
            raise RuntimeError("V4 HT breakpoint found an unconsumed shared output")
        shared_output = torch.empty_like(shared_input)
    output = torch.empty_like(hidden_states)
    apply_ht_out(output, kernel, hidden_states, w1, w2, *args,
                 shared_output=shared_output, **kwargs)
    if shared_output is not None:
        if shared_experts._output[shared_experts._output_idx] is not None:
            raise RuntimeError("V4 HT breakpoint did not consume the shared output")
        shared_experts._output[shared_experts._output_idx] = shared_output
    return output
