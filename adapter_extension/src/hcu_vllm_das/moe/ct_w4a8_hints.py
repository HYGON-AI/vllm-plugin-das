# SPDX-License-Identifier: Apache-2.0
"""Host-only scheduling hint for masked W4A8 experts."""
import inspect

_LAST_SELECTOR = (None, False)


def _selector_accepts_device(selector) -> bool:
    global _LAST_SELECTOR
    cached_fn, cached_accepts = _LAST_SELECTOR
    if selector is cached_fn:
        return cached_accepts
    try:
        device = inspect.signature(selector).parameters.get("device")
        accepts = device is not None and device.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    except (TypeError, ValueError):
        accepts = False
    _LAST_SELECTOR = (selector, accepts)
    return accepts


def expected_m(local_tokens: int, dispatchers: int, topk: int,
               global_experts: int, capacity: int) -> int:
    if (local_tokens < 0 or dispatchers <= 0 or topk <= 0
            or global_experts <= 0 or capacity <= 0):
        raise ValueError('Invalid low-latency MoE scheduling dimensions')
    # dyldu/vllm-plugin-das#8 uses a one-row margin, then rounds up to 16.
    average = local_tokens * dispatchers * topk // global_experts + 1
    rounded = ((average + 15) // 16) * 16
    return min(capacity, rounded)


def masked_gemm(function, inputs, weights, output, counts, hint):
    """Select the packed weight view required by the native masked GEMM."""
    from deepgemm.configs.w4a8_masked_hipc import select_w4a8_hipc_masked_config

    experts, _, reduction = inputs[0].shape
    width = output.shape[2]
    device = getattr(inputs[0], "device", None)
    if device is not None and _selector_accepts_device(select_w4a8_hipc_masked_config):
        config = select_w4a8_hipc_masked_config(
            hint, width, reduction, experts, device=device)
    else:
        config = select_w4a8_hipc_masked_config(hint, width, reduction, experts)
    weight, scale = weights
    if config.get('MODE') == 1070:
        weight = weight.view(experts, width, reduction // 2)
    return function(inputs, (weight, scale), output, counts, hint, config=config)
