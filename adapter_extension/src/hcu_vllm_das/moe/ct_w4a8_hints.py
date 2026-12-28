# SPDX-License-Identifier: Apache-2.0
"""Host-only scheduling hint for masked W4A8 experts."""
from functools import partial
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


def bind_masked_gemm(function):
    """Bind the local HIPC ABI once, independently of the batch-size heuristic."""
    if not callable(function):
        return function
    try:
        import deepgemm.configs.w4a8_masked_hipc as w4a8_masked_hipc
    except ModuleNotFoundError as exc:
        if exc.name not in ('deepgemm.configs', 'deepgemm.configs.w4a8_masked_hipc'):
            raise
        return function
    if not callable(getattr(w4a8_masked_hipc, 'select_w4a8_hipc_masked_config', None)):
        return function
    # Older wrappers select their own config and only accept five arguments.
    # Do not retry a dispatched kernel when it raises TypeError internally.
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        forward_config = False
    else:
        forward_config = any(
            p.kind == inspect.Parameter.VAR_KEYWORD or
            (p.name == 'config' and p.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY))
            for p in parameters
        )
    return partial(masked_gemm, function, forward_config=forward_config)


def masked_gemm(function, inputs, weights, output, counts, hint, *, forward_config=True):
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
    if config.get('MODE') in (1070, '1070'):
        weight = weight.view(experts, width, reduction // 2)
    if not forward_config:
        return function(inputs, (weight, scale), output, counts, hint)
    return function(inputs, (weight, scale), output, counts, hint, config=config)
