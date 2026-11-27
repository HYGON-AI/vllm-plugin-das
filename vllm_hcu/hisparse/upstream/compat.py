# SPDX-License-Identifier: Apache-2.0
"""Small compatibility primitives absent from the deployed Python/wheel."""
from enum import Enum
from dataclasses import dataclass
from vllm.v1.attention.backend import MultipleOf


@dataclass(frozen=True)
class ValueMultipleOf(MultipleOf):
    """Wheel-compatible constraint with stable equality across worker RPCs."""
    base: int

class StrEnum(str, Enum):
    def __str__(self):
        return self.value


from math import lcm


def supported_kernel_sizes(backend, spec, layer_names=None):
    """Bridge pre-PR no-argument and PR spec-aware backend methods."""
    import inspect
    method = getattr(backend, 'get_supported_kernel_block_sizes_for_layers', None)
    if layer_names is not None and method is not None:
        return method(spec, layer_names)
    method = backend.get_supported_kernel_block_sizes
    return method(spec) if inspect.signature(method).parameters else method()


def hisparse_host_pool_gib(transfer):
    from types import SimpleNamespace
    from vllm_hcu.hisparse.alignment import connector_extra
    from vllm_hcu.hisparse.compat import hisparse_host_pool_gib as validate
    return validate({'kv_connector_extra_config': connector_extra(SimpleNamespace(kv_transfer_config=transfer))})


def get_mamba_prefill_checkpoint_alignment(vllm_config) -> int | None:
    """LCM of the Mamba layers' prefill checkpoint alignments.

    None unless every Mamba layer declares one: the scheduler takes internal
    checkpoints only when every Mamba group can export them.
    """
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.config import get_layers_from_vllm_config
    alignment = 1
    for layer in get_layers_from_vllm_config(
        vllm_config,
        MambaBase,  # type: ignore[type-abstract]
    ).values():
        declare = getattr(layer, 'get_prefill_checkpoint_alignment', None)
        layer_alignment = declare() if declare is not None else None
        if layer_alignment is None:
            return None
        alignment = lcm(alignment, layer_alignment)
    return alignment

def max_decode_query_len(vllm_config: "VllmConfig") -> int:
    """Widest decode query under the active wheel's scheduling ABI.

    Prefer the wheel's verification-query contract. Older config objects
    without it retain the pinned upstream calculation below. The metadata
    split and hot-buffer sizing must both use the same query width.
    """
    # This wheel distinguishes verification queries from the extra KV slots
    # reserved by its drafter. DSpark N=7 verifies 8 queries, while reserving
    # another 6 slots; counting those slots as queries incorrectly requires
    # 14 * top_k hot rows and rejects the valid 16384-row buffer.
    uniform_query_len = getattr(vllm_config, "uniform_decode_query_len", None)
    if uniform_query_len is not None:
        return uniform_query_len
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is None or speculative_config.num_speculative_tokens is None:
        return 1
    # Account for additional drafting slots that some speculators append to the
    # query.
    return (
        1
        + speculative_config.num_speculative_tokens
        + speculative_config.max_num_new_slots_for_drafting
    )
