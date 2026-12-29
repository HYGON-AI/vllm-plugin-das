# SPDX-License-Identifier: Apache-2.0
"""Shape and ownership checks shared by Flash prefill, decode and DFly."""


def positive(n):
    return type(n) is int and n > 0


def divides(width, parts):
    return positive(parts) and (width is None or (positive(width) and width % parts == 0))


def tp_layout(hf, tp):
    # Core validates projections and head layouts when constructing the layers.
    return divides(getattr(hf, "num_attention_heads", None), tp)


def gather_layout(hf, tp, peers):
    # Core partitions the routed FFN over TP x DP x PCP, attention over TP.
    return (tp_layout(hf, tp) and positive(peers)
            and divides(getattr(hf, "moe_intermediate_size", None), tp * peers))


def ep_layout(hf, tp, peers):
    # Each EP worker owns a whole, equally sized subset of routed experts.
    return (tp_layout(hf, tp) and positive(peers) and peers > 1
            and divides(getattr(hf, "n_routed_experts", None), tp * peers))


def draft_fits(steps, requests, capacity):
    # Verification includes the bonus token even when the draft samples its anchor.
    return (positive(steps) and steps <= 16 and positive(requests)
            and positive(capacity) and requests * (steps + 1) <= capacity)


def gather_requested(config):
    parallel = getattr(config, "parallel_config", None)
    model = getattr(config, "model_config", None)
    hf = getattr(model, "hf_text_config", None)
    tp = getattr(parallel, "tensor_parallel_size", None)
    dp = getattr(parallel, "data_parallel_size", None)
    return (
        getattr(hf, "model_type", None) == "hy_v4_flash"
        and positive(dp) and dp > 1 and gather_layout(hf, tp, dp)
        and getattr(parallel, "pipeline_parallel_size", 1) == 1
        and getattr(parallel, "prefill_context_parallel_size", 1) == 1
        and getattr(parallel, "decode_context_parallel_size", 1) == 1
        and getattr(parallel, "enable_expert_parallel", False) is False
        and getattr(parallel, "all2all_backend", None) == "allgather_reducescatter"
        and not getattr(hf, "flash_deepep_native1536", False)
        and not getattr(hf, "flash_deepep_ht", False)
    )
