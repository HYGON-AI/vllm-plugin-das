# SPDX-License-Identifier: Apache-2.0
"""Read-only capacity estimates from the worker's actual hybrid cache specs."""
from copy import copy


def describe_cache_capacity(config, cache, prompt_tokens=8192, output_tokens=1024):
    prompt_tokens, output_tokens = int(prompt_tokens), int(output_tokens)
    if prompt_tokens <= 0 or output_tokens < 0:
        raise ValueError("Require positive prompt length and nonnegative output length")
    speculative = getattr(config, "speculative_config", None)
    lookahead = (int(speculative.num_speculative_tokens) + 1
                 if speculative is not None else 0)
    sequence_tokens = prompt_tokens + output_tokens
    effective_tokens = sequence_tokens + lookahead
    sized = copy(config)
    sized.model_config = copy(config.model_config)
    sized.model_config.max_model_len = effective_tokens
    groups = []
    for index, group in enumerate(cache.kv_cache_groups):
        spec = group.kv_cache_spec
        page_bytes = int(spec.page_size_bytes)
        if page_bytes <= 0:
            raise ValueError("Cache group must have a positive page size")
        # A recurrent state's block table can cover the full context while
        # only a few pages are live. Its own memory bound includes MTP and
        # prefill checkpoint state; table width would overcount this pool.
        memory_bytes = int(spec.max_memory_usage_bytes(sized))
        resident_blocks = (memory_bytes + page_bytes - 1) // page_bytes
        members = getattr(spec, "kv_cache_specs", {"group": spec}).values()
        groups.append({
            "index": index, "layers": len(group.layer_names),
            "spec_types": sorted({type(member).__name__ for member in members}),
            "host_resident": bool(group.host_resident),
            "page_bytes": page_bytes,
            "resident_blocks_per_request": resident_blocks,
            "block_table_entries_per_request": int(
                spec.max_num_blocks_per_req(sized, effective_tokens)),
        })
    device_blocks = sum(g["resident_blocks_per_request"] for g in groups
                        if not g["host_resident"])
    host_blocks = sum(g["resident_blocks_per_request"] for g in groups
                      if g["host_resident"])
    if device_blocks <= 0:
        raise ValueError("Expected at least one device cache group")
    gpu_limit = max(0, int(cache.num_blocks) - 1) // device_blocks
    host_limit = None
    if host_blocks:
        host_pool = getattr(cache, "hisparse_host_num_blocks", None)
        if host_pool is None:
            raise ValueError("Host cache groups require a measured host block pool")
        host_limit = max(0, int(host_pool) - 1) // host_blocks
    limits = [gpu_limit, int(config.scheduler_config.max_num_seqs)]
    if host_limit is not None:
        limits.append(host_limit)
    return {
        "prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
        "speculative_lookahead_tokens": lookahead,
        "effective_sequence_tokens": effective_tokens,
        "served_max_model_len": int(config.model_config.max_model_len),
        "sequence_fits_context": sequence_tokens <= config.model_config.max_model_len,
        "lookahead_fits_context": effective_tokens <= config.model_config.max_model_len,
        "num_gpu_blocks": int(cache.num_blocks),
        "device_blocks_per_request": device_blocks,
        "host_blocks_per_request": host_blocks,
        "gpu_pool_capacity_estimate": gpu_limit,
        "host_pool_capacity_estimate": host_limit,
        "scheduler_max_num_seqs": int(config.scheduler_config.max_num_seqs),
        "resident_capacity_estimate": min(limits),
        "groups": groups,
        "scope": "Conservative per-request cache bound with one null block; "
                 "validate running/waiting peaks and preemption in an actual batch. "
                 "This is not an observed concurrency result.",
    }
