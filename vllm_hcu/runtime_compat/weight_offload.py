# SPDX-License-Identifier: Apache-2.0
"""Weight offload policy shared by layer fusion and packed expert loaders."""


def weight_offloading_enabled(vllm_config) -> bool:
    config = getattr(vllm_config, "offload_config", None)
    return bool(
        getattr(getattr(config, "uva", None), "cpu_offload_gb", 0)
        or getattr(getattr(config, "prefetch", None), "offload_group_size", 0)
    )
