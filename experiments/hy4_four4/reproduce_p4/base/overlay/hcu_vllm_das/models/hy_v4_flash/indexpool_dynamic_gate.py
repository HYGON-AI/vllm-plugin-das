# SPDX-License-Identifier: Apache-2.0
"""Topology admission for the Flash IndexPool runtime-scalar kernels.

This module deliberately has no device imports so the P8/P16 contracts can
be checked before a worker starts or allocates a GPU.
"""
import os


def dynamic_indexpool_topology(config, *, ep8_opt_in=False):
    opts = getattr(config, "additional_config", None) or {}
    if opts.get("hyv4_flash_dynamic_indexpool") is not True:
        return None
    p = config.parallel_config
    if (p.enable_expert_parallel is not True
            or (p.tensor_parallel_size, p.data_parallel_size,
                p.pipeline_parallel_size, p.decode_context_parallel_size)
            != (1, 1, 1, 1)
            or getattr(config.kv_transfer_config, "kv_role", None)
            != "kv_producer"):
        return None
    if (opts.get("hy4_flash_supernode16") is True
            and p.prefill_context_parallel_size == 16):
        return "pcp16"
    if ep4_producer(config):
        return "pcp4"
    if (ep8_opt_in and opts.get("hy4_flash_supernode16", False) is False
            and opts.get("hy4_flash_pcp") is True
            and opts.get("hy4_flash_pcp_ep_ht") is True
            and opts.get("hy4_flash_megamoe") is True
            and opts.get("hyv4_flash_engram_ep8") is True
            and opts.get("hyv4_flash_engram_ep16", False) is False
            and p.prefill_context_parallel_size == 8):
        return "pcp8"
    return None


def ep8_producer(config):
    """Narrow switch shared by P8-only adaptations of P16 fast paths."""
    return dynamic_indexpool_topology(
        config,
        ep8_opt_in=os.environ.get("HCU_HY4_FLASH_DYNAMIC_INDEXPOOL_EP8") == "1",
    ) == "pcp8"


def ep4_producer(config):
    """Explicit four-card Flash P admission, independent of EP8 and EP16."""
    opts = getattr(config, 'additional_config', None) or {}
    if (os.environ.get("HCU_HY4_FLASH_EXPERIMENTAL_EP4") != "1"
            or opts.get("hyv4_flash_engram_ep4") is not True):
        return False
    p = config.parallel_config
    return (all(opts.get(k) is True for k in (
                "hy4_flash_pcp", "hy4_flash_pcp_ep_ht", "hy4_flash_megamoe",
                "hyv4_flash_dynamic_indexpool"))
            and not any(opts.get(k) for k in (
                "hy4_flash_supernode16", "hyv4_flash_engram_ep8", "hyv4_flash_engram_ep16"))
            and p.enable_expert_parallel is True
            and (p.tensor_parallel_size, p.prefill_context_parallel_size,
                 p.data_parallel_size, p.pipeline_parallel_size,
                 p.decode_context_parallel_size) == (1, 4, 1, 1, 1)
            and getattr(config.kv_transfer_config, "kv_role", None) == "kv_producer")


def small_producer(config):
    return ep8_producer(config) or ep4_producer(config)
