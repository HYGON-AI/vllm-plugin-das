# SPDX-License-Identifier: Apache-2.0
"""Exercise the admitted P8 and existing P16 NUMA paths without GPU access."""
import os
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "adapter_extension/src"))
from hcu_vllm_das.models.hy_v4_flash import p_local


def config(pcp, *, ep8=True):
    return NS(
        additional_config=dict(hyv4_flash_dynamic_indexpool=True,
            hy4_flash_pcp=True, hy4_flash_pcp_ep_ht=True,
            hy4_flash_megamoe=True, hyv4_flash_engram_ep8=ep8,
            hy4_flash_supernode16=(pcp == 16)),
        parallel_config=NS(enable_expert_parallel=True,
            prefill_context_parallel_size=pcp, data_parallel_size=1,
            tensor_parallel_size=1, pipeline_parallel_size=1,
            decode_context_parallel_size=1, numa_bind=False),
        kv_transfer_config=NS(kv_role="kv_producer"),
        speculative_config=None,
    )


def _torch(world):
    fake = ModuleType("torch")
    fake.version = NS(hip="6.0")
    fake.cuda = NS(is_initialized=lambda: True, current_device=lambda: 0)
    fake.distributed = NS(is_initialized=lambda: True,
                          get_world_size=lambda: world, get_rank=lambda: 0)
    return fake


def test_numa_admits_only_own_pcp_world():
    affinity = set(range(16))
    target = set(range(8))

    def get_affinity(_pid):
        return affinity.copy()

    def set_affinity(_pid, value):
        affinity.clear()
        affinity.update(value)

    for world in (8, 16):
        affinity.update(range(16))
        with patch.dict(os.environ, {"HY4_P_N1": "1",
                                    "HCU_HY4_FLASH_DYNAMIC_INDEXPOOL_EP8": "1"}), \
             patch.dict(sys.modules, {"torch": _torch(world)}), \
             patch.object(threading, "get_native_id", return_value=os.getpid()), \
             patch.object(p_local, "device_bdf", return_value="0000:00:00.0"), \
             patch.object(p_local, "select", return_value=(0, target)), \
             patch.object(os, "sched_getaffinity", side_effect=get_affinity), \
             patch.object(os, "sched_setaffinity", side_effect=set_affinity):
            p_local.bind(config(world))
            assert affinity == target
            affinity.update(range(16))
            for bad in (config(8, ep8=False), config(16 if world == 8 else 8)):
                if world == 16 and bad.parallel_config.prefill_context_parallel_size == 16:
                    continue
                try:
                    p_local.bind(bad)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("Unadmitted NUMA topology accepted")


if __name__ == "__main__":
    test_numa_admits_only_own_pcp_world()
    print("EP8_NUMA_GATE_CPU_PASS")
