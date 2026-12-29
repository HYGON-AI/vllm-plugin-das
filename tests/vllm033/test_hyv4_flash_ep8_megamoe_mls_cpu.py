# SPDX-License-Identifier: Apache-2.0
"""CPU admission checks for the paired192 g00880b MegaMoE provider."""
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "adapter_extension/src"))
from hcu_vllm_das.models.hy_v4_flash import megamoe_runtime as runtime


def config(pcp=8, *, ep8=True, role="kv_producer"):
    return NS(
        additional_config=dict(hy4_flash_pcp=True, hy4_flash_pcp_ep_ht=True,
                               hy4_flash_megamoe=True,
                               hyv4_flash_engram_ep8=ep8,
                               hy4_flash_supernode16=(pcp == 16)),
        parallel_config=NS(enable_expert_parallel=True, tensor_parallel_size=1,
                           prefill_context_parallel_size=pcp, data_parallel_size=1,
                           pipeline_parallel_size=1,
                           decode_context_parallel_size=1),
        kv_transfer_config=NS(kv_role=role),
    )


def _provider_modules(geometries):
    native = ModuleType("hcu_vllm_das.moe.dsv41_w4a8_megamoe")
    provider = NS(_C=NS(**{name: lambda *args: None for name in (
        "w4a8_mls_repack_weights", "w4a8_mls_prepare_and_preprocess",
        "w4a8_mls_layout_sizes", "w4a8_mls_launch")}))
    native.native_w4a8_provider = lambda: provider
    dg = ModuleType("deepgemm")
    mega = ModuleType("deepgemm.mega")
    mega.__path__ = []
    moe = ModuleType("deepgemm.mega.mega_moe")

    def enabled(*geometry):
        geometries.append(geometry)
        return True

    moe.w4a8_mls_enabled_for_config = enabled
    return provider, {
        native.__name__: native, dg.__name__: dg,
        mega.__name__: mega, moe.__name__: moe,
    }


def test_ep8_mls_and_existing_ep16_geometry():
    geometries = []
    provider, modules = _provider_modules(geometries)
    env = dict(DG_W4A8_MLS="1", W4A8_HANG_FIX="0",
               DG_MEGA_PEER_MEMORY="ipc", MEGAMOE_HCU_PEER_MEMORY="ipc")
    with patch.dict(os.environ, env, clear=True), patch.dict(sys.modules, modules), \
         patch("importlib.metadata.version", return_value=runtime.MLS_VERSION):
        assert runtime.validate_provider(config(), 2592) is provider
        assert geometries == [(512, 2592, 16, 1536, 1536, 8)]
        geometries.clear()
        os.environ["HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16"] = "1"
        assert runtime.validate_provider(config(16), 2592) is provider
        assert geometries == [(512, 4608, 16, 1536, 1536, 16)]


def test_ep8_mls_rejects_unopted_or_unsupported_topology():
    geometries = []
    _, modules = _provider_modules(geometries)
    env = dict(DG_W4A8_MLS="1", W4A8_HANG_FIX="0")
    bad = ((config(ep8=False), 2592), (config(role="kv_consumer"), 2592),
           (config(16), 2592), (config(), 0), (config(), 32769))
    with patch.dict(os.environ, env, clear=True), patch.dict(sys.modules, modules), \
         patch("importlib.metadata.version", return_value=runtime.MLS_VERSION):
        for cfg, capacity in bad:
            try:
                runtime.validate_provider(cfg, capacity)
            except RuntimeError:
                pass
            else:
                raise AssertionError("Unsupported EP8 MegaMoE configuration accepted")
        assert geometries == []
        os.environ["DG_W4A8_MLS"] = "0"
        try:
            runtime.validate_provider(config(), 2592)
        except RuntimeError:
            pass
        else:
            raise AssertionError("EP8 launched without the MLS workspace")


if __name__ == "__main__":
    test_ep8_mls_and_existing_ep16_geometry()
    test_ep8_mls_rejects_unopted_or_unsupported_topology()
    print("EP8_MEGAMOE_MLS_CPU_PASS")
