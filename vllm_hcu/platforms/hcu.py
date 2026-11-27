# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
import contextlib
import importlib
from functools import cache, lru_cache
from math import lcm
from types import ModuleType
from typing import TYPE_CHECKING

import torch
import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms.interface import DeviceCapability, Platform, PlatformEnum
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

from vllm_hcu import _ensure_platform_plugin_ready

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.selector import AttentionSelectorConfig

import vllm_hcu.platforms.envs as henvs 

logger = init_logger(__name__)

_HCU_FLASHMLA_BACKEND_PATH = (
    "vllm_hcu.v1.attention.backends.mla.flashmla.HcuFlashMLABackend"
)

_ensure_platform_plugin_ready()


def get_hcu_flash_attn_mode(vllm_config: "VllmConfig | None" = None) -> str:
    """Resolve the HCU flash-attention sub-mode from serialized config.

    A forward pass already has the worker's deserialised ``VllmConfig``.  Let
    callers provide it directly because Model Runner V2 does not necessarily
    install that object as vLLM's process-global current config.
    """

    try:
        from vllm.config import get_current_vllm_config_or_none
    except ImportError:
        # This module can be imported before vLLM finishes initializing its
        # config module.  Do not cache that temporary flagless default.
        return henvs.resolve_hcu_flash_attn_mode(None)

    from vllm_hcu.patch.config import get_hcu_config

    config = vllm_config
    if config is None:
        config = get_current_vllm_config_or_none()
    explicit_mode = (
        None if config is None else get_hcu_config(config).hcu_flash_attn_mode
    )
    # Do not cache the flagless default: VllmConfig may become available
    # after this early platform module is imported.
    return henvs.resolve_hcu_flash_attn_mode(explicit_mode)

@cache
def _load_hcu_management_api() -> ModuleType | None:
    """Load the optional device-management API without exposing vendor errors."""

    try:
        return importlib.import_module("amdsmi")
    except Exception:
        return None

try:
    import vllm._C  # noqa: F401
    import vllm._C_stable_libtorch  # noqa: F401  # Register UVA zero-copy ops
except ImportError as e:
    logger.warning("Failed to import from vllm._C with %r", e)


@lru_cache(maxsize=8)
def _rocm_device_count_stateless(cuda_visible_devices: str | None = None) -> int:
    """Get number of ROCm devices, caching based on the value of CUDA_VISIBLE_DEVICES
    at the time of call.

    This should be used instead of torch.accelerator.device_count() unless
    CUDA_VISIBLE_DEVICES has already been set to the desired value.

    # This can be removed and simply replaced with torch.cuda.get_device_count
    # after https://github.com/pytorch/pytorch/pull/122815 is released."""
    # Note: cuda_visible_devices is not used, but we keep it as an argument for
    # LRU Cache purposes.

    # Code below is based on
    # https://github.com/pytorch/pytorch/blob/
    # c1cd946818442aca8c7f812b16d187ce1586c3bc/
    # torch/cuda/__init__.py#L831C1-L831C17
    import torch.cuda

    if not torch.cuda._is_compiled():
        return 0
    # This requires a sufficiently modern version of Torch 2.4.0
    try:
        raw_count = (
            torch.cuda._device_count_amdsmi()
            if hasattr(torch.cuda, "_device_count_amdsmi")
            else -1
        )
        return (
            torch._C._cuda_getDeviceCount()
            if raw_count < 0
            else raw_count
        )
    except Exception:
        raise RuntimeError("HCU device discovery failed.") from None

@cache
def flash_attn_triton_available() -> bool:
    try:
        from importlib.util import find_spec

        if find_spec("flash_attn") is None:
            return False

        return True
    except ImportError:
        return False


@cache
def _get_gcn_arch_name() -> str:
    # Platform discovery also runs in CPU-only lint and contract jobs.  Do not
    # initialize the HIP runtime when no accelerator is available.
    if not torch.cuda.is_available():
        return ""
    try:
        GPU_ARCH = torch.cuda.get_device_properties("cuda").gcnArchName
    except (AssertionError, RuntimeError):
        # vLLM's ROCm platform bootstrap can make ``is_available`` report true
        # on a build host that has the driver stack but no usable device.
        return ""
    return GPU_ARCH.split(":")[0]


_ON_GFX93X = any(arch in _get_gcn_arch_name() for arch in ["gfx936", "gfx938"])
_ON_GFX938 = "gfx938" in _get_gcn_arch_name()


def on_gfx93x() -> bool:
    return _ON_GFX93X

def on_gfx938() -> bool:
    return _ON_GFX938

@cache
def _get_backend_priorities(
    use_mla: bool,
    use_sparse: bool,
    prefer_triton_mla: bool = False,
) -> list[AttentionBackendEnum]:
    """Get HCU backend priorities; validation filters unavailable kernels."""
    if use_sparse:
        return [
            AttentionBackendEnum.FLASHMLA_SPARSE,
            AttentionBackendEnum.ROCM_AITER_MLA_SPARSE,
        ]

    if use_mla:
        if prefer_triton_mla:
            return [
                AttentionBackendEnum.TRITON_MLA,
                AttentionBackendEnum.FLASHMLA,
            ]
        return [
            AttentionBackendEnum.FLASHMLA,
            AttentionBackendEnum.TRITON_MLA,
        ]
    return [
        AttentionBackendEnum.FLASH_ATTN,
        AttentionBackendEnum.TRITON_ATTN,
    ]


def register_attention_backends() -> None:
    # Install HCU defaults without replacing user or third-party overrides.
    # QSA is model-local and dispatches triton/cutlass/boltops in its own
    # adapter; it intentionally does not become a global enum backend here.
    backends = (
        (
            AttentionBackendEnum.TRITON_ATTN,
            "vllm_hcu.v1.attention.backends.triton_attn."
            "HcuTritonAttentionBackend",
        ),
        (
            AttentionBackendEnum.FLASH_ATTN,
            "vllm_hcu.v1.attention.backends.flash_attn."
            "HcuFlashAttentionBackend",
        ),
        (
            AttentionBackendEnum.FLASHMLA_SPARSE,
            "vllm_hcu.v1.attention.backends.mla.flashmla_sparse."
            "HcuFlashMLASparseBackend",
        ),
        (
            AttentionBackendEnum.FLASHMLA,
            "vllm_hcu.v1.attention.backends.mla.flashmla."
            "HcuFlashMLABackend",
        ),
        (
            AttentionBackendEnum.TRITON_MLA,
            "vllm_hcu.v1.attention.backends.mla.triton_mla."
            "HcuTritonMLABackend",
        ),
    )
    for backend, class_path in backends:
        if not backend.is_overridden():
            register_backend(backend, class_path=class_path)


def _use_triton_mla_master_fallback(
    attn_selector_config: "AttentionSelectorConfig",
) -> bool:
    """Select Triton for managed dense MLA when custom ops are disabled."""

    return (
        attn_selector_config.use_mla
        and not attn_selector_config.use_sparse
        and not henvs.optional_custom_op_enabled()
        # A third-party override is not an HCU-managed custom operator.
        and AttentionBackendEnum.FLASHMLA.get_path()
        == _HCU_FLASHMLA_BACKEND_PATH
    )


def _dense_sparse_only_kv_hint(
    attn_selector_config: "AttentionSelectorConfig",
) -> str:
    """Point dense-MLA requests for the sparse-only KV record at the fix."""

    if (
        attn_selector_config.use_mla
        and not attn_selector_config.use_sparse
        and attn_selector_config.kv_cache_dtype == "fp8_ds_mla"
    ):
        return (
            " fp8_ds_mla is a sparse-MLA-only KV record; a dense MLA layer "
            "(e.g. a Kimi-K3/K3.1 DSpark draft) needs a dense KV dtype -- see "
            "VLLM_HCU_K3_DSPARK_DRAFT_KV_DTYPE."
        )
    return ""


class HCUPlatform(Platform):
    #这个地方会管理custom_ops
    _enum = PlatformEnum.ROCM
    device_name: str = "hip"
    device_type: str = "cuda"
    dispatch_key: str = "CUDA"
    ray_device_key: str = "GPU"
    dist_backend: str = "nccl"
    device_control_env_var: str = "CUDA_VISIBLE_DEVICES"
    ray_noset_device_env_vars: list[str] = [
        "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES",
    ]

    supported_quantization: list[str] = [
        "awq",
        "awq_marlin",  # will be overwritten with awq
        "gptq",
        "gptq_marlin",  # will be overwritten with gptq
        "auto_gptq",  # current vLLM resolves compatible GPTQ checkpoints here
        "fp8",
        "deepseek_v4_fp8",
        "compressed-tensors",
        "fbgemm_fp8",
        "gguf",
        "quark",
        # "mxfp4",
        "mxfp8",
        "torchao",
        # "bitsandbytes",
        "modelopt",
        # "modelopt_fp4",
        "modelopt_mxfp8",
        "modelopt_mixed",
        "fp8_per_tensor",
        "fp8_per_block",
        "online",
        # "gpt_oss_mxfp4",
        "slimquant_w4a8",
        "slimquant_w4a8_marlin", 
        "slimquant_compressed_tensors_marlin",
    ]
    
    @classmethod
    def import_kernels(cls) -> None:
        """Import ROCm-specific kernels."""
        super().import_kernels()


        # Import ROCm-specific extension
        with contextlib.suppress(ImportError):
            import vllm._rocm_C  # noqa: F401

    @classmethod
    def check_runner_kv_caches_multi_layer(cls) -> None:
        """Allow the v0.28 runner to bind multiple caches per layer index."""
        pass

    @classmethod
    def get_valid_backends(
        cls,
        device_capability: DeviceCapability,
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> tuple[
        list[tuple["AttentionBackendEnum", int]],
        dict["AttentionBackendEnum", list[str]],
    ]:
        valid_backends_priorities = []
        invalid_reasons = {}
        
        register_attention_backends()
        
        prefer_triton_mla = _use_triton_mla_master_fallback(
            attn_selector_config
        )
        if prefer_triton_mla:
            logger.warning_once(
                "VLLM_HCU_USE_CUSTOM_OPS=0: defaulting managed dense MLA "
                "to the vLLM Triton MLA backend."
            )
        backend_priorities = _get_backend_priorities(
            attn_selector_config.use_mla,
            attn_selector_config.use_sparse,
            prefer_triton_mla,
        )
        for priority, backend in enumerate(backend_priorities):
            try:
                backend_class = backend.get_class()
                invalid_reasons_i = backend_class.validate_configuration(
                    device_capability=device_capability,
                    **attn_selector_config._asdict(),
                )
            except ImportError:
                invalid_reasons_i = ["ImportError"]
            if invalid_reasons_i:
                invalid_reasons[backend] = invalid_reasons_i
            else:
                valid_backends_priorities.append((backend, priority))

        return valid_backends_priorities, invalid_reasons

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        device_capability = cls.get_device_capability()
        assert device_capability is not None

        attn_selector_config = attn_selector_config._replace(block_size=None)
        register_attention_backends()

        if (
            selected_backend == AttentionBackendEnum.FLASHMLA
            and _use_triton_mla_master_fallback(attn_selector_config)
        ):
            logger.warning_once(
                "VLLM_HCU_USE_CUSTOM_OPS=0: replacing the managed HCU "
                "FLASHMLA backend with vLLM Triton MLA."
            )
            selected_backend = AttentionBackendEnum.TRITON_MLA

        # First try checking just the selected backend, if there is one.
        if selected_backend is not None:
            try:
                backend_class = selected_backend.get_class()
                invalid_reasons = backend_class.validate_configuration(
                    device_capability=device_capability,
                    **attn_selector_config._asdict(),
                )
            except ImportError:
                invalid_reasons = ["ImportError"]
            if invalid_reasons:
                raise ValueError(
                    f"Selected backend {selected_backend} is not valid for "
                    f"this configuration. Reason: {invalid_reasons}"
                )
            else:
                logger.info("Using %s backend.", selected_backend)
                return selected_backend.get_path()

        # No selected backend or the selected backend is invalid,
        # so we try finding a valid backend.
        valid_backends_priorities, invalid_reasons = cls.get_valid_backends(
            device_capability=device_capability,
            attn_selector_config=attn_selector_config,
            num_heads=num_heads,
        )
        reasons_str = (
            "{"
            + ", ".join(
                f"{backend.name}: [{', '.join(reasons)}]"
                for backend, reasons in invalid_reasons.items()
            )
            + "}"
        )
        config_str = attn_selector_config.__repr__()
        logger.debug_once(
            f"Some attention backends are not valid for {cls.device_name} with "
            f"{config_str}. Reasons: {reasons_str}."
        )
        if len(valid_backends_priorities) == 0:
            raise ValueError(
                f"No valid attention backend found for {cls.device_name} "
                f"with {config_str}. Reasons: {reasons_str}."
                + _dense_sparse_only_kv_hint(attn_selector_config)
            )

        # We have found some valid backends. Select the one with the
        # highest priority.
        sorted_indices = sorted(
            range(len(valid_backends_priorities)),
            key=lambda i: valid_backends_priorities[i][1],
        )
        selected_index = sorted_indices[0]
        selected_backend = valid_backends_priorities[selected_index][0]
        valid_str = (
            "[" + ", ".join(f"'{b[0].name}'" for b in valid_backends_priorities) + "]"
        )
        if invalid_reasons:
            rejected_str = ", ".join(b.name for b in invalid_reasons)
            logger.info(
                "Found incompatible backend(s) [%s] with %s. "
                "Overriding with %s out of potential backends: %s.",
                rejected_str,
                attn_selector_config.attn_type,
                selected_backend.name,
                valid_str,
            )
        else:
            logger.info_once(
                "Using %s backend out of potential backends: %s.",
                selected_backend.name,
                valid_str,
            )

        return selected_backend.get_path()

    @classmethod
    def get_supported_vit_attn_backends(cls) -> list["AttentionBackendEnum"]:
        return [
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.ROCM_AITER_FA,
            AttentionBackendEnum.TRITON_ATTN,
            AttentionBackendEnum.TORCH_SDPA,
        ]

    @classmethod
    def get_vit_attn_backend(
        cls,
        head_size: int,
        dtype: torch.dtype,
        backend: "AttentionBackendEnum | None" = None,
    ) -> "AttentionBackendEnum":
        if backend is not None:
            assert backend in cls.get_supported_vit_attn_backends(), (
                f"Backend {backend} is not supported for vit attention. "
                f"Supported backends are: {cls.get_supported_vit_attn_backends()}"
            )
            logger.info_once(f"Using backend {backend} for vit attention")
            return backend

        if ( flash_attn_triton_available()
            and (dtype == torch.float16 or dtype == torch.bfloat16)
        ):
            logger.info_once("Using Flash Attention backend for ViT model.")
            return AttentionBackendEnum.FLASH_ATTN


        logger.info_once("Using Torch SDPA backend for ViT model.")
        return AttentionBackendEnum.TORCH_SDPA
    
    @classmethod
    def get_default_ir_op_priority(
        cls, vllm_config: "VllmConfig"
    ) -> "IrOpPriorityConfig":
        from vllm.config.kernel import IrOpPriorityConfig

        model_config = getattr(vllm_config, "model_config", None)
        hf_config = getattr(model_config, "hf_config", None)
        if getattr(hf_config, "model_type", None) not in ("kimi_k3", "kimi_linear", "kimi_k31"):
            return super().get_default_ir_op_priority(vllm_config)

        # HCU Kimi runs may request torch.compile but fall back at runtime.
        # Prefer the same ROCm C kernels used by the source path rather than
        # selecting native decomposition solely from the requested mode.
        default = ["vllm_c", "native"]
        return IrOpPriorityConfig.with_default(
            default, rms_norm=default, fused_add_rms_norm=default
        )

    @classmethod
    def use_custom_allreduce(cls) -> bool:
        # We only enable custom allreduce for MI300 series
        # return any(gfx in _GCN_ARCH for gfx in ["gfx94", "gfx95"])
        return True

    @classmethod
    def get_hisparse_backend_cls(cls) -> str | None:
        """Qualname of the HiSparse device backend for this platform.

        Upstream vLLM asks the current platform for this hook when the
        ``HiSparseConnector`` is configured.  The backend lives in
        :mod:`vllm_hcu.hisparse.backend`; it is only offered when the wheel
        carries the upstream HiSparse core pieces the connector needs
        (``HiSparseHotManager`` / ``HiSparseMLAIndexGroup``).  On wheels
        without them we return ``None`` so vLLM reports "platform does not
        support HiSparse" instead of failing deep inside the connector.
        """
        from vllm_hcu.hisparse import compat

        if (
            compat.hi_sparse_hot_manager_cls() is None
            or compat.hi_sparse_mla_index_group_cls() is None
        ):
            return None
        return "vllm_hcu.hisparse.backend.HCUHiSparseBackend"

    
    @classmethod
    def device_count(cls) -> int:
        return _rocm_device_count_stateless(envs.CUDA_VISIBLE_DEVICES)
    
    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        torch.cuda.manual_seed_all(seed)

    @classmethod
    def is_fully_connected(cls, physical_device_ids: list[int]) -> bool:
        """Check whether all selected devices have a direct high-speed link."""

        api = _load_hcu_management_api()
        if api is None:
            logger.warning_once(
                "HCU management dependency is unavailable; "
                "custom all-reduce will be disabled."
            )
            return False

        initialized = False
        try:
            api.amdsmi_init()
            initialized = True
            all_handles = api.amdsmi_get_processor_handles()
            handles = [all_handles[index] for index in physical_device_ids]
            for index, handle in enumerate(handles):
                for peer_handle in handles[index + 1 :]:
                    link = api.amdsmi_topo_get_link_type(
                        handle,
                        peer_handle,
                    )
                    # Value 2 is the management API's direct high-speed-link type.
                    if link["hops"] != 1 or link["type"] != 2:
                        return False
            return True
        except Exception:
            logger.warning_once(
                "HCU topology detection failed; "
                "custom all-reduce will be disabled."
            )
            return False
        finally:
            if initialized:
                try:
                    api.amdsmi_shut_down()
                except Exception:
                    logger.warning_once("HCU management cleanup failed.")


    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return torch.cuda.get_device_name(device_id)
    
    @classmethod
    def set_device(cls, device: torch.device) -> None:
        """
        Set the device for the current platform.
        """
        torch.cuda.set_device(device)

    @classmethod
    @lru_cache(maxsize=8)
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability | None:
        major, minor = torch.cuda.get_device_capability(device_id)
        return DeviceCapability(major=major, minor=minor)


    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        device_props = torch.cuda.get_device_properties(device_id)
        return device_props.total_memory

    @classmethod
    def pre_register_and_update(cls, parser=None) -> None:
        """Register HCU config adapters through vLLM's public platform hook."""
        from vllm_hcu.patch.import_coordinator import IMPORT_COORDINATOR
        from vllm_hcu.patch.platform.core_fix.patch_hcu_config import (
            pre_register_and_update,
        )

        IMPORT_COORDINATOR.drain_ready_callbacks()
        # Kimi-K3.1: resolve AutoConfig to the built-in KimiK3Config
        # subclass before ModelConfig loads the checkpoint config.
        from vllm_hcu.models.kimi_k31_config import (
            register_kimi_k31_config,
        )

        register_kimi_k31_config()
        pre_register_and_update(parser)

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config: "VllmConfig") -> None:
        # ``vllm._aiter_ops`` performs import-time custom-op registration.
        # Arm its exact HCU replacement before either implementation can load.
        from vllm_hcu.patch.import_coordinator import IMPORT_COORDINATOR
        from vllm_hcu.patch.worker import prepare_worker_patches

        IMPORT_COORDINATOR.drain_ready_callbacks()
        prepare_worker_patches()
        from vllm._aiter_ops import rocm_aiter_ops

        compilation_config = vllm_config.compilation_config
        use_aiter_fused_moe = rocm_aiter_ops.is_fused_moe_enabled()
        use_aiter_fp8_linear = rocm_aiter_ops.is_linear_fp8_enabled()
        use_aiter_fused_se = rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()

        if use_aiter_fp8_linear and "-quant_fp8" not in compilation_config.custom_ops:
            compilation_config.custom_ops.append("+quant_fp8")

        if use_aiter_fused_se and "-grouped_topk" in compilation_config.custom_ops:
            logger.warning_once(
                "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS is enabled, which "
                "requires the 'grouped_topk' custom op. Overriding the "
                "user-provided '-grouped_topk'."
            )
            compilation_config.custom_ops.remove("-grouped_topk")
        # Ensure grouped_topk is always enabled when using AITER if
        # its not disabled by user
        if (
            use_aiter_fused_moe
            and "+grouped_topk" not in compilation_config.custom_ops
            and "-grouped_topk" not in compilation_config.custom_ops
        ):
            compilation_config.custom_ops.append("+grouped_topk")

        compilation_config.custom_ops.append("+sparse_attn_indexer")
        

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        # Kimi-K3.1: normalize the sparse KV layout before any runner
        # snapshot or KV-cache group is built; also covers PP stages
        # whose ranks construct no local DSA layer. The per-layer
        # in-constructor normalize stays as belt and suspenders.
        if (
            getattr(vllm_config.model_config.hf_config,
                    "model_type", None) == "kimi_k31"
            and getattr(vllm_config.cache_config, "cache_dtype", None)
            == "fp8_e4m3"
        ):
            vllm_config.cache_config.cache_dtype = "fp8_ds_mla"
            logger.info_once(
                "Kimi-K3.1: KV cache dtype normalized to fp8_ds_mla"
            )
        # Kimi-K3.1: the W4A8 checkpoint expresses FP keep-outs through the
        # HF ``modules_to_not_convert`` keyword while SlimQuant honors only
        # ``ignore``, and it stores the MLA A-projection / MLP gate-up tensors
        # UNfused while the stock model builds fused modules. Synthesize both
        # knobs onto the quant config once per engine config so the auto
        # weight loader expands checkpoint names and keeps the right layers
        # in floating point.
        if (
            getattr(vllm_config.model_config.hf_config,
                    "model_type", None) == "kimi_k31"
            and getattr(vllm_config.model_config, "quant_config", None)
            is not None
            and getattr(vllm_config.model_config.quant_config,
                        "get_name", lambda: "")() == "slimquant_w4a8"
        ):
            _qcfg = vllm_config.model_config.quant_config
            if not getattr(_qcfg, "ignore", None):
                _keep_fp = list(
                    (getattr(
                        vllm_config.model_config.hf_config,
                        "quantization_config",
                        None,
                    ) or {}).get("modules_to_not_convert") or []
                )
                if _keep_fp:
                    _qcfg.ignore = [
                        _e if "*" in _e else f"*{_e}" for _e in _keep_fp
                    ]
                    logger.info_once(
                        "Kimi-K3.1: synthesized %d SlimQuant ignore entries"
                        " from modules_to_not_convert" % len(_qcfg.ignore)
                    )
            _mapping = getattr(_qcfg, "packed_modules_mapping", None) or {}
            if "fused_qkv_a_proj" not in _mapping:
                _qcfg.packed_modules_mapping = {
                    **_mapping,
                    "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
                    "gate_up_proj": ["gate_proj", "up_proj"],
                }
                logger.info_once(
                    "Kimi-K3.1: added fused-module name mappings for "
                    "weight loading"
                )

        from vllm.config.compilation import CUDAGraphMode
        from vllm_hcu.patch.import_coordinator import IMPORT_COORDINATOR
        from vllm_hcu.patch.platform.core_fix.patch_vllm_config import (
            validate_and_update_hcu_config,
        )

        IMPORT_COORDINATOR.drain_ready_callbacks()
        feature_config = validate_and_update_hcu_config(vllm_config)

        # Use vLLM's public qualified-class configuration hook for the HCU
        # executor. Scheduling remains fully owned by upstream vLLM.
        from vllm_hcu.patch.platform.framework_opt.patch_multiproc_executor import (
            select_hcu_multiproc_executor,
        )

        select_hcu_multiproc_executor(vllm_config)

        cache_config = vllm_config.cache_config
        compilation_config = vllm_config.compilation_config
        parallel_config = vllm_config.parallel_config
        attention_config = vllm_config.attention_config
        if (
            cache_config is not None
            and getattr(attention_config, "backend", None)
            == AttentionBackendEnum.FLASHMLA_SPARSE
            and cache_config.cache_dtype == "fp8_e4m3"
        ):
            # The public E4M3 option maps to sparse FlashMLA's packed
            # DeepSeek-MLA representation (quantized NoPE values, per-group
            # scales, and BF16 RoPE).  Backend selection validates the
            # physical format name, so normalize before any attention layer
            # asks the platform for its backend.
            cache_config.cache_dtype = "fp8_ds_mla"
            logger.info_once(
                "Using fp8_ds_mla as the internal FLASHMLA_SPARSE layout "
                "for --kv-cache-dtype fp8_e4m3."
            )
        # if cache_config and cache_config.block_size is None:
        #     cache_config.block_size = 64
        if compilation_config.cudagraph_mode.has_full_cudagraphs():
            # decode context parallel does not support full cudagraphs
            if parallel_config.decode_context_parallel_size > 1:
                logger.warning_once(
                    "Decode context parallel (DCP) is enabled, which is "
                    "incompatible with full CUDA graphs. "
                    "Overriding cudagraph_mode to PIECEWISE."
                )
                compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
            # prefill context parallel do not support full cudagraphs
            elif parallel_config.prefill_context_parallel_size > 1:
                logger.warning_once(
                    "Prefill context parallel (PCP) is enabled, which is "
                    "incompatible with full CUDA graphs. "
                    "Overriding cudagraph_mode to PIECEWISE."
                )
                compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE

        # PCP/DCP normalization above runs after CompilationConfig's splitting
        # callback. Reapply the same bound DeepEP-auto policy so PIECEWISE
        # cannot reintroduce HT capture or route mixed/prefill FULL graphs to
        # the capacity-limited LL delegate.
        from vllm_hcu.patch.platform.core_fix.patch_compilation_config import (
            normalize_bound_deepep_auto_cudagraph_mode,
        )

        normalize_bound_deepep_auto_cudagraph_mode(vllm_config)

        if cache_config and not cache_config.user_specified_block_size:
            backend = vllm_config.attention_config.backend
            if (
                envs.VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION and envs.VLLM_ROCM_USE_AITER
                # NOTE: This block has been deprecated
                # or get_env_variable_attn_backend()
                # == AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN
                # TODO: monitor https://github.com/vllm-project/vllm/pull/30396
                # to see how we can transition to the new way of selecting
                # attention backends
            ):
                cache_config.block_size = 64
                logger.warning(
                    "[ROCM_AITER_UNIFIED_ATTN]: Setting kv cache block size to 64."
                )
            elif (
                henvs.VLLM_HCU_USE_FLASHMLA
                or backend
                in (
                    AttentionBackendEnum.FLASHMLA,
                    AttentionBackendEnum.FLASHMLA_SPARSE,
                )
            ):
                cache_config.block_size = 64
                logger.warning(
                    "[HCU FLASHMLA]: Setting kv cache block size to 64."
                )
            elif backend == AttentionBackendEnum.TRITON_ATTN:
                cache_config.block_size = 16
            elif backend == AttentionBackendEnum.FLASH_ATTN or (
                backend is None and flash_attn_triton_available()
            ):
                mode = henvs.resolve_hcu_flash_attn_mode(
                    feature_config.hcu_flash_attn_mode
                )
                if mode == "varlen":
                    cache_config.block_size = 64
                    logger.warning(
                        "[HCU FLASH_ATTN:varlen]: Setting kv cache block size to 64."
                    )
                elif (
                    henvs.VLLM_HCU_FLASH_ATTN_BLOCK_ALIGNMENT_SIZE is not None
                    and henvs.VLLM_HCU_USE_CUSTOM_OPS
                ):
                    block_size = henvs.VLLM_HCU_FLASH_ATTN_BLOCK_ALIGNMENT_SIZE
                    if block_size <= 0 or block_size % 16 != 0:
                        raise ValueError(
                            "VLLM_HCU_FLASH_ATTN_BLOCK_ALIGNMENT_SIZE must be "
                            f"a positive multiple of 16, got {block_size}."
                        )
                    cache_config.block_size = block_size
                    logger.warning(
                        "[HCU FLASH_ATTN:%s]: Setting kv cache block size to %d "
                        "(VLLM_HCU_FLASH_ATTN_BLOCK_ALIGNMENT_SIZE).",
                        mode,
                        cache_config.block_size,
                    )
                elif mode == "cutlass":
                    cache_config.block_size = 64
                    logger.warning(
                        "[HCU FLASH_ATTN:cutlass]: Setting kv cache block size to 64."
                    )
                else:
                    cache_config.block_size = 128
                    logger.warning(
                        "[HCU FLASH_ATTN:classic]: Setting kv cache block size to 128."
                    )
            else:
                cache_config.block_size = 16

        if parallel_config.worker_cls == "auto":
            # parallel_config.worker_cls = "vllm.v1.worker.gpu_worker.Worker"
            parallel_config.worker_cls = "vllm_hcu.v1.worker.HcuGPUWorker"
            

    @classmethod
    def _align_hybrid_block_size(cls, vllm_config, backend_cls) -> None:
        from vllm_hcu.hisparse.alignment import enabled, configure_packed_hybrid
        if enabled(vllm_config) and configure_packed_hybrid(vllm_config, backend_cls):
            return
        return super()._align_hybrid_block_size(vllm_config, backend_cls)

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: "VllmConfig") -> None:
        # Preserve upstream backend/hybrid alignment first. Sparse MLA models
        # also contain an indexer attention layer, which upstream can discover
        # before the configured MLA backend and therefore select a 16-token
        # block. Keep the manager block at least 64 and 64-aligned without
        # shrinking a larger hybrid block selected by upstream.
        super().update_block_size_for_backend(vllm_config)

        from vllm_hcu.hisparse.alignment import enabled
        if enabled(vllm_config):
            # The upstream DSA cache derives slots from its kernel block table,
            # so a packed manager block can span several 64-token pages.
            return

        cache_config = getattr(vllm_config, "cache_config", None)
        model_config = getattr(vllm_config, "model_config", None)
        architectures = set(getattr(model_config, "architectures", ()) or ())
        hf_config = getattr(model_config, "hf_config", None)
        compress_ratios = getattr(hf_config, "compress_ratios", ()) or ()
        if "DeepseekV4ForCausalLM" in architectures and cache_config is not None:
            # DeepSeek-V4's sparse MLA and indexer backends require 256-token
            # kernel blocks. Its compressed cache additionally requires the
            # manager block to be divisible by every compression ratio.
            compressor_alignment = 256
            for ratio in compress_ratios:
                ratio = int(ratio)
                if ratio > 1:
                    compressor_alignment = lcm(compressor_alignment, ratio)
            if cache_config.block_size % compressor_alignment:
                old_block_size = cache_config.block_size
                cache_config.block_size = (
                    (old_block_size + compressor_alignment - 1)
                    // compressor_alignment
                    * compressor_alignment
                )
                logger.warning(
                    "DeepSeek-V4 sparse backends and compressor ratios require "
                    "a kv cache block size divisible by %d; overriding %d "
                    "with %d.",
                    compressor_alignment,
                    old_block_size,
                    cache_config.block_size,
                )

        attention_config = getattr(vllm_config, "attention_config", None)
        backend = getattr(attention_config, "backend", None)
        if (
            cache_config is not None
            and not cache_config.user_specified_block_size
            and not vllm_config.model_config.is_hybrid
            and backend
            in (
                AttentionBackendEnum.FLASHMLA,
                AttentionBackendEnum.FLASHMLA_SPARSE,
            )
            and (
                cache_config.block_size < 64
                or cache_config.block_size % 64 != 0
            )
        ):
            cache_config.block_size = max(
                64,
                ((cache_config.block_size + 63) // 64) * 64,
            )
            logger.info(
                "Aligning kv cache block size to %d for HCU %s backend.",
                cache_config.block_size,
                backend.name,
            )

        # Kimi-K3.1 packs mixed page sizes (sparse-MLA latent records, the
        # per-layer DSA indexer cache, KDA state pools) under the BLHNC
        # block-outermost layout, where pages sit side by side in a block and
        # a manager block therefore cannot be split into kernel blocks.  Pin
        # the manager block to the 64-token kernel block instead of
        # preserving an upstream multi-kernel hybrid alignment.
        if (
            cache_config is not None
            and not cache_config.user_specified_block_size
            and getattr(hf_config, "model_type", None) == "kimi_k31"
        ):
            if cache_config.block_size != 64:
                logger.warning(
                    "Kimi-K3.1: mixed-page BLHNC packing requires the "
                    "manager block to equal the 64-token kernel block; "
                    "overriding kv cache block size %d with 64.",
                    cache_config.block_size,
                )
                cache_config.block_size = 64
        elif cache_config is not None and not cache_config.user_specified_block_size:
            from vllm.config.vllm import (
                get_layers_from_vllm_config,
                set_current_vllm_config,
            )
            from vllm.model_executor.layers.attention_layer_base import (
                AttentionLayerBase,
            )
            from vllm.v1.attention.backend import MultipleOf

            attn_layers = get_layers_from_vllm_config(
                vllm_config,
                AttentionLayerBase,  # type: ignore[type-abstract]
            )
            backends = []
            seen = set()
            for layer in attn_layers.values():
                backend_cls = layer.get_attn_backend()
                if backend_cls.is_ssm() or backend_cls in seen:
                    continue
                seen.add(backend_cls)
                backends.append(backend_cls)

            if len(backends) > 1:
                with set_current_vllm_config(vllm_config):
                    supported = [
                        b.get_supported_kernel_block_sizes() for b in backends
                    ]
                for sizes in supported:
                    for size in sizes:
                        base = size.base if isinstance(size, MultipleOf) else size
                        if (
                            not isinstance(base, int)
                            or isinstance(base, bool)
                            or base <= 0
                        ):
                            raise ValueError(
                                f"Invalid attention kernel block size: {size}"
                            )

                def supports_kernel(block: int) -> bool:
                    return all(
                        any(
                            block % size.base == 0
                            if isinstance(size, MultipleOf)
                            else block == size
                            for size in sizes
                        )
                        for sizes in supported
                    )

                # A common size is either one of the explicit integer choices,
                # or a common multiple of one MultipleOf rule from each backend.
                explicit = {
                    size
                    for sizes in supported
                    for size in sizes
                    if isinstance(size, int) and supports_kernel(size)
                }
                common_multiples = {1}
                for sizes in supported:
                    common_multiples = {
                        lcm(previous, size.base)
                        for previous in common_multiples
                        for size in sizes
                        if isinstance(size, MultipleOf)
                    }
                common_kernels = explicit | common_multiples
                current = cache_config.block_size
                if supports_kernel(current) or any(
                    current % kernel == 0 for kernel in common_kernels
                ):
                    return
                names = [b.get_name() for b in backends]
                if not common_kernels:
                    raise ValueError(
                        f"No common attention kernel block size for backends {names}"
                    )
                if vllm_config.model_config.is_hybrid or getattr(
                    cache_config, "kv_cache_dtype_skip_layers", None
                ):
                    # These configurations carry page-padding hints calculated
                    # by upstream. Changing only block_size would invalidate
                    # those hints and potentially the SSM chunk alignment.
                    raise ValueError(
                        f"Upstream-aligned KV manager block size {current} cannot "
                        f"be split into a common kernel block for {names}; "
                        "hybrid/heterogeneous KV page alignment must be resolved "
                        "before changing the manager block size"
                    )
                required = min(lcm(current, kernel) for kernel in common_kernels)
                logger.info(
                    "Aligning KV manager block size from %d to %d for "
                    "attention backends %s.",
                    current,
                    required,
                    names,
                )
                cache_config.block_size = required

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
        torch.cuda.reset_peak_memory_stats(device)
        free_mem, total_mem = torch.cuda.mem_get_info(device)
        return total_mem - free_mem

    @classmethod
    def supports_fp8(cls) -> bool:
        return on_gfx938()

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return (
            "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator"  # noqa
        )

    @classmethod
    def get_punica_wrapper(cls) -> str:
        return "vllm.lora.punica_wrapper.punica_gpu.PunicaWrapperGPU"

    @classmethod
    def opaque_attention_op(cls) -> bool:
        return True


    @classmethod
    def get_static_graph_wrapper_cls(cls) -> str:
        return "vllm.compilation.cuda_graph.CUDAGraphWrapper"

    @classmethod
    def check_if_supports_dtype(cls, dtype: torch.dtype):
        if dtype == torch.bfloat16:  # noqa: SIM102
            if not cls.has_device_capability(80):
                capability = cls.get_device_capability()
                gpu_name = cls.get_device_name()

                if capability is None:
                    compute_str = "does not have a compute capability"
                else:
                    version_str = capability.as_version_str()
                    compute_str = f"has compute capability {version_str}"

                raise ValueError(
                    "Bfloat16 is only supported on GPUs "
                    "with compute capability of at least 8.0. "
                    f"Your {gpu_name} GPU {compute_str}. "
                    "You can use float16 instead by explicitly setting the "
                    "`dtype` flag in CLI, for example: --dtype=half."
                )

    @classmethod
    def insert_blocks_to_device(
        cls,
        src_cache: torch.Tensor,
        dst_cache: torch.Tensor,
        src_block_indices: torch.Tensor,
        dst_block_indices: torch.Tensor,
    ) -> None:
        """Copy blocks from src_cache to dst_cache on GPU."""
        _src_cache = src_cache[src_block_indices]
        dst_cache[dst_block_indices] = _src_cache.to(dst_cache.device)

    @classmethod
    def swap_out_blocks_to_host(
        cls,
        src_cache: torch.Tensor,
        dst_cache: torch.Tensor,
        src_block_indices: torch.Tensor,
        dst_block_indices: torch.Tensor,
    ) -> None:
        """Copy blocks from GPU to host (CPU)."""
        _src_cache = src_cache[src_block_indices]
        dst_cache[dst_block_indices] = _src_cache.cpu()

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    def support_static_graph_mode(cls) -> bool:
        return True

    @classmethod
    def num_compute_units(cls, device_id: int = 0) -> int:
        return torch.cuda.get_device_properties(device_id).multi_processor_count

    @classmethod
    def use_custom_op_collectives(cls) -> bool:
        return True


# The registry stores lazy class paths, so this does not import HCU kernels.
# It does make explicit backend selection resolve to HCU before validation.
register_attention_backends()
