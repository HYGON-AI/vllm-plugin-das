"""Bind scoped channel-FP8 provider policy to Core's compile-cache factors."""

import hashlib
from functools import wraps
from importlib import import_module, metadata
from pathlib import Path

from hcu_adapter.extensions import ExtensionCommitError

from hcu_vllm_das.adapter_api import adapter_module

FACTOR = "VLLM_HCU_DEEPSEEK_V3_CHANNEL_FP8_POLICY"
_identity = None
_published = False
_failure = False
_disabled = None
_ct_binding = None


def _bind_channel_fp8():
    """Core 0.36 reserves 'aiter' for in-tree kernels, even on OOT platforms."""
    global _ct_binding
    from hcu_adapter.infra import hcu_env, registry
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig as CT,
    )

    original = CT.get_quant_method
    if (_ct_binding is not None or not hcu_env.vllm_custom_ops_allowed()
            or getattr(original, "__module__", None) != CT.__module__
            or getattr(original, "__qualname__", None) != f"{CT.__qualname__}.get_quant_method"
            or hasattr(original, "__wrapped__")):
        return  # Preserve another provider's selector.

    @wraps(original)
    def select(self, layer, prefix):
        # Subclasses reach this selector only for layers they delegate to CT.
        # Resolve their effective schemes, including any projection overrides.
        if (isinstance(layer, RoutedExperts) and layer.moe_config.moe_backend == "aiter"
                and hcu_env.vllm_custom_ops_allowed()):
            from .ct_aiter_fp8 import channel_method

            method = channel_method(self, layer, prefix)
            if method is not None:
                return method
        if (isinstance(layer, RoutedExperts)
                and layer.moe_config.moe_backend == "deep_gemm_mega_moe"
                and hcu_env.vllm_custom_ops_allowed()):
            from .ct_aiter_fp8 import channel_megamoe_method

            method = channel_megamoe_method(self, layer, prefix)
            if method is not None:
                return method
        return original(self, layer, prefix)

    registry.replace(CT, "get_quant_method", select, namespace="hcu_ct_fp8_moe", expected=original)
    _ct_binding = (CT, select)


def prepare():
    global _identity, _disabled, _failure
    if _failure:
        raise ExtensionCommitError("DeepSeek FP8 policy failed; restart the process")
    envs = import_module("vllm.envs")
    if envs.environment_variables.get(FACTOR) not in (None, compile_factor):
        raise RuntimeError("DeepSeek FP8 compile factor has another owner")
    disabled = adapter_module("kill_switch").op_disabled("vllm_aiter_fp8_moe")
    if _disabled is not None and disabled != _disabled:
        _failure = True
        raise ExtensionCommitError("DeepSeek FP8 kill policy changed; restart the process")
    _disabled = disabled
    if _identity is None:
        root = Path(__file__).resolve().parents[1]
        digest = hashlib.sha256()
        for path in (
            root / "slimquant.py", Path(__file__),
            root / "quantization/deepseek_v3_fp8.py", root / "moe/aiter_fp8.py",
            root / "moe/aiter_plans.py",
            root / "moe/int8_asm.py", root / "moe/int8_routes.py",
            root / "slimquant_routes.py", root / "slimquant_packed_triton.py",
            root / "quantization/ct_aiter_fp8.py", root / "quantization/channel_fp8_linear.py",
            root / "moe/deepgemm_megamoe.py",
        ):
            digest.update(path.read_bytes())
        try:
            vendor = metadata.version("aiter")
        except metadata.PackageNotFoundError:
            vendor = "not-installed"
        _identity = "deepseek-v3-channel-fp8-v1:" + vendor + ":" + digest.hexdigest()


def publish():
    global _published
    prepare()
    if not _disabled:
        _bind_channel_fp8()
    import_module("vllm.envs").environment_variables[FACTOR] = compile_factor
    _published = True
    check_health()


def check_health():
    global _failure
    if (
        _failure or not _published
        or (_ct_binding is not None and _ct_binding[0].get_quant_method is not _ct_binding[1])
        or adapter_module("kill_switch").op_disabled("vllm_aiter_fp8_moe") != _disabled
        or import_module("vllm.envs").environment_variables.get(FACTOR) is not compile_factor
    ):
        _failure = True
        raise ExtensionCommitError("DeepSeek FP8 compile policy changed; restart the process")


def compile_factor():
    check_health()
    return _identity, _disabled
