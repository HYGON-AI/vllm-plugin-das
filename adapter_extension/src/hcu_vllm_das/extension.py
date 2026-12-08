"""Adapter extension lifecycle for migrated DAS optimizations."""

from __future__ import annotations

from importlib import import_module as _import_module
import ast
import inspect
import threading

from packaging.version import InvalidVersion, Version

from hcu_adapter.extensions import (
    ExtensionContext,
    ExtensionSpec,
)

from .environment import (
    gemma_rms_norm_enabled,
    register_compile_factors,
    rms_norm_enabled,
    validate_compile_factors,
)
from .version import TARGET_VLLM_RELEASE


_CAPABILITIES = frozenset({"lightop-rms-norm", "qwen3vl-tie-word-embeddings"})
_IMPLEMENTED_EXTENSION_API_VERSION = 1
_activation_lock = threading.Lock()
_activated = False
_provider_health = None
_gdn_conv1d_module = None


class DasExtensionError(RuntimeError):
    """Raised before an incompatible optimization can be activated."""


def _require_vllm_033_release_line(raw_version: str | None) -> None:
    try:
        parsed = Version(raw_version) if raw_version is not None else None
    except (InvalidVersion, TypeError):
        parsed = None
    if (
        parsed is None
        or parsed.epoch != 0
        or parsed.release[:2] != TARGET_VLLM_RELEASE[:2]
    ):
        raise DasExtensionError(
            "DAS adapter extension requires vLLM >=0.33.0,<0.34.0; "
            f"received {raw_version!r}"
        )


def _require_callable(owner: object, name: str, qualified_name: str) -> None:
    if not callable(getattr(owner, name, None)):
        raise DasExtensionError(f"required callable is unavailable: {qualified_name}")


def _require_oot_norm_class(vllm_layernorm: object, class_name: str) -> None:
    qualified = f"vllm.model_executor.layers.layernorm.{class_name}"
    norm_cls = getattr(vllm_layernorm, class_name, None)
    _require_callable(norm_cls, "register_oot", f"{qualified}.register_oot")
    if not isinstance(norm_cls, type):
        raise DasExtensionError(f"required class is unavailable: {qualified}")
    register_oot = getattr(norm_cls, "register_oot")
    try:
        # Fail closed without invoking a hook that could publish global state.
        inspect.signature(register_oot).bind(object())
    except (TypeError, ValueError) as error:
        raise DasExtensionError(
            f"required one-argument decorator ABI unavailable: "
            f"{qualified}.register_oot"
        ) from error


def _require_rms_call_arity(function, name, arguments, keyword_arguments=None):
    keyword_arguments = keyword_arguments or {}
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError) as error:
        if not inspect.isbuiltin(function):
            raise
        # Pybind exports can have generated overload documentation without
        # __text_signature__. Parse declarations without evaluating any code.
        # This checks the same positional call shape as Signature.bind; it is
        # not evidence that a native kernel or a numerical contract passed.
        for line in (inspect.getdoc(function) or "").splitlines():
            declaration = line.strip()
            prefix, separator, rest = declaration.partition(". ")
            if separator and prefix.isdecimal():
                declaration = rest
            if not declaration.startswith(name + "("):
                continue
            try:
                definition = ast.parse("def " + declaration + ":\n    pass\n").body[0]
            except SyntaxError:
                continue
            parameters = definition.args
            if parameters.vararg or parameters.kwarg:
                continue
            positional = parameters.posonlyargs + parameters.args
            required = len(positional) - len(parameters.defaults)
            empty = inspect.Parameter.empty
            declared = [inspect.Parameter(
                item.arg,
                inspect.Parameter.POSITIONAL_ONLY if index < len(parameters.posonlyargs)
                else inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=empty if index < required else None,
            ) for index, item in enumerate(positional)]
            declared.extend(inspect.Parameter(
                item.arg, inspect.Parameter.KEYWORD_ONLY,
                default=empty if default is None else None,
            ) for item, default in zip(parameters.kwonlyargs, parameters.kw_defaults))
            try:
                inspect.Signature(declared).bind(*arguments, **keyword_arguments)
            except (TypeError, ValueError):
                continue
            return
        raise DasExtensionError(
            f"lightop.norm.{name} builtin lacks a compatible documented "
            f"{len(arguments)}-argument call signature"
        ) from error
    else:
        signature.bind(*arguments, **keyword_arguments)


def _validate_lightop_norm(lightop_norm: object) -> None:
    signatures = [
        ("rms_norm", (object(), object(), 1e-6, object())),
        ("fused_add_rms_norm", (object(), object(), object(), 1e-6)),
    ]
    if gemma_rms_norm_enabled():
        signatures.extend([
            ("gemma_rmsnorm", (object(), object(), 1e-6)),
            ("gemma_fused_add_rmsnorm", (object(), object(), object(), 1e-6)),
        ])
    for name, arguments in signatures:
        _require_callable(lightop_norm, name, f"lightop.norm.{name}")
        function = getattr(lightop_norm, name)
        implementations = (function,) if inspect.isroutine(function) else (function, function.__call__)
        if any(check(implementation) for implementation in implementations for check in (
            inspect.iscoroutinefunction, inspect.isasyncgenfunction, inspect.isgeneratorfunction,
        )):
            raise DasExtensionError(f"lightop.norm.{name} must be synchronous")
        try:
            _require_rms_call_arity(
                function, name, arguments,
                {"out": object()} if name == "gemma_rmsnorm" else None,
            )
        except (TypeError, ValueError) as error:
            expected_abi = (
                "(x, weight, epsilon, out=out) Gemma RMS ABI"
                if name == "gemma_rmsnorm"
                else "four-positional-argument RMS ABI"
            )
            raise DasExtensionError(
                f"required {expected_abi} unavailable: lightop.norm.{name}"
            ) from error


def get_lightop_norm():
    """Resolve and validate the vendor only when its capability is requested."""
    from .rms_provider import get_provider, check_provider_health, validate_gemma_provider

    global _provider_health
    _provider_health = check_provider_health
    provider = get_provider(_import_module, _validate_lightop_norm)
    # Recheck optional APIs if Gemma was enabled after provider admission.
    if gemma_rms_norm_enabled():
        validate_gemma_provider(provider, _validate_lightop_norm)
    return provider


def check_health() -> None:
    if not _activated:
        raise DasExtensionError("DAS RMS extension has not activated")
    if _provider_health is not None:
        _provider_health()
    gdn_health = getattr(_gdn_conv1d_module, "check_health", None)
    if gdn_health is not None:
        gdn_health()
    _import_module("hcu_vllm_das.qwen3_vl_tie_embeddings").check_health()


def activate_extension(context: ExtensionContext) -> None:
    """Validate and register the migrated optimization capability once."""

    global _activated, _gdn_conv1d_module
    _require_vllm_033_release_line(context.vllm_version)
    with _activation_lock:
        provider_required = (
            rms_norm_enabled()
            or gemma_rms_norm_enabled()
            or "das_hcu" in context.requested_extensions
            or "lightop-rms-norm" in context.requested_capabilities
        )
        if provider_required:
            get_lightop_norm()
        if _activated:
            check_health()
            return

        try:
            vllm_layernorm = _import_module(
                "vllm.model_executor.layers.layernorm"
            )
            torch_utils = _import_module("vllm.utils.torch_utils")
        except Exception as error:
            raise DasExtensionError(
                f"cannot import required vLLM 0.33 operator API: {error}"
            ) from error
        _require_oot_norm_class(vllm_layernorm, "RMSNorm")
        _require_oot_norm_class(vllm_layernorm, "GemmaRMSNorm")
        _require_callable(
            torch_utils,
            "direct_register_custom_op",
            "vllm.utils.torch_utils.direct_register_custom_op",
        )

        # Preflight compile-factor registry and optional GDN dependencies
        # before any global op, OOT class, or import-hook registration runs.
        try:
            vllm_envs = _import_module("vllm.envs")
            validate_compile_factors(vllm_envs)
        except Exception as error:
            if isinstance(error, DasExtensionError):
                raise
            raise DasExtensionError(
                f"cannot register DAS operator capabilities: {error}"
            ) from error

        try:
            gdn_conv1d = _import_module("hcu_vllm_das.gdn_conv1d")
            _require_callable(
                gdn_conv1d, "preflight", "hcu_vllm_das.gdn_conv1d.preflight"
            )
            _require_callable(
                gdn_conv1d, "install", "hcu_vllm_das.gdn_conv1d.install"
            )
            gdn_conv1d.preflight()
        except Exception as error:
            if isinstance(error, DasExtensionError):
                raise
            raise DasExtensionError(
                f"cannot install the HCU causal conv1d provider: {error}"
            ) from error

        try:
            register_compile_factors(vllm_envs)
            _import_module("hcu_vllm_das.rms_norm")
            _import_module("hcu_vllm_das.gemma_rms_norm")
            _import_module("hcu_vllm_das.qwen3_vl_tie_embeddings").install()
        except Exception as error:
            if isinstance(error, DasExtensionError):
                raise
            raise DasExtensionError(
                f"cannot register DAS operator capabilities: {error}"
            ) from error

        try:
            gdn_conv1d.install()
        except Exception as error:
            if isinstance(error, DasExtensionError):
                raise
            raise DasExtensionError(
                f"cannot install the HCU causal conv1d provider: {error}"
            ) from error
        _gdn_conv1d_module = gdn_conv1d
        _activated = True


def extension_spec() -> ExtensionSpec:
    """Return the adapter-owned discovery contract without runtime imports."""

    return ExtensionSpec(
        name="das-hcu",
        api_version=_IMPLEMENTED_EXTENSION_API_VERSION,
        priority=100,
        capabilities=_CAPABILITIES,
        activate=activate_extension,
        check_health=check_health,
    )


__all__ = [
    "DasExtensionError",
    "activate_extension",
    "extension_spec",
]
