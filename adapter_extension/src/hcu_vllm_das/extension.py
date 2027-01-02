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
    register_compile_factors,
    rms_norm_enabled,
)
from .version import TARGET_VLLM_RELEASE


_CAPABILITIES = frozenset({"lightop-rms-norm", "qwen3vl-tie-word-embeddings"})
_IMPLEMENTED_EXTENSION_API_VERSION = 1
_activation_lock = threading.Lock()
_activated = False
_provider_health = None
_gdn_conv1d_module = None
_gdn_prefill_module = None
_gdn_decode_module = None


class DasExtensionError(RuntimeError):
    """Raised before an incompatible optimization can be activated."""


def _require_vllm_release_line(raw_version: str | None) -> None:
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
            "DAS adapter extension requires vLLM >=0.36.0,<0.37.0; "
            f"received {raw_version!r}"
        )


def _require_callable(owner: object, name: str, qualified_name: str) -> None:
    if not callable(getattr(owner, name, None)):
        raise DasExtensionError(f"required callable is unavailable: {qualified_name}")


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
    _validate_lightop_functions(lightop_norm, (
        ("rms_norm", (object(), object(), 1e-6, object())),
        ("fused_add_rms_norm", (object(), object(), object(), 1e-6)),
    ))


def _validate_lightop_gemma_norm(lightop_norm: object) -> None:
    _validate_lightop_functions(lightop_norm, (
        ("gemma_rmsnorm", (object(), object(), 1e-6)),
        ("gemma_fused_add_rmsnorm", (object(), object(), object(), 1e-6)),
    ))


def _validate_lightop_gated_norm(lightop_norm: object) -> None:
    _validate_lightop_functions(lightop_norm, ((
        "layer_norm_fwd_1pass_opt",
        (
            object(), object(), object(), None, object(), None, object(),
            128, 128, 128, 1, 128, 1e-6, 128, 1, False, True, True, True, "silu",
        ),
    ),))


def _validate_lightop_functions(lightop_norm, signatures):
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
                else f"{'four' if len(arguments) == 4 else len(arguments)}-positional-argument RMS ABI"
            )
            raise DasExtensionError(
                f"required {expected_abi} unavailable: lightop.norm.{name}"
            ) from error


def get_lightop_norm():
    """Resolve and validate the vendor only when its capability is requested."""
    return _get_lightop_provider("rms", _validate_lightop_norm)


def get_lightop_gemma_norm():
    return _get_lightop_provider("gemma", _validate_lightop_gemma_norm)


def get_lightop_gated_norm():
    return _get_lightop_provider("gated", _validate_lightop_gated_norm)


def _get_lightop_provider(capability, validate):
    from .rms_provider import get_provider, check_provider_health

    global _provider_health
    _provider_health = check_provider_health
    return get_provider(_import_module, validate, capability=capability)


def check_health() -> None:
    if not _activated:
        raise DasExtensionError("DAS RMS extension has not activated")
    if _provider_health is not None:
        _provider_health()
    for mod in (_gdn_conv1d_module, _gdn_prefill_module, _gdn_decode_module):
        mod_health = getattr(mod, "check_health", None)
        if mod_health is not None:
            mod_health()
    _import_module("hcu_vllm_das.qwen3_vl_tie_embeddings").check_health()


def activate_extension(context: ExtensionContext) -> None:
    """Validate and register the migrated optimization capability once."""

    from hcu_adapter.extensions import ExtensionCommitError
    from .gdn_installation import GdnInstallation

    global _activated, _gdn_conv1d_module, _gdn_prefill_module, _gdn_decode_module
    _require_vllm_release_line(context.vllm_version)
    with _activation_lock:
        provider_required = (
            rms_norm_enabled()
            or "das_hcu" in context.requested_extensions
            or "lightop-rms-norm" in context.requested_capabilities
        )
        # Default-enabled model optimizations admit their own APIs on first
        # eligible use. They must not require unused optional exports at startup.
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
                f"cannot import required vLLM 0.36 operator API: {error}"
            ) from error
        rms_norm = getattr(vllm_layernorm, "RMSNorm", None)
        _require_callable(
            rms_norm,
            "register_oot",
            "vllm.model_executor.layers.layernorm.RMSNorm.register_oot",
        )
        _require_callable(
            torch_utils,
            "direct_register_custom_op",
            "vllm.utils.torch_utils.direct_register_custom_op",
        )

        try:
            with GdnInstallation() as transaction:
                gdn_conv1d = _import_module("hcu_vllm_das.gdn_conv1d")
                gdn_prefill = _import_module("hcu_vllm_das.gdn_prefill")
                gdn_decode = _import_module("hcu_vllm_das.gdn_decode")
                for module in (gdn_conv1d, gdn_prefill, gdn_decode):
                    module.install(transaction=transaction)
                with transaction.publish():
                    register_compile_factors(_import_module("vllm.envs"))
                    try:
                        _import_module("hcu_vllm_das.rms_norm")
                        _import_module("hcu_vllm_das.gemma_rms_norm")
                        _import_module("hcu_vllm_das.rms_norm_gated")
                        _import_module("hcu_vllm_das.qwen3_vl_tie_embeddings").install()
                        _import_module("hcu_vllm_das.offline_placement").install()
                        _import_module("hcu_vllm_das.mtp_checkpoint").install()
                        _import_module("hcu_vllm_das.models.ling_csa.registration").install()
                        _import_module("hcu_vllm_das.models.minimax_m3_kv").install()
                        _import_module("hcu_vllm_das.quantization.mixed_projection").install()
                        _import_module("hcu_vllm_das.quantization.channel_qkv").install()
                        _import_module("hcu_vllm_das.quantization.triton_quant_activation").install()
                        _import_module("hcu_vllm_das.router_topk_softmax").install()
                        _import_module("hcu_vllm_das.attention.fused_gate_quant").install()
                        _import_module("hcu_vllm_das.attention.fused_gated_norm_quant").install()
                        from .reasoning_registration import install as install_reasoning

                        install_reasoning("deepseek_r1")
                        install_reasoning("deepseek_v3")
                        install_reasoning("hy_v3")
                    except Exception as error:
                        raise ExtensionCommitError(
                            f"cannot complete DAS operator registration: {error}"
                        ) from error
        except ExtensionCommitError:
            raise
        except Exception as error:
            raise DasExtensionError(
                f"cannot install DAS GDN providers or compile factors: {error}"
            ) from error
        _gdn_conv1d_module = gdn_conv1d
        _gdn_prefill_module = gdn_prefill
        _gdn_decode_module = gdn_decode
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
