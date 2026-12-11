# SPDX-License-Identifier: Apache-2.0
"""Optional AITER H recurrence inside Core's unchanged Qwen GDN pipeline."""

from functools import lru_cache, wraps
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import ctypes
import hashlib
import inspect
import os
from pathlib import Path
from threading import RLock

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .environment import _flag
from .extension import _require_vllm_033_release_line

SWITCH = "HCU_VLLM_QWEN_GDN_PREFILL_HIP"
FACTOR = "VLLM_HCU_DAS_QWEN_GDN_PREFILL_HIP"
OWNER = "das-hcu-qwen-gdn-prefill-h"
_CHUNK = "vllm.third_party.flash_linear_attention.ops.chunk"
_LEAF = "vllm.third_party.flash_linear_attention.ops.chunk_delta_h"
_H = "chunk_gated_delta_rule_fwd_h"
_NATIVE = "chunk_gated_delta_rule_fwd_vllm_hip_blockdim64"
_CORE_PARAMETERS = (
    "k", "w", "u", "g", "gk", "initial_state", "output_final_state",
    "chunk_size", "save_new_value", "cu_seqlens", "chunk_indices",
    "chunk_offsets", "use_exp2",
)
_CORE_DEFAULTS = (inspect.Parameter.empty,) * 3 + (
    None, None, None, False, 64, True, None, None, None, False,
)
_NATIVE_PARAMETERS = (
    "k", "w", "u", "g", "gk", "initial_state", "initial_state_indices",
    "output_final_state", "chunk_size", "save_new_value", "cu_seqlens",
    "chunk_indices", "chunk_offsets", "use_exp2", "transpose_state_layout",
    "kernel_cfg",
)
_lock = RLock()
_pid = None
_policy = None
_failure = False
_publishing = False
_bindings = ()
_files = ()
_identity = None
_registration = None
_model_scope = False
_native_calls = 0
_tiling = None
_getenv = ctypes.PyDLL(None).getenv
_getenv.argtypes = (ctypes.c_char_p,)
_getenv.restype = ctypes.c_char_p


def enabled():
    if not _flag("VLLM_HCU_USE_CUSTOM_OPS", default=True):
        return False
    if SWITCH in os.environ:
        return _flag(SWITCH, default=False)
    return _default_enabled()


@lru_cache(maxsize=1)
def _default_enabled():
    """Admit the default only on the qualified device/provider combination."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm() or current_platform.device_name != "hcu":
        return False
    import torch

    if not torch.cuda.is_available():
        return False
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if device.gcnArchName.split(":")[0] != "gfx936":
        return False
    return _default_provider_supported()


def _default_provider_supported():
    from packaging.version import Version

    try:
        if Version(version("aiter")) < Version("0.1.9"):
            return False
    except PackageNotFoundError:
        return False
    try:
        vendor = import_module("aiter.ops.fla")
    except ModuleNotFoundError as error:
        if error.name in {"aiter", "aiter.ops", "aiter.ops.fla"}:
            return False
        raise
    native = getattr(vendor, _NATIVE, None)
    if not callable(native) or not callable(getattr(vendor, "_" + _NATIVE, None)):
        return False
    parameters = inspect.signature(native).parameters
    return tuple(parameters) == _NATIVE_PARAMETERS and all(
        p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        for p in parameters.values()
    )


def _after_fork():
    global _lock, _failure
    _lock = RLock()
    _failure |= _publishing or bool(_policy)
    _default_enabled.cache_clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _fatal(error=None):
    global _failure
    _failure = True
    raise ExtensionCommitError("Qwen GDN provider is unhealthy; restart the process") from error


def _stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def check_health():
    with _lock:
        if _failure:
            _fatal()
        if _pid != os.getpid():
            raise RuntimeError("activate Qwen GDN in this process")
        try:
            from vllm import envs

            if enabled() != _policy or envs.environment_variables.get(FACTOR) is not compile_factor:
                _fatal()
            if _policy and _getenv(b"AITER_FLA_FORCE_BV") != _tiling:
                _fatal()
            if any(getattr(module, name) is not function for module, name, function in _bindings):
                _fatal()
            if any(_stamp(path) != stamp for path, stamp in _files):
                _fatal()
            if _registration is not None:
                from hcu_adapter.bridges.vllm_model_runner import require_model_runner_factory

                require_model_runner_factory(_registration)
        except BaseException as error:
            _fatal(error)


def compile_factor():
    check_health()
    return f"qwen-gdn-h-v1:{int(_policy)}:{_tiling!r}:{_identity}"


def _matches(config):
    check_health()
    model = config.model_config
    if model is None or config.is_mm_encoder_only:
        return False
    architectures = getattr(model.hf_config, "architectures", ()) or ()
    return bool(set(architectures) & {
        "Qwen3_5ForConditionalGeneration", "Qwen4ExpForConditionalGeneration",
    })


class _ReplayGuard:
    def execute_model(self, *args, **kwargs):
        check_health()
        return super().execute_model(*args, **kwargs)


def _create_runner(config, device):
    global _model_scope
    check_health()
    if config.use_v2_model_runner:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    else:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    runner_type = type("QwenGdnGuardedRunner", (_ReplayGuard, GPUModelRunner), {})
    _model_scope = True
    try:
        runner = runner_type(config, device)
    except BaseException as error:
        _fatal(error)
    check_health()
    return runner


def _admitted(k, w, u, g, gk, initial_state, chunk_size, save_new_value):
    import torch

    if (chunk_size != 64 or not save_new_value or gk is not None or g is None
            or k.ndim != 4 or w.ndim != 4 or u.ndim != 4
            or (k.shape[2], u.shape[2]) not in {(4, 12), (8, 24), (16, 48)}
            or k.shape[:2] != w.shape[:2] or k.shape[:2] != u.shape[:2]
            or w.shape[2] != u.shape[2] or g.shape != u.shape[:3]
            or k.shape[-1] != 128 or w.shape[-1] != 128 or u.shape[-1] != 128
            or not k.shape[0] or not k.shape[1]):
        return False
    if any(t.device != k.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
           for t in (k, w, u)) or k.device.type != "cuda":
        return False
    if g.device != k.device or g.dtype != torch.float32 or not g.is_contiguous():
        return False
    return initial_state is None or (
        initial_state.device == k.device and initial_state.dtype == torch.float32
        and initial_state.ndim == 4 and initial_state.shape[1:] == (u.shape[2], 128, 128)
        and initial_state.is_contiguous()
    )


def _make_recurrence(original, native):
    import torch

    @wraps(original)
    def recurrence(k, w, u, g=None, gk=None, initial_state=None,
                   output_final_state=False, chunk_size=64, save_new_value=True,
                   cu_seqlens=None, chunk_indices=None, chunk_offsets=None,
                   use_exp2=False):
        global _native_calls
        check_health()
        arguments = dict(k=k, w=w, u=u, g=g, gk=gk, initial_state=initial_state,
                         output_final_state=output_final_state, chunk_size=chunk_size,
                         save_new_value=save_new_value, cu_seqlens=cu_seqlens,
                         chunk_indices=chunk_indices, chunk_offsets=chunk_offsets,
                         use_exp2=use_exp2)
        if (not _model_scope or not output_final_state
                or not _admitted(k, w, u, g, gk, initial_state, chunk_size, save_new_value)):
            return original(**arguments)
        # Core supplies dense per-sequence state, including a valid row 0.
        # No indexed-decode NULL-slot mapping or extra transpose belongs here.
        if chunk_offsets is not None:
            arguments["chunk_offsets"] = chunk_offsets.to(torch.int64).contiguous()
        _native_calls += 1
        try:
            return native(**arguments, initial_state_indices=None,
                          transpose_state_layout=True, kernel_cfg=None)
        except BaseException as error:
            _fatal(error)

    return recurrence


def _prepare():
    import torch

    consumer, canonical = import_module(_CHUNK), import_module(_LEAF)
    original = getattr(canonical, _H)
    if getattr(consumer, _H) is not original:
        raise RuntimeError("Core GDN H consumer has another owner")
    parameters = inspect.signature(original).parameters
    if (tuple(parameters) != _CORE_PARAMETERS
            or any(p.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
                   for p in parameters.values())
            or tuple(p.default for p in parameters.values()) != _CORE_DEFAULTS):
        raise RuntimeError("unsupported Core GDN H ABI")
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if device.gcnArchName.split(":")[0] != "gfx936":
        raise RuntimeError("Qwen GDN HIP qualification is limited to gfx936")
    vendor = import_module("aiter.ops.fla")
    native = getattr(vendor, _NATIVE)
    parameters = inspect.signature(native).parameters
    if (tuple(parameters) != _NATIVE_PARAMETERS
            or any(p.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
                   for p in parameters.values())):
        raise RuntimeError("unsupported AITER GDN H ABI")
    dispatch = getattr(vendor, "_" + _NATIVE)
    jit = import_module("aiter.jit.core")
    native_module = jit.get_module("module_cpp_api")
    if not callable(getattr(native_module, _NATIVE, None)):
        raise RuntimeError("AITER native GDN H symbol is unavailable")

    recurrence = _make_recurrence(original, native)

    bindings = ((consumer, _H, recurrence), (canonical, _H, original),
                (vendor, _NATIVE, native), (vendor, "_" + _NATIVE, dispatch),
                (jit, "get_module", jit.get_module),
                (native_module, _NATIVE, getattr(native_module, _NATIVE)))
    files = {"provider": Path(__file__), "vendor": Path(vendor.__file__),
             "native": Path(native_module.__file__),
             "vendor-jit": Path(jit.__file__),
             "core-consumer": Path(consumer.__file__), "core-leaf": Path(canonical.__file__)}
    return consumer, recurrence, bindings, files


def activate(context):
    global _publishing
    with _lock:
        if _failure:
            _fatal()
        if _publishing:
            _fatal()
        if _pid == os.getpid():
            try:
                _require_vllm_033_release_line(context.vllm_version)
            except BaseException as error:
                _fatal(error)
            check_health()
            return
        _require_vllm_033_release_line(context.vllm_version)
        _publishing = True
        try:
            _activate_in_process()
        finally:
            _publishing = False


def _activate_in_process():
    global _pid, _policy, _bindings, _files, _identity, _registration, _tiling
    from vllm import envs
    from vllm.platforms import current_platform

    policy = enabled()
    registry = envs.environment_variables
    if (registry.get(FACTOR) not in (None, compile_factor)
            or (FACTOR not in registry and envs._is_envs_cache_enabled())):
        raise RuntimeError("register Qwen GDN compile factor before environment caching")
    files = {"provider": Path(__file__)}
    prepared = None
    tiling = None
    if policy:
        tiling = _getenv(b"AITER_FLA_FORCE_BV")
        if tiling not in (None, b"0", b"auto"):
            raise RuntimeError("Qwen GDN HIP requires the default AITER BV policy")
        if not current_platform.is_rocm() or current_platform.device_name != "hcu":
            raise RuntimeError("Qwen GDN HIP requires the HCU platform")
        prepared = _prepare()
        files = prepared[3]
        from hcu_adapter.bridges.vllm_model_runner import register_model_runner_factory

    digest = hashlib.sha256()
    stamps = []
    for name, path in sorted(files.items()):
        stamp = _stamp(path)
        with path.open("rb") as stream:
            digest.update(name.encode())
            digest.update(hashlib.file_digest(stream, "sha256").digest())
        if _stamp(path) != stamp:
            raise RuntimeError("GDN provider changed while preparing identity")
        stamps.append((path, stamp))
    if _failure:
        _fatal()
    try:
        _policy, _identity, _files = policy, digest.hexdigest(), tuple(stamps)
        _tiling = tiling
        if prepared is not None:
            consumer, recurrence, _bindings, _ = prepared
            setattr(consumer, _H, recurrence)
            _registration = register_model_runner_factory(
                OWNER, matches=_matches, create=_create_runner,
            )
        registry[FACTOR] = compile_factor
        _pid = os.getpid()
        check_health()
    except BaseException as error:
        _fatal(error)


def provider_state():
    check_health()
    return {"enabled": _policy, "model_scope": _model_scope,
            "native_host_calls": _native_calls, "identity": _identity}


def extension_spec():
    return ExtensionSpec(name=OWNER, api_version=1, priority=55,
                         capabilities=frozenset({"qwen-gdn-prefill-hip-h"}),
                         activate=activate, check_health=check_health)
