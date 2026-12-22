"""Scoped v0.28 BoltOps whole-call fallback for MiniMax M2.5 INT8 EP8."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from importlib import import_module
from importlib.machinery import NamespaceLoader, PathFinder, SourceFileLoader, SourcelessFileLoader
from importlib.util import MAGIC_NUMBER, cache_from_source, find_spec
import inspect
import logging
import os
from pathlib import Path
import stat
import sys
from threading import RLock
from types import CodeType, MappingProxyType, UnionType
from typing import Union, get_args, get_origin
from weakref import WeakSet, ref

import torch

from ..environment import optional_custom_ops_allowed
from .int8_identity import FrozenFiles


_MODULE = 'boltops.fused_moe.triton.fused_moe'
_ACTIVE = WeakSet()
_BIND_LOCK = RLock()
_DISCOVERY_LOCK = RLock()
_FAILED_IDENTITY = None
_VERIFIED_CACHES = {}
# Values passed by _triton_fallback on the symmetric, dynamic INT8 EP8 path.
# A '?' here means that we actually pass None, so nullability is mandatory.
_BASE_TYPES = {
    **dict.fromkeys(('hidden_states', 'w1', 'w2', 'topk_weights', 'topk_ids',
                     'expert_map', 'w1_scale', 'w2_scale'), 'Tensor'),
    **dict.fromkeys(('apply_router_weight_on_input', 'use_fp8_w8a8', 'use_int8_w8a8',
                     'use_int8_w8a16', 'use_int4_w4a16', 'per_channel_quant'), 'bool'),
    **dict.fromkeys(('w1_zp', 'w2_zp', 'a1_scale', 'a2_scale'), 'Tensor?'),
    'activation': 'str',
    'global_num_experts': 'int',
    'block_shape': 'int[]?',
}
_ARGUMENTS = frozenset(_BASE_TYPES)
_OPTIONAL_ARGUMENTS = {
    'output_dtype': None, 'inplace': False, 'is_gated': None, 'b1': None,
    'b2': None, 'use_int4_w4a8': False, 'no_combine': False,
    'routed_scaling_factor': 1.0, 'gemm1_alpha': None, 'gemm1_limit': None,
    'activation_situ_beta': None, 'activation_situ_linear_beta': None,
    'use_mxfp4_w4a8': False, 'use_ue8m0': False, 'use_mxfp8': False,
    'gemm1_beta': None,
}


def _package_root():
    try:
        specification = find_spec('boltops')
    except (ImportError, ValueError):
        return None
    locations = specification.submodule_search_locations if specification else None
    if locations is None or len(locations) != 1:
        return None
    root = Path(next(iter(locations))).absolute()
    return root if root.is_dir() else None


def _package_files(root):
    # Path.rglob may silently skip an unreadable subtree. Propagate enumeration
    # and stat failures to the optional provider's existing isolation boundary.
    suffixes = ('.py', '.so', '.co', '.hsaco', '.csv', '.json',
                '.c', '.cpp', '.cu', '.hip', '.h', '.hpp', '.cuh', '.S')
    files = {}
    pending = [(root, ())]
    while pending:
        directory, parents = pending.pop()
        info = directory.stat()
        target = info.st_dev, info.st_ino
        if target in parents:
            raise RuntimeError('BoltOps package contains a directory cycle')
        with os.scandir(directory) as entries:
            for entry in entries:
                mode = entry.stat().st_mode
                if stat.S_ISDIR(mode):
                    pending.append((Path(entry.path), (*parents, target)))
                elif stat.S_ISREG(mode) and entry.name.endswith('.pyc'):
                    # A standalone helper.pyc or package/__init__.pyc can be
                    # imported without any of the source files we fingerprint.
                    path = Path(entry.path)
                    if '.' not in path.stem and not path.with_suffix('.py').exists():
                        with path.open('rb') as stream:
                            if stream.read(len(MAGIC_NUMBER)) == MAGIC_NUMBER:
                                raise RuntimeError(f'BoltOps requires Python source for {path}')
                elif stat.S_ISREG(mode) and entry.name.endswith(suffixes):
                    path = Path(entry.path)
                    files['boltops/' + str(path.relative_to(root))] = path
    return MappingProxyType(files)


def _reject_unverified_imports(identity=None):
    # Cached modules bypass meta_path. An inactive, previously bound model
    # may have left verified Python modules in this process.
    for name, module in sys.modules.copy().items():
        if module is None or not (name == 'boltops' or name.startswith('boltops.')):
            continue
        loader = getattr(module, '__loader__', None)
        if (identity is not None and isinstance(loader, _FrozenSourceLoader)
                and loader.identity is identity and loader.pid == os.getpid()):
            continue
        if (identity is not None and isinstance(loader, _FrozenNamespaceLoader)
                and loader.owns(name, module, identity)):
            continue
        raise RuntimeError(f'{name} already imported before verified BoltOps binding')


def _capture_package():
    root = _package_root()
    if root is None:
        return None, MappingProxyType({}), None
    files = _package_files(root)
    identity = FrozenFiles.capture(files) if files else None
    if identity is not None:
        identity.validate()
        _reject_unverified_imports()
    return root, files, identity


def _discovery():
    # Concurrent cache misses can capture equal but distinct identities. Lock
    # around both lookup and publication, not the subsequent vendor imports.
    with _DISCOVERY_LOCK:
        return _cached_discovery()


@cache
def _cached_discovery():
    """Freeze success or failure before publishing the shared INT8 backend."""
    if not optional_custom_ops_allowed():
        return None, MappingProxyType({}), None
    try:
        return _capture_package()
    except (OSError, RuntimeError) as error:
        logging.getLogger(__name__).warning(
            'MiniMax BoltOps fallback unavailable at INT8 registration: %s', error)
        return None, MappingProxyType({}), None


def identity_files():
    return _discovery()[1]


def include_optional_identity(base):
    identity = _discovery()[2]
    return base if identity is None else base.with_optional_digest(identity)


def _validate_identity(identity):
    try:
        # FrozenFiles only reopens known paths. A newly installed helper or
        # tuning file can change a lazy import without changing any old bytes.
        root, files, frozen = _discovery()
        if (identity is not frozen or root is None or root != _package_root()
                or files != _package_files(root)):
            raise RuntimeError('BoltOps package file list changed')
        identity.validate()
    except (OSError, RuntimeError) as error:
        raise RuntimeError('MiniMax INT8 EP8 requires unchanged, readable BoltOps files; '
                           'restart the process') from error
    _validate_bytecode(files, identity)


class _ReadOnlyLoader(SourceFileLoader):
    def __init__(self, source, cache_path, payload):
        super().__init__(source.stem, str(source))
        self.cache_path = cache_path
        self.payload = payload

    def get_data(self, path):
        # Verify the exact payload that we hashed, even if the file moves.
        return self.payload if path == self.cache_path else super().get_data(path)

    def set_data(self, path, data, **kwargs):
        # Probing an expired cache must not rewrite the vendor installation.
        pass


def _validate_bytecode(files, identity):
    # Let this interpreter decide which cache it would actually execute.
    # Timestamp-valid and unchecked hash caches can both hide older code.
    for source in files.values():
        if source.suffix != '.py':
            continue
        path = str(source)
        try:
            try:
                cache_path = cache_from_source(path)
                payload = Path(cache_path).read_bytes()
            except FileNotFoundError:
                continue
            # The source digest was revalidated above. Its timestamp also
            # affects cache selection, even if the source bytes are identical.
            stamp = identity.digest, source.stat().st_mtime_ns, sha256(payload).digest()
            if _VERIFIED_CACHES.get(path) == stamp:
                continue
            loader = _ReadOnlyLoader(source, cache_path, payload)
            selected = loader.get_code(loader.name)
            expected = loader.source_to_code(source.read_bytes(), path)
        except (OSError, ImportError, EOFError, ValueError, TypeError, SyntaxError) as error:
            raise RuntimeError(f'Cannot verify BoltOps bytecode for {source}') from error
        if selected != expected:
            raise RuntimeError(f'BoltOps bytecode differs from {source}. '
                               'Rebuild the package cache and restart the process.')
        _VERIFIED_CACHES[path] = stamp


def _live_identity():
    for fallback in _ACTIVE:
        if fallback.pid == os.getpid():
            return fallback.identity
    return None


class _FrozenSourceLoader(SourceFileLoader):
    """Lazy helpers must execute the same bytes used to form the compile key."""

    def __init__(self, name, path, identity):
        super().__init__(name, path)
        self.identity = identity
        self.pid = os.getpid()

    def get_code(self, fullname):
        global _FAILED_IDENTITY
        _require_healthy(self.identity)
        source = self.get_data(self.path)
        expected = next((digest for path, _, digest in self.identity.stamps
                         if path == self.path), None)
        if sha256(source).hexdigest() != expected:
            _FAILED_IDENTITY = (os.getpid(), self.identity)
            raise RuntimeError(f'BoltOps source changed or was not registered: {self.path}')
        # Never reopen a cache that could have changed since the last check.
        return self.source_to_code(source, self.path)


class _FrozenNamespaceLoader(NamespaceLoader):
    def __init__(self, spec, identity):
        locations = spec.submodule_search_locations
        root = _discovery()[0]
        expected = root.joinpath(*spec.name.split('.')[1:])
        if len(locations) != 1 or Path(locations[0]).absolute() != expected:
            raise RuntimeError(f'BoltOps namespace outside frozen package: {spec.name}')
        super().__init__(spec.name, locations, PathFinder.find_spec)
        self.spec = spec
        self.location = locations[0]
        self.identity = identity
        self.pid = os.getpid()

    def exec_module(self, module):
        super().exec_module(module)
        self.module = ref(module)

    def owns(self, name, module, identity):
        return (self.identity is identity and self.pid == os.getpid()
                and self.module() is module and module.__spec__ is self.spec
                and self.spec.name == name and self.spec.loader is self
                and module.__path__ is self.spec.submodule_search_locations
                and tuple(module.__path__) == (self.location,))


class _LazyImports:
    def __init__(self):
        self.lock = RLock()
        self.users = 0
        self.binding = None
        self.installed_here = False

    def find_spec(self, fullname, path=None, target=None):
        global _FAILED_IDENTITY
        if fullname != 'boltops' and not fullname.startswith('boltops.'):
            return None
        identity = self.binding or _live_identity()
        if identity is None:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None:
            return None
        if spec.loader is None and spec.submodule_search_locations is not None:
            spec.loader = _FrozenNamespaceLoader(spec, identity)
            return spec
        if isinstance(spec.loader, SourcelessFileLoader):
            _FAILED_IDENTITY = (os.getpid(), identity)
            raise RuntimeError(f'BoltOps requires Python source for {fullname}')
        if isinstance(spec.loader, SourceFileLoader):
            spec.loader = _FrozenSourceLoader(fullname, str(Path(spec.origin).absolute()), identity)
            return spec
        return None


_LAZY_IMPORTS = _LazyImports()


def _identity_failed(identity):
    failure = _FAILED_IDENTITY
    return failure is not None and failure[0] == os.getpid() and failure[1] is identity


def _require_healthy(identity):
    if _identity_failed(identity):
        raise RuntimeError('MiniMax BoltOps identity check failed; restart the process')


def active_identity_healthy():
    """Remember a failed content check for every layer using this package."""
    global _FAILED_IDENTITY
    identity = _live_identity()
    if identity is None:
        return True
    if _identity_failed(identity):
        return False
    try:
        if _LAZY_IMPORTS not in sys.meta_path:
            raise RuntimeError('BoltOps lazy import guard was removed')
        _validate_identity(identity)
    except RuntimeError as error:
        _FAILED_IDENTITY = (os.getpid(), identity)
        logging.getLogger(__name__).error('%s', str(error))
        return False
    return True


@contextmanager
def _verified_imports(identity):
    # Registration and preflight can overlap and exit in either order.
    # Never hold the state lock across imports (or acquire _BIND_LOCK here).
    guard = _LAZY_IMPORTS
    with guard.lock:
        if any(item is not None and item is not identity
               for item in (guard.binding, _live_identity())):
            raise RuntimeError('MiniMax conflicting BoltOps identity; restart the process')
        if not guard.users:
            guard.binding = identity
            guard.installed_here = guard not in sys.meta_path
            if guard.installed_here:
                sys.meta_path.insert(0, guard)
        elif guard not in sys.meta_path:
            raise RuntimeError('BoltOps lazy import guard was removed')
        guard.users += 1
    try:
        yield
    finally:
        with guard.lock:
            guard.users -= 1
            if not guard.users:
                guard.binding = None
                if guard.installed_here and _live_identity() is None and guard in sys.meta_path:
                    sys.meta_path.remove(guard)
                guard.installed_here = False


@contextmanager
def verified_imports():
    """Verify vendor modules that INT8 registration itself imports."""
    identity = _discovery()[2]
    if identity is None:
        yield
        return
    _require_healthy(identity)
    with _verified_imports(identity):
        yield


def target_geometry(config, architecture):
    parallel = config.moe_parallel_config
    geometry = (config.num_experts, config.num_logical_experts,
                config.num_local_experts, config.hidden_dim,
                config.intermediate_size_per_partition, config.experts_per_token)
    return (
        architecture == 'gfx936' and config.in_dtype == torch.bfloat16
        and geometry == (256, 256, 32, 3072, 1536, 8)
        and parallel.use_ep and parallel.ep_size == 8 and parallel.tp_size == 1
        and parallel.dp_size == 1 and parallel.pcp_size == 1
        and not parallel.is_sequence_parallel and not parallel.enable_eplb
        and not parallel.use_passthrough_all2all
    )


def enabled_for_model(hf_config):
    if not optional_custom_ops_allowed() or getattr(hf_config, 'model_type', None) != 'minimax_m2':
        return False
    enabled = getattr(hf_config, 'minimax_int8_boltops_fallback', True)
    if not isinstance(enabled, bool):
        raise ValueError('minimax_int8_boltops_fallback must be a boolean')
    return enabled


def _only_dispatcher():
    packet = torch.ops.boltops.fused_experts_impl
    # torch_guard invokes the packet. Overload resolution can select a different
    # schema (and coerce an integer expert count to bool) before trying default.
    if packet.overloads() != ['default']:
        raise RuntimeError('BoltOps fused_experts_impl requires exactly the default overload')
    return packet.default


def _guard_signature(function):
    # functools.wraps copies __module__ from the decorated entry. The actual
    # globals, code object and closure still have to belong to torch_guard.
    if function.__globals__.get('__name__') != 'boltops.utility.torch_guard':
        raise RuntimeError('BoltOps fused_experts_impl has an unsupported ABI wrapper')
    guard = import_module('boltops.utility.torch_guard')

    def nested_codes(code):
        for constant in code.co_consts:
            if isinstance(constant, CodeType):
                yield constant
                yield from nested_codes(constant)

    codes = [code for code in nested_codes(guard.torch_compile_guard.__code__)
             if code.co_name == 'wrapper_custom']
    if (len(codes) != 1 or getattr(function, '__code__', None) is not codes[0]
            or function.__globals__ is not guard.__dict__):
        raise RuntimeError('BoltOps fused_experts_impl has an unsupported ABI wrapper')
    closure = inspect.getclosurevars(function).nonlocals
    if (closure.get('loadName') != 'fused_experts_impl'
            or closure.get('input_is_tensor') is not True
            or closure.get('return_non_tensor') is not False
            or closure.get('torch') is not torch):
        raise RuntimeError('BoltOps fused_experts_impl has an unsupported dispatch wrapper')
    dispatcher = _only_dispatcher()
    schema = dispatcher._schema
    if schema.name != 'boltops::fused_experts_impl':
        raise RuntimeError('BoltOps fused_experts_impl has an unsupported dispatcher schema')
    if len(schema.returns) != 1 or schema.returns[0].type.kind() != 'TensorType':
        raise RuntimeError('BoltOps fused_experts_impl must return a single Tensor')
    signature = inspect.Signature([
        inspect.Parameter(argument.name,
            inspect.Parameter.KEYWORD_ONLY if argument.kwarg_only
            else inspect.Parameter.POSITIONAL_OR_KEYWORD,
            # The erased dispatcher type also reports ScalarType as int.
            annotation=getattr(argument, 'real_type', argument.type),
            default=argument.default_value if argument.has_default_value()
            else inspect.Parameter.empty)
        for argument in schema.arguments
    ])
    return signature, dispatcher


def _dispatcher_type(annotation):
    kind = annotation.kind()
    if kind == 'OptionalType':
        return _dispatcher_type(annotation.getElementType()) + '?'
    if kind == 'ListType':
        return _dispatcher_type(annotation.getElementType()) + '[]'
    if kind in ('IntType', 'SymIntType'):
        return 'int'
    return {'TensorType': 'Tensor', 'StringType': 'str', 'BoolType': 'bool'}.get(
        kind, str(annotation))


def _check_dispatcher_arguments(parameters):
    # Signature.bind checks names only. Torch can silently coerce 256 to True
    # for a bool global_num_experts, so check before a graph or first ASM miss.
    for name, expected in _BASE_TYPES.items():
        actual = _dispatcher_type(parameters[name].annotation)
        accepted = (expected,) if expected.endswith('?') else (expected, expected + '?')
        if actual in accepted:
            continue
        raise RuntimeError(
            f'BoltOps fused_experts_impl has an unsupported type for {name}: '
            f'expected {" or ".join(accepted)}, got {actual}'
        )


def _deferred_option_type(annotation):
    # Never evaluate vendor annotations or import their forward references.
    if annotation.startswith(('Union[', 'typing.Union[')) and annotation.endswith(']'):
        members = [part.strip() for part in annotation.split('[', 1)[1][:-1].split(',')]
        if len(members) != 2 or members.count('None') != 1:
            return None
        members.remove('None')
        annotation = f'Optional[{members[0]}]'
    for name, scalar in (('bool', bool), ('float', float),
                         ('Tensor', torch.Tensor), ('torch.Tensor', torch.Tensor),
                         ('torch.dtype', torch.dtype)):
        if annotation == name:
            return scalar
        if annotation in (f'Optional[{name}]', f'typing.Optional[{name}]',
                          f'{name} | None', f'None | {name}',
                          f'{name}|None', f'None|{name}'):
            return scalar | None
    return None


def _accepts_option(parameter, value, *, dispatcher):
    annotation = parameter.annotation
    if dispatcher:
        optional = annotation.kind() == 'OptionalType'
        if value is None:
            return optional
        scalar = annotation.getElementType() if optional else annotation
        return scalar.kind() == ('BoolType' if isinstance(value, bool) else 'FloatType')
    if annotation is inspect.Parameter.empty:
        return value is not None or parameter.default is None
    if isinstance(annotation, str):
        annotation = _deferred_option_type(annotation.strip())
    if get_origin(annotation) in (Union, UnionType):
        return type(value) in get_args(annotation)
    return annotation is type(value)


def _validated_entry(function):
    if not callable(function):
        raise RuntimeError('BoltOps fused_experts_impl is not callable')
    if not inspect.isfunction(function):
        raise RuntimeError('BoltOps fused_experts_impl has an unsupported ABI wrapper')
    # inspect.signature follows __wrapped__ and also honors __signature__ even
    # with follow_wrapped=False. Classify the executing code before inspection.
    if function.__code__.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS):
        signature, dispatcher = _guard_signature(function)
    else:
        dispatcher = None
        if getattr(function, '__signature__', None) is not None:
            raise RuntimeError('BoltOps fused_experts_impl has an unsupported ABI signature override')
        signature = inspect.signature(function, follow_wrapped=False)
    parameters = signature.parameters
    if not _ARGUMENTS.issubset(parameters) or not set(parameters).issubset(
        _ARGUMENTS | _OPTIONAL_ARGUMENTS.keys()
    ) or any(parameter.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
             for parameter in parameters.values()):
        raise RuntimeError('BoltOps fused_experts_impl has an unsupported ABI')
    try:
        signature.bind(**dict.fromkeys(_ARGUMENTS))
    except TypeError as error:
        raise RuntimeError('BoltOps fused_experts_impl requires unsupported arguments') from error
    if dispatcher is not None:
        _check_dispatcher_arguments(parameters)
    options = {}
    for name, value in _OPTIONAL_ARGUMENTS.items():
        if name not in parameters:
            continue
        if not _accepts_option(parameters[name], value, dispatcher=dispatcher is not None):
            raise RuntimeError(f'BoltOps fused_experts_impl has an unsupported type for {name}')
        options[name] = value
    return MappingProxyType(options), dispatcher


def validate_abi(function):
    return _validated_entry(function)[0]


@dataclass(frozen=True, eq=False)
class PreparedFallback:
    module: object
    function: object
    pid: int
    options: MappingProxyType
    identity: FrozenFiles | None = None
    dispatcher: object | None = None

    def __call__(self, **arguments):
        if (self.pid != os.getpid() or sys.modules.get(_MODULE) is not self.module
                or self.module.fused_experts_impl is not self.function):
            raise RuntimeError('MiniMax BoltOps fallback owner changed; restart the process')
        if self.dispatcher is not None and _only_dispatcher() is not self.dispatcher:
            raise RuntimeError('MiniMax BoltOps dispatcher changed; restart the process')
        if self.identity is not None:
            _require_healthy(self.identity)
            self.identity.validate_paths()
        hidden = arguments['hidden_states']
        expected = hidden.shape, hidden.dtype, hidden.device
        result = self.function(**arguments, **self.options)
        # copy_ would silently broadcast a single token or convert the dtype.
        if not isinstance(result, torch.Tensor) or (result.shape, result.dtype, result.device) != expected:
            raise RuntimeError('MiniMax BoltOps output must match hidden_states shape, dtype and device')
        return result


def prepare():
    with _BIND_LOCK:
        return _prepare_locked()


def _prepare_locked():
    root, files, identity = _discovery()
    if identity is None or root is None:
        raise RuntimeError('MiniMax INT8 EP8 requires one readable, stable BoltOps package '
                           'directory at INT8 registration; restart in a fresh process '
                           'and register INT8 before importing BoltOps')
    _require_healthy(identity)
    if root != _package_root():
        raise RuntimeError('MiniMax BoltOps package changed; restart the process')
    live = next((item for item in _ACTIVE if item.pid == os.getpid()), None)
    if live is not None:
        if (live.identity is not identity or _LAZY_IMPORTS not in sys.meta_path
                or sys.modules.get(_MODULE) is not live.module
                or getattr(live.module, 'fused_experts_impl', None) is not live.function):
            raise RuntimeError('MiniMax BoltOps fallback owner changed; restart the process')
        return _bind_entry(root, files, identity)

    # Registration and expert construction can be far apart. Install the
    # source guard before checking for intervening imports, including __init__.
    _validate_identity(identity)
    with _verified_imports(identity):
        _reject_unverified_imports(identity)
        return _bind_entry(root, files, identity)


def _bind_entry(root, files, identity):
    try:
        module = import_module(_MODULE)
    except ImportError as error:
        raise RuntimeError('MiniMax INT8 EP8 requires the v0.28-compatible BoltOps fallback') from error
    source = Path(module.__file__).absolute() if getattr(module, '__file__', None) else None
    if source is None or not source.is_relative_to(root) or files.get(
            'boltops/' + str(source.relative_to(root))) != source:
        raise RuntimeError('MiniMax BoltOps entry is outside the frozen INT8 identity')
    function = getattr(module, 'fused_experts_impl', None)
    options, dispatcher = _validated_entry(function)
    from vllm.logger import init_logger

    init_logger('vllm.' + __name__).log(
        logging.INFO,
        'MiniMax INT8 EP8 fallback prepared: provider=BoltOps entry=%s file=%s '
        'scope=minimax_m2,gfx936,E256/local32,H3072,I1536,top8',
        _MODULE + '.fused_experts_impl', module.__file__,
    )
    prepared = PreparedFallback(module, function, os.getpid(), options, identity, dispatcher)
    _ACTIVE.add(prepared)
    return prepared
