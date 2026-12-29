# SPDX-License-Identifier: Apache-2.0
"""Opt-in compile-time specialized W4A8 MLS prefill kernel for HY4 Flash.

The installed DeepGEMM wheel only instantiates compile-time templates for
H=5120/IH=2304 and H=6144/IH=2048.  HY4 Flash uses H=1536/IH=1536/TopK=16 and
therefore falls through to the runtime-dimension generic kernel.  This module
binds a separately compiled, SHA-pinned private library whose HY4 template has
already been qualified bit-exact against the installed generic kernel.

The native MLS workspace/preprocess/pending protocol remains unchanged: stage()
still calls the installed preprocess entry point, and launch() uses the
private template only for the exact topology, environment and token range
that were qualified.  Anything else falls back to the installed launcher.
"""
from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import threading

FLAG = 'HCU_HY4_FLASH_MLS_SPECIALIZATION'
LIB_FLAG = 'HCU_HY4_FLASH_MLS_SPECIALIZATION_LIB'
EXPECTED_DEEPGMM = '2.1.0+dtk2610.torch2130.2612181344.g00880b'
EXPECTED_LIB_SHA256 = '958105abd325fd4b9999e21f3a53696de781b1ff3fe70bb29c9875708e9f477a'
EXPECTED_PARAMS_SIZE = 224
GRID = 256
PULL_CTAS = 32
PULL_HOT_CTAS = 48
MIN_TOKENS = 1024
MAX_TOKENS = 131072
HIDDEN = 1536
INTERMEDIATE = 1536
TOP_K = 16
EXPERTS = 512
RANKS = 4
LOCAL_EXPERTS = EXPERTS // RANKS

_LIBRARY_CACHE = {}
_LIBRARY_LOCK = threading.Lock()
_WARNED = set()


def _torch():
    import torch
    return torch


def requested(environ=None):
    env = os.environ if environ is None else environ
    value = env.get(FLAG, '0')
    if value not in ('0', '1'):
        raise RuntimeError(f'{FLAG} must be 0 or 1, got {value!r}')
    return value == '1'


def _env_int(env, name, default):
    raw = env.get(name)
    if raw is None or raw == '':
        return default
    try:
        return int(raw)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f'{name} must be an integer, got {raw!r}') from error


def environment_rejection(environ=None):
    """Return why runtime knobs differ from the qualified defaults, or None."""
    env = os.environ if environ is None else environ
    if env.get('DG_W4A8_MLS', '0') != '1':
        return 'DG_W4A8_MLS must be 1'
    if env.get('W4A8_HANG_FIX', '0') != '0':
        return 'W4A8_HANG_FIX must be 0'
    if _env_int(env, 'DG_W4A8_MLS_FORCE_GENERIC', 0) != 0:
        return 'DG_W4A8_MLS_FORCE_GENERIC is set'
    if _env_int(env, 'DG_W4A8_MLS_GRID', 0) != 0:
        return 'DG_W4A8_MLS_GRID is set'
    if _env_int(env, 'DG_W4A8_MLS_PULL_CTAS', PULL_CTAS) != PULL_CTAS:
        return 'DG_W4A8_MLS_PULL_CTAS differs from qualified default'
    if _env_int(env, 'DG_W4A8_MLS_PULL_HOT_CTAS', PULL_HOT_CTAS) != PULL_HOT_CTAS:
        return 'DG_W4A8_MLS_PULL_HOT_CTAS differs from qualified default'
    if _env_int(env, 'DG_W4A8_MLS_L1_SCHED', 1) != 1:
        return 'DG_W4A8_MLS_L1_SCHED differs from qualified default'
    decode = _env_int(env, 'DG_W4A8_MLS_DECODE', -1)
    if decode not in (-1, 0):
        return 'DG_W4A8_MLS_DECODE selects a non-prefill path'
    bf16 = _env_int(env, 'DG_W4A8_MLS_DECODE_BF16', -1)
    if decode != 0 and bf16 not in (-1, 0):
        return 'DG_W4A8_MLS_DECODE_BF16 selects BF16 decode'
    if env.get('DG_W4A8_MLS_CACHED_COMBINE', '0') == '1':
        return 'DG_W4A8_MLS_CACHED_COMBINE is not qualified'
    return None


def _tensor_reason(name, tensor, dtype, shape, torch, *, need_ptr=True):
    try:
        if tensor is None:
            return f'{name} is missing'
        if getattr(tensor, 'dtype', None) != dtype:
            return f'{name} dtype mismatch'
        if tuple(getattr(tensor, 'shape', ())) != shape:
            return f'{name} shape mismatch'
        if getattr(tensor, 'is_cuda', False) is not True:
            return f'{name} is not CUDA'
        contiguous = getattr(tensor, 'is_contiguous', None)
        if not callable(contiguous) or not contiguous():
            return f'{name} is not contiguous'
        if need_ptr:
            data_ptr = getattr(tensor, 'data_ptr', None)
            if not callable(data_ptr) or int(data_ptr()) == 0:
                return f'{name} has no CUDA pointer'
    except Exception as error:
        return f'{name} validation failed: {error}'
    return None


def validate_geometry(owner, *, torch_module=None):
    """Validate the exact HY4 topology/weights and return (fields, reason)."""
    torch = torch_module or _torch()
    try:
        buffer = getattr(owner, 'buffer', None)
        if buffer is None:
            return None, 'owner has no buffer'
        mls = getattr(buffer, '_w4a8_mls', None)
        if mls is None:
            return None, 'buffer has no W4A8 MLS workspace'
        owner_fn = getattr(mls, 'owner', None)
        if not callable(owner_fn) or owner_fn() is not buffer:
            return None, 'MLS workspace does not belong to this buffer'
        if getattr(buffer, 'mode', None) != 'w4a8' or getattr(buffer, 'quant_mode', None) != 'w4a8':
            return None, 'buffer is not W4A8'
        if getattr(buffer, 'num_experts', None) != EXPERTS:
            return None, 'buffer expert count mismatch'
        if getattr(buffer, 'num_topk', None) != TOP_K:
            return None, 'buffer topk mismatch'
        if getattr(buffer, 'hidden', None) != HIDDEN:
            return None, 'buffer hidden mismatch'
        if getattr(buffer, 'intermediate_hidden', None) != INTERMEDIATE:
            return None, 'buffer intermediate mismatch'
        if bool(getattr(buffer, 'decode', True)):
            return None, 'buffer decode layout is enabled'
        t_max = getattr(buffer, 'num_max_tokens_per_rank', None)
        if type(t_max) is not int or not (MIN_TOKENS <= t_max <= MAX_TOKENS):
            return None, f'buffer token capacity {t_max!r} outside qualified range'
        if getattr(mls, 'peer_memory_mode', None) != 'ipc':
            return None, 'MLS peer memory mode is not ipc'
        if getattr(mls, 'ranks', None) != RANKS:
            return None, 'MLS rank count mismatch'
        rank = getattr(mls, 'rank', None)
        if type(rank) is not int or not (0 <= rank < RANKS):
            return None, f'MLS rank {rank!r} is invalid'
        if bool(getattr(mls, 'pending', False)):
            return None, 'MLS workspace already has a pending launch'

        moe = getattr(owner, 'moe_config', None)
        if moe is None:
            return None, 'owner has no moe_config'
        for attr, expected in (
            ('experts_per_token', TOP_K),
            ('hidden_dim', HIDDEN),
            ('intermediate_size_per_partition', INTERMEDIATE),
        ):
            if getattr(moe, attr, None) != expected:
                return None, f'moe_config.{attr} mismatch'
        if getattr(moe, 'num_local_experts', LOCAL_EXPERTS) != LOCAL_EXPERTS:
            return None, 'moe_config.num_local_experts mismatch'

        quant = getattr(owner, 'quant_config', None)
        clamp = getattr(quant, 'gemm1_clamp_limit', None)
        try:
            if clamp is None or float(clamp) != 10.0:
                return None, f'clamp limit {clamp!r} is not 10.0'
        except (TypeError, ValueError):
            return None, f'clamp limit {clamp!r} is invalid'

        l1 = getattr(owner, 'l1', None)
        l2 = getattr(owner, 'l2', None)
        if not isinstance(l1, (tuple, list)) or len(l1) != 2:
            return None, 'owner.l1 is not a (weight, scale) pair'
        if not isinstance(l2, (tuple, list)) or len(l2) != 2:
            return None, 'owner.l2 is not a (weight, scale) pair'
        w13, s13 = l1
        w2, s2 = l2
        for name, tensor, dtype, shape in (
            ('w13', w13, torch.int8, (LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2, 1, 1)),
            ('w2', w2, torch.int8, (LOCAL_EXPERTS, HIDDEN, INTERMEDIATE // 2, 1, 1)),
            ('s13', s13, torch.float32, (LOCAL_EXPERTS, 2 * INTERMEDIATE)),
            ('s2', s2, torch.float32, (LOCAL_EXPERTS, HIDDEN)),
        ):
            reason = _tensor_reason(name, tensor, dtype, shape, torch)
            if reason is not None:
                return None, reason

        local = getattr(mls, 'local_buffer', None)
        # local_buffer size is implementation-defined; validate device, contiguity and pointer.
        if local is None:
            return None, 'MLS local_buffer is missing'
        if getattr(local, 'is_cuda', False) is not True:
            return None, 'MLS local_buffer is not CUDA'
        contiguous = getattr(local, 'is_contiguous', None)
        if not callable(contiguous) or not contiguous():
            return None, 'MLS local_buffer is not contiguous'
        data_ptr = getattr(local, 'data_ptr', None)
        if not callable(data_ptr):
            return None, 'MLS local_buffer has no data_ptr'
        local_ptr = int(data_ptr())
        if local_ptr == 0:
            return None, 'MLS local_buffer has no CUDA pointer'
        declared = getattr(mls, 'local_ptr', None)
        if declared is None or int(declared) != local_ptr:
            return None, 'MLS local_ptr does not match local_buffer'
    except Exception as error:
        return None, f'geometry validation failed: {error}'

    fields = dict(
        mls=mls, local_buffer=local, local_ptr=local_ptr, t_max=t_max, rank=rank,
        w13=w13, w2=w2, s13=s13, s2=s2, buffer=buffer,
    )
    return fields, None


def clear_cache():
    with _LIBRARY_LOCK:
        _LIBRARY_CACHE.clear()


def load_library(path, *, cdll_factory=None):
    """Load and verify the SHA-pinned private library, caching by path+digest."""
    resolved = Path(path).resolve()
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    if digest != EXPECTED_LIB_SHA256:
        raise RuntimeError(
            f'HY4 MLS specialization library SHA mismatch: {digest} != {EXPECTED_LIB_SHA256}')
    key = (str(resolved), digest)
    with _LIBRARY_LOCK:
        cached = _LIBRARY_CACHE.get(key)
        if cached is not None:
            return cached
    library = (cdll_factory or ctypes.CDLL)(str(resolved))
    try:
        launch = library.hy4_mls_private_launch
        params_size = library.hy4_mls_params_size
    except AttributeError as error:
        raise RuntimeError('HY4 MLS specialization library symbols are missing') from error
    launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_void_p, ctypes.c_int,
    ]
    launch.restype = ctypes.c_int
    params_size.argtypes = []
    params_size.restype = ctypes.c_size_t
    size = int(params_size())
    if size != EXPECTED_PARAMS_SIZE:
        raise RuntimeError(
            f'HY4 MLS specialization params size mismatch: {size} != {EXPECTED_PARAMS_SIZE}')
    with _LIBRARY_LOCK:
        _LIBRARY_CACHE[key] = (launch, size)
    return launch, size


def _version():
    return importlib.metadata.version('deepgemm')


def bind(owner, *, environ=None, loader=None, torch_module=None, version_fn=None):
    """Return (spec, reason).  Disabled -> (None, None); gated -> (None, reason)."""
    env = os.environ if environ is None else environ
    if not requested(env):
        return None, None
    reason = environment_rejection(env)
    if reason is not None:
        return None, reason
    lib_path = env.get(LIB_FLAG)
    if not lib_path:
        raise RuntimeError(f'{FLAG}=1 requires {LIB_FLAG}')
    actual_version = (version_fn or _version)()
    if actual_version != EXPECTED_DEEPGMM:
        raise RuntimeError(
            f'HY4 MLS specialization requires deepgemm {EXPECTED_DEEPGMM}, got {actual_version}')
    fields, reason = validate_geometry(owner, torch_module=torch_module)
    if fields is None:
        return None, reason
    loaded = (loader or load_library)(lib_path)
    if isinstance(loaded, tuple):
        launch_fn = loaded[0]
    else:
        launch_fn = getattr(loaded, 'hy4_mls_private_launch', None)
        if launch_fn is None:
            raise RuntimeError('HY4 MLS specialization loader returned no launcher')
    spec = dict(fields)
    spec['launch'] = launch_fn
    return spec, None


def warn_once(reason):
    if reason in _WARNED:
        return
    _WARNED.add(reason)
    print(f'HY4 Flash MLS specialization fallback: {reason}', flush=True)


def launch(spec, output, mls, clamp_limit, *, torch_module=None):
    """Try the qualified specialized template; return False for native fallback."""
    try:
        clamp = float(clamp_limit)
    except (TypeError, ValueError) as error:
        raise RuntimeError('activation_clamp must be >= 0') from error
    if not (clamp >= 0.0) or math.isnan(clamp):
        raise RuntimeError('activation_clamp must be >= 0')

    shape = getattr(output, 'shape', None)
    try:
        if shape is None or len(shape) < 1:
            return False
        T = int(shape[0])
    except (TypeError, ValueError):
        return False
    if T < MIN_TOKENS or T > spec['t_max']:
        return False
    if clamp != 10.0:
        return False
    if mls is not spec['mls']:
        return False
    torch = torch_module or _torch()
    try:
        if tuple(shape) != (T, HIDDEN):
            return False
        if getattr(output, 'dtype', None) != torch.bfloat16:
            return False
        if getattr(output, 'is_cuda', False) is not True:
            return False
        contiguous = getattr(output, 'is_contiguous', None)
        if not callable(contiguous) or not contiguous():
            return False
        data_ptr = getattr(output, 'data_ptr', None)
        if not callable(data_ptr):
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
    except Exception:
        return False
    if not getattr(mls, 'pending', False):
        raise RuntimeError(
            "Call mega_moe_preprocess(mode='w4a8') before fp8_mega_moe(mode='w4a8')")
    stream = torch.cuda.current_stream().cuda_stream
    if stream != getattr(mls, 'pending_stream', None):
        raise RuntimeError('W4A8 MLS preprocess and launch must use the same CUDA stream')

    rc = spec['launch'](
        int(data_ptr()),
        int(spec['w13'].data_ptr()),
        int(spec['w2'].data_ptr()),
        int(spec['s13'].data_ptr()),
        int(spec['s2'].data_ptr()),
        int(spec['local_ptr']),
        T, int(spec['t_max']), int(spec['rank']),
        GRID, PULL_CTAS, PULL_HOT_CTAS,
        float(clamp), int(stream), 1,
    )
    if int(rc) != 0:
        raise RuntimeError(f'HY4 MLS specialized launch failed: hipGetLastError={int(rc)}')
    mls.pending = False
    mls.pending_stream = None
    return True


__all__ = [
    'FLAG', 'LIB_FLAG', 'EXPECTED_DEEPGMM', 'EXPECTED_LIB_SHA256',
    'EXPECTED_PARAMS_SIZE', 'GRID', 'PULL_CTAS', 'PULL_HOT_CTAS',
    'MIN_TOKENS', 'MAX_TOKENS', 'requested', 'environment_rejection',
    'validate_geometry', 'load_library', 'bind', 'launch', 'warn_once',
    'clear_cache',
]
