# SPDX-License-Identifier: Apache-2.0
"""Framework-free discovery and public OOT publication of an opt-in indexer."""
from __future__ import annotations

from .adapter_api import adapter_module as _adapter_module

import os
from threading import RLock

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .dsv41_activation import _require_release
from .environment import _flag
fp4_policy = _adapter_module('fp4_indexer')
fp4_applicable = _adapter_module('fp4_indexer').applicable
fp4_selected = _adapter_module('fp4_indexer').selected

_state = None
_failure = None
_publishing = False
_lock = RLock()
_FLAG = 'VLLM_HCU_DSV41_FP8_INDEXER_REFERENCE'
_FACTOR = 'VLLM_HCU_DAS_V41_INDEXER_REFERENCE'


def _fork():
    global _lock, _failure
    _lock = RLock()
    if _publishing and _failure is None:
        _failure = 'fork inherited incomplete V41 indexer publication'


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_fork)


def _is_hcu():
    from vllm.platforms import current_platform
    return current_platform.is_rocm() and current_platform.device_name == 'hcu'


def _digest_paths():
    """Files whose bytes the FP4 branch pins as its implementation contract.

    The FP4 branch executes through the adapter-owned indexer base, so its
    source is part of the pinned contract, not just the plugin's. The adapter
    Triton module is included because the GPU FP4 path reaches its scorer and
    indexing kernels; leaving it out meant a changed kernel kept the old digest.
    """
    from pathlib import Path
    v41_fp8_indexer = _adapter_module('v41_fp8_indexer')
    triton = _adapter_module('v41_fp8_indexer_triton')
    from hcu_adapter import kernels

    kernel_dir = Path(kernels.__file__).resolve().parent
    # Older Adapter wheels can lack either optional projection. Pin any
    # installed source without making it a prerequisite for native fallback.
    optional = (kernel_dir / 'compressor_gemm_triton.py',
                kernel_dir / 'qkv_norm_token_fp8_triton.py')
    return (
        Path(__file__).with_name('fp4_indexer.py'),
        Path(__file__).with_name('wo_a_layout.py'),
        Path(__file__).with_name('qkv_split.py'),
        Path(__file__).with_name('qnorm_token_int8.py'),
        Path(__file__).with_name('dspark_post.py'),
        Path(__file__).with_name('fp4_indexer_lightop.py'),
        Path(__file__).with_name('fp4_rowgroup.py'),
        Path(__file__).with_name('fp4_workspace.py'),
        Path(__file__).with_name('v41_indexer.py'),
        Path(v41_fp8_indexer.__file__),
        Path(triton.__file__),
        kernel_dir / 'fp4_staging_triton.py',
        kernel_dir / 'indexer_live_mask_triton.py',
        kernel_dir / 'indexer_topk_lightop.py',
        kernel_dir / 'indexer_topk_post_triton.py',
        *(path for path in optional if path.is_file()),
    )


def _digest_signature():
    """Check pinned file metadata at lifecycle boundaries before rehashing."""
    signature = []
    for path in _digest_paths():
        stat = path.stat()
        signature.append((str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(signature)


def _compute_digest():
    import hashlib
    from .qkv_split import _NATIVE_BUILD_MATCHES
    from .wo_a_layout import _SOURCE_MATCHES

    digest = hashlib.sha256()
    for path in _digest_paths():
        digest.update(path.read_bytes())
    digest.update(str(_SOURCE_MATCHES).encode())
    digest.update(str(_NATIVE_BUILD_MATCHES).encode())
    return digest.hexdigest()


def policy_factor():
    if _state is not None and _state.get('fp4', False):
        from . import qkv_split, wo_a_layout

        disabled = _adapter_module('kill_switch').disabled_ops()
        return ('fp4-lightop', _state['digest'], qkv_split.preflight_admitted(),
                wo_a_layout.preflight_admitted(),
                'vllm_compressor_gemm' not in disabled,
                'vllm_qkv_norm_int8' not in disabled)
    return _state['enabled'] if _state is not None else _flag(_FLAG, default=True)


def _fatal(message):
    global _failure
    if _failure is None:
        _failure = message
    raise ExtensionCommitError(_failure)


def _uses_fp4_cache(cfg=None):
    # General plugins load before EngineArgs creates a model config. None means
    # deployment admission is pending, not that this process selected FP8.
    if not fp4_selected():
        return False
    if cfg is None:
        from vllm.config import get_current_vllm_config_or_none
        cfg = get_current_vllm_config_or_none()
        # A model config may already exist while general plugins activate.
        # Keep auto pending until the platform has checked both provider owners
        # and resolved the effective dtype. Explicit admission always uses cfg.
        default_requested = getattr(fp4_policy, 'default_requested', None)
        pending = _state is None or _state.get('fp4') is None
        if pending and default_requested is not None and default_requested(cfg):
            return None
    return None if cfg is None else fp4_applicable(cfg)


def _prepare_fp4():
    hcu_env = _adapter_module('hcu_env')
    # Registration and admission must agree on whether C4 will claim the key.
    # Older adapters may still publish native C4 with the master switch off.
    policy = getattr(hcu_env, 'vllm_sparse_indexer_mode', None)
    mode = (policy() if policy is not None else
            hcu_env.resolve('HCU_VLLM_SPARSE_INDEXER_IMPL', host='vllm')[0])
    if mode != 'stock':
        raise RuntimeError('C4 and V41 FP4 cannot own the same OOT key')
    from . import fp4_packer
    from .fp4_indexer_lightop import load_providers

    fp4_packer.check_health()
    if fp4_packer._state is None or fp4_packer._state['mode'] != 'triton':
        raise RuntimeError('FP4 requires published triton lowering')
    load_providers()
    return _compute_digest(), _digest_signature()


def fp4_reader_ready():
    """Probe the reader for auto selection without publishing FP4 deployment state."""
    with _lock:
        if _failure is not None:
            raise ExtensionCommitError(_failure)
        try:
            from .fp4_indexer_lightop import load_providers

            load_providers()
        except ExtensionCommitError:
            raise
        except (ImportError, OSError, RuntimeError, TypeError, ValueError):
            # An explicit MXFP4 request still goes through strict admission.
            return False
        return True


def _record_fp4():
    adapter_registry = _adapter_module('registry')
    adapter_registry.register(
        op='vllm_fp4_indexer', impl='lightop',
        target='vllm.model_executor.layers.sparse_attn_indexer.SparseAttnIndexer',
        mechanism=adapter_registry.MECH_SEAM, source=__name__,
        detail='FP4 branch of existing V41 OOT; native/model gates pending')


def admit_config(cfg):
    """Resolve pending deployment admission before native model allocation."""
    global _state, _publishing
    with _lock:
        check_health()
        if _state is None:
            raise RuntimeError('V41 reference indexer is not active')
        if _state['fp4'] is not None:
            if _uses_fp4_cache(cfg) != _state['fp4']:
                _fatal('V41 indexer deployment changed; restart process')
            return
        if _publishing:
            _fatal('recursive V41 indexer deployment admission')
        _publishing = True
        try:
            fp4 = _uses_fp4_cache(cfg)
            if fp4 is None:
                raise RuntimeError('V41 indexer deployment config is required')
            digest, signature = _prepare_fp4() if fp4 else (None, None)
            if fp4:
                _record_fp4()
            _state = dict(_state, fp4=fp4, digest=digest, signature=signature)
            check_health()
        except BaseException as error:
            try:
                _fatal('V41 indexer deployment admission failed; restart process')
            except ExtensionCommitError as refusal:
                raise refusal from error
        finally:
            _publishing = False


def check_fp4_dispatch():
    """Read the admitted deployment and latched failure before FP4 execution."""
    if _failure is not None:
        raise ExtensionCommitError(_failure)
    state = _state
    if state is None or state['fp4'] is not True:
        raise RuntimeError('V41 FP4 indexer requires deployment admission')


def check_graph_fp4_provider():
    state = _state
    if state is not None and state.get('fp4') is True:
        from .fp4_indexer_lightop import providers

        check_fp4_dispatch()
        try:
            providers()
        except RuntimeError as error:
            try:
                _fatal(str(error))
            except ExtensionCommitError as refusal:
                raise refusal from error


def check_health():
    with _lock:
        if _failure is not None:
            raise ExtensionCommitError(_failure)
        if _state is None:
            if not _is_hcu():
                return
            raise RuntimeError('V41 reference indexer is not active')
        from vllm import envs
        from vllm.model_executor import custom_op
        try:
            current_fp4 = _uses_fp4_cache()
            valid = (
                _flag(_FLAG, default=True) == _state['enabled']
                # Same deployment question as activation: comparing the knob
                # here would report drift on an FP8-cache process whose state
                # correctly recorded fp4=False.
                and (_state.get('fp4') is None or current_fp4 is None
                     or current_fp4 == _state['fp4'])
                and custom_op.op_registry_oot is _state['registry']
                and custom_op.op_registry_oot.get('SparseAttnIndexer') is _state['class']
                and envs.environment_variables.get(_FACTOR) is policy_factor
                and _state['native'].forward_hip is _state['forward']
                and _state['class'].name == _state['native'].name
            )
            if not valid:
                _fatal('V41 indexer ownership/policy changed; restart process')
            # A reloaded binding module would leave the adapter resolver table
            # and its owner pointing at the previous module object, so the
            # published state would describe code that is no longer executing.
            _impl = _adapter_module('v41_fp8_indexer')
            if _impl.resolver_owner() != _state['owner']:
                _fatal('V41 indexer binding module was replaced; restart process')
            if _state.get('fp4', False):
                from . import fp4_packer
                from .fp4_indexer_lightop import load_providers
                from .fp4_indexer import check_native_contract
                fp4_packer.check_health()
                load_providers()
                check_native_contract()
                # Detect source drift at lifecycle checks before reusing the
                # activation digest. FP4 dispatch uses the admitted state only.
                if _digest_signature() != _state['signature']:
                    if _compute_digest() != _state['digest']:
                        _fatal('V41 FP4 indexer implementation changed since '
                               'activation; restart process')
                    _state['signature'] = _digest_signature()
        except ExtensionCommitError:
            raise
        except BaseException as error:
            try:
                _fatal('V41 indexer public health is unavailable')
            except ExtensionCommitError as refusal:
                raise refusal from error


def activate_extension(context):
    global _state, _publishing
    with _lock:
        if _failure is not None:
            raise ExtensionCommitError(_failure)
        if _publishing:
            _fatal('recursive V41 indexer activation')
        if _state is not None:
            try:
                _require_release(context.vllm_version)
                check_health()
            except BaseException as error:
                try:
                    _fatal('V41 indexer contract changed after publication')
                except ExtensionCommitError as refusal:
                    raise refusal from error
            return
        _require_release(context.vllm_version)
        if not _is_hcu():
            return
        selected = _flag(_FLAG, default=True)
        # ``selected()`` is only the implementation knob and defaults to lightop
        # everywhere; ``applicable(cfg)`` asks whether this deployment actually
        # uses the MXFP4 indexer cache. Reading the knob alone sent FP8-cache
        # deployments into the FP4 branch and failed before any weight loaded.
        fp4 = _uses_fp4_cache()
        digest = None
        signature = None
        if fp4:
            digest, signature = _prepare_fp4()
        _publishing = True
        try:
            from vllm import envs
            from vllm.model_executor import custom_op
            from .v41_indexer import HcuV41SparseAttnIndexer, SparseAttnIndexer, register_op
        except BaseException as error:
            try:
                _fatal('V41 indexer native preparation failed; restart process')
            except ExtensionCommitError as refusal:
                raise refusal from error
        finally:
            _publishing = False
        registry = custom_op.op_registry_oot
        if registry.get('SparseAttnIndexer') not in (None, HcuV41SparseAttnIndexer):
            raise RuntimeError('V41 reference indexer has a foreign OOT owner')
        if envs.environment_variables.get(_FACTOR) not in (None, policy_factor):
            raise RuntimeError('V41 reference indexer compile factor has a foreign owner')
        _publishing = True
        try:
            register_op()
            envs.environment_variables[_FACTOR] = policy_factor
            if 'SparseAttnIndexer' not in registry:
                SparseAttnIndexer.register_oot()(HcuV41SparseAttnIndexer)
            # The public OOT key is the class name; the compilation switch is
            # the original lower-case op name. Preserve the latter for users.
            HcuV41SparseAttnIndexer.name = SparseAttnIndexer.name
            _impl = _adapter_module('v41_fp8_indexer')
            _state = dict(enabled=selected, fp4=fp4, digest=digest,
                          signature=signature, registry=registry,
                          owner=_impl.resolver_owner(), **{
                'class': HcuV41SparseAttnIndexer, 'native': SparseAttnIndexer,
                'forward': SparseAttnIndexer.forward_hip})
            if fp4:
                _record_fp4()
            check_health()
        except BaseException as error:
            try:
                _fatal('V41 indexer publication failed; restart process')
            except ExtensionCommitError as refusal:
                raise refusal from error
        finally:
            _publishing = False


def extension_spec():
    return ExtensionSpec(name='das-hcu-v41-indexer', api_version=1, priority=115,
        capabilities=frozenset({'hcu-v41-fp8-indexer-eager-reference',
                                'hcu-v41-fp8-indexer-graph-break'}),
        activate=activate_extension, check_health=check_health)
