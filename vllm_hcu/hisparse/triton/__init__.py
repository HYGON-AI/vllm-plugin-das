# SPDX-License-Identifier: Apache-2.0
"""Explicit operator selection. No accelerator probes or implicit installation."""
from types import SimpleNamespace

_NAMES=('resolve_residency','invalidate_written_slots','gather_plan','gather_compact')


def get_impl(name, *, implementation='auto'):
    if name.startswith('hisparse_'): name=name[len('hisparse_'):]
    if name not in _NAMES: raise ValueError(f'unknown HiSparse operator: {name}')
    if implementation=='torch':
        from . import reference
        return getattr(reference,name)
    if implementation not in ('auto','triton'): raise ValueError('implementation must be auto, torch or triton')
    from . import kernels
    if implementation=='triton' and kernels.triton is None:
        raise NotImplementedError('Triton is unavailable; request implementation="torch" for CPU')
    return getattr(kernels,name)


def cache_ops(*, implementation='auto'):
    return SimpleNamespace(**{'hisparse_'+name:get_impl(name,implementation=implementation) for name in _NAMES})
