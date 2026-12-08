# SPDX-License-Identifier: Apache-2.0
"""Instance-scoped native MRV2 ownership of active versus empty DP rows."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import inspect
import os
from types import MethodType


_STATE = ContextVar('hy4_native1536_request_phase', default=None)


@contextmanager
def request_scope(*, dummy_run=False, is_profile=False):
    state = {'active': bool(is_profile), 'valid': True} if dummy_run else {'active': True, 'valid': False}
    token = _STATE.set(state)
    try:
        yield
    finally:
        _STATE.reset(token)


def set_active(num_reqs):
    state = _STATE.get()
    if state is None or type(num_reqs) is not int or num_reqs < 0:
        raise RuntimeError('Native1536 LL requires a valid native runner request scope')
    state.update(active=num_reqs > 0, valid=True)


def is_active():
    state = _STATE.get()
    if state is None or not state['valid']:
        raise RuntimeError('Native1536 LL has no native runner request ownership')
    return state['active']


def bind_runner(runner, native_class):
    previous = getattr(runner, '_hy4_native1536_phase_binding', None)
    if previous is not None:
        pid, execute, prepare = previous
        if (pid != os.getpid() or getattr(runner.execute_model, '__func__', None) is not execute
                or getattr(runner.prepare_inputs, '__func__', None) is not prepare):
            raise RuntimeError('Native1536 LL runner ownership changed')
        return
    if (type(runner) is not native_class or 'execute_model' in runner.__dict__
            or 'prepare_inputs' in runner.__dict__):
        raise RuntimeError('Native1536 LL requires the exact native MRV2 instance')
    native_execute, native_prepare = runner.execute_model, runner.prepare_inputs
    if (tuple(inspect.signature(native_execute).parameters) != (
            'scheduler_output', 'intermediate_tensors', 'dummy_run', 'skip_attn_for_dummy_run',
            'is_profile', 'context_len', 'valid_dummy_state_slots', 'randomize_inputs')
            or tuple(inspect.signature(native_prepare).parameters) != (
                'scheduler_output', 'batch_req_state', 'batch_desc', 'num_active_loras')):
        raise RuntimeError('Native1536 LL runner phase anchors changed')

    @wraps(native_execute)
    def execute(this, *args, **kwargs):
        dummy = kwargs.get('dummy_run', args[2] if len(args) > 2 else False)
        profile = kwargs.get('is_profile', args[4] if len(args) > 4 else False)
        with request_scope(dummy_run=dummy, is_profile=profile):
            return native_execute(*args, **kwargs)

    @wraps(native_prepare)
    def prepare(this, *args, **kwargs):
        batch = native_prepare(*args, **kwargs)
        set_active(batch.num_reqs)
        return batch

    runner.execute_model = MethodType(execute, runner)
    runner.prepare_inputs = MethodType(prepare, runner)
    runner._hy4_native1536_phase_binding = os.getpid(), execute, prepare


def on_model_loaded(context):
    from .deepep1536_runtime import requested, validate_config

    if not requested(context.vllm_config.model_config):
        return
    validate_config(context.vllm_config)
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    bind_runner(context.worker.model_runner, GPUModelRunner)


def prepare_runner_binding(config):
    from hcu_adapter.bridges.vllm_model_load import register_post_model_load, require_post_model_load

    require_post_model_load(config)
    register_post_model_load('hy4-flash-native1536-request-phase', on_model_loaded)
