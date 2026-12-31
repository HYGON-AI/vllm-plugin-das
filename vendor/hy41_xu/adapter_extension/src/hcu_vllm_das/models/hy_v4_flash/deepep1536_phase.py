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


def _can_fuse_graph_mask(active, x, weights, ids):
    import torch

    return (
        active.is_cuda and not torch.jit.is_tracing()
        and x.ndim == 2 and x.shape[1] == 1536 and 0 < x.shape[0] <= 128
        and weights.shape == (x.shape[0], 16) and ids.shape == weights.shape
        and x.dtype == torch.bfloat16 and weights.dtype == torch.float32
        and ids.dtype == torch.int64
        and all(t.is_contiguous() and not t.requires_grad and not t.is_neg()
                for t in (x, weights, ids))
    )


def mask_graph_inputs(active, x, weights, ids):
    """Replay reads one stable device scalar; no capture-time Python branch."""
    import torch

    if active.ndim == 2:
        # The graph may have more rows than this DP rank has scheduled.
        # Exclude only padding. Preserve every value and validity check on live tokens.
        if (
            active.shape[1] != 1
            or active.shape[0] < x.shape[0]
            or active.dtype != torch.bool
            or active.device != x.device
        ):
            raise RuntimeError("Invalid DP8 row mask")
        live = active[: x.shape[0]]
        return (
            torch.where(live, x, 0),
            torch.where(live, weights, 0),
            torch.where(live, ids, -1),
        )
    if (active.shape != () or active.dtype != torch.bool
            or active.device != x.device or weights.device != x.device or ids.device != x.device):
        raise RuntimeError('Native1536 LL Graph mask must share its input device')
    if (os.environ.get('HCU_HY4_FLASH_FUSED_DP_MASK') == '1'
            and os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16') == '1'
            and _can_fuse_graph_mask(active, x, weights, ids)):
        from .fused_dp_mask import fused_dp_mask
        return fused_dp_mask(active, x, weights, ids)
    return (torch.where(active, x, 0), torch.where(active, weights, 0),
            torch.where(active, ids, -1))


def bind_runner(runner, native_class, *, graph=False, config=None):
    previous = getattr(runner, '_hy4_native1536_phase_binding', None)
    if previous is not None:
        pid, execute, prepare = previous
        if (pid != os.getpid() or getattr(runner.execute_model, '__func__', None) is not execute
                or getattr(runner.prepare_inputs, '__func__', None) is not prepare
                or graph != hasattr(runner, '_hy4_native1536_graph_mask')):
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
    mask = None
    if graph:
        import torch
        from .deepep1536_w4a8_moe import FlashDeepEP1536Method

        methods = [module.quant_method for module in runner.model.modules()
                   if isinstance(getattr(module, 'quant_method', None), FlashDeepEP1536Method)]
        if not methods or any(hasattr(method, '_active_mask') for method in methods):
            raise RuntimeError('Native1536 LL Graph requires previously unbound target experts')
        shape = (
            (runner.input_buffers.input_ids.shape[0], 1)
            if os.getenv("HY41_LL_LIVE_ROWS") == "1"
            else ()
        )
        mask = torch.ones(shape, dtype=torch.bool, device=runner.device)
        for method in methods:
            method._active_mask = mask
        runner._hy4_native1536_graph_mask = mask

    if config is not None and os.environ.get('HCU_HY4_FLASH_DP_METADATA_SHM') == '1':
        from .flash_dp_metadata import compose
        native_execute = compose(runner, native_execute, config)

    @wraps(native_execute)
    def execute(this, *args, **kwargs):
        dummy = kwargs.get('dummy_run', args[2] if len(args) > 2 else False)
        profile = kwargs.get('is_profile', args[4] if len(args) > 4 else False)
        if mask is not None:
            # Core bypasses prepare_inputs for empty-DP dummy execution.
            mask.fill_(not dummy or profile)
        with request_scope(dummy_run=dummy, is_profile=profile):
            return native_execute(*args, **kwargs)

    @wraps(native_prepare)
    def prepare(this, *args, **kwargs):
        batch = native_prepare(*args, **kwargs)
        set_active(batch.num_reqs)
        if mask is not None:
            if mask.ndim == 2:
                if not 0 <= batch.num_tokens <= batch.num_tokens_after_padding <= mask.shape[0]:
                    raise RuntimeError("Invalid batch extent for DP8")
                mask[: batch.num_tokens].fill_(True)
                mask[batch.num_tokens :].fill_(False)
            else:
                mask.fill_(batch.num_reqs > 0)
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
    from .ep_dfly_graph import enabled as ep_dfly_graph

    bind_runner(context.worker.model_runner, GPUModelRunner,
                graph=ep_dfly_graph(context.vllm_config), config=context.vllm_config)
    if os.environ.get('HCU_HY4_FLASH_PACKED_TOKEN_IDS') == '1':
        from vllm.logger import init_logger
        from .packed_ids import bind_packed_ids

        enabled = bind_packed_ids(context.worker.model_runner)
        print("PACKED_STAGE_CHECK",enabled,flush=True)
        init_logger(__name__).info_once('HY4 Flash D packed token staging enabled=%s', enabled)


def prepare_runner_binding(config):
    from hcu_adapter.bridges.vllm_model_load import register_post_model_load, require_post_model_load

    require_post_model_load(config)
    register_post_model_load('hy4-flash-native1536-request-phase', on_model_loaded)
