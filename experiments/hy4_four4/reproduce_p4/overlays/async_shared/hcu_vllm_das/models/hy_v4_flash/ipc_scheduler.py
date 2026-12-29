# SPDX-License-Identifier: Apache-2.0
"""Private MRV2 prompt transport for a single-node HY4 Flash PCP4 P service.

The scheduler retains its original objects. Only the executor's outgoing
message contains wrappers. Standard pickle memoization transmits the shared
part once. Workers receive the original request class and ordinary, distinct
lists, or independent signed int32 arrays on approved text workers.
"""
import os
from array import array
from copy import copy

from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from ._hy4_ids import pack


_ARRAY_WORKER_PID = None
_pair_seen = set()
_pair_check = False
_pack_pair = None
_mode = os.getenv("HCU_HY4_FLASH_RPC_PAIR", "0")
if _mode not in ("0", "1"):
    raise ValueError("HCU_HY4_FLASH_RPC_PAIR must be 0 or 1")
if _mode == "1":
    from ._hy4_rpc_pair import pack_pair as _pack_pair
    _verify = os.getenv("HCU_HY4_FLASH_RPC_PAIR_CHECK", "1")
    if _verify not in ("0", "1"):
        raise ValueError("HCU_HY4_FLASH_RPC_PAIR_CHECK must be 0 or 1")
    _pair_check = _verify == "1"


def authorize_arrays(runner):
    # A process-local capability, never a cache of user data. A child does
    # not inherit permission after fork unless its own staging hooks bind.
    global _ARRAY_WORKER_PID
    state = getattr(runner, 'model_state', None)
    rope = getattr(state, 'rope_state', None)
    if (os.getenv('HCU_HY4_FLASH_RPC_IDS') == '1'
            and os.getenv('HCU_FLASH_P_TEXT_ROPE') == '1'
            and getattr(rope, '_hcu_flash_text_flags', None) is not None
            and type(state).__name__ == 'HYV4FlashModelState'
            and type(state).__module__ == __package__ + '.model_state'
            and array('i').itemsize == 4):
        _ARRAY_WORKER_PID = os.getpid()
        print('HY4_RPC_ARRAY ready pid=%d' % _ARRAY_WORKER_PID, flush=True)
    else:
        _ARRAY_WORKER_PID = None
        print('HY4_RPC_ARRAY using list fallback pid=%d' % os.getpid(), flush=True)


def _decode(data):
    ids = array('i')
    ids.frombytes(data)
    return ids if _ARRAY_WORKER_PID == os.getpid() else ids.tolist()


class _Prefix:
    def __init__(self, payload):
        self.payload = payload

    def __reduce__(self):
        return _decode, (self.payload,)


def _restore(request, prefix, suffix):
    ids = _decode(suffix)
    if prefix is not None:
        ids = prefix + ids
    request.prompt_token_ids = ids
    request.prefill_token_ids = ids[:]
    return request


class _WireRequest:
    def __init__(self, request, prefix, suffix):
        self.template = copy(request)
        self.template.prompt_token_ids = None
        self.template.prefill_token_ids = None
        self.prefix = prefix
        self.suffix = suffix

    def __reduce__(self):
        return _restore, (self.template, self.prefix, self.suffix)


def compact(output):
    requests = getattr(output, 'scheduled_new_reqs', None)
    if type(requests) is not list or not requests:
        return output, (0, 0, 0)
    packed = None
    common = None
    count = tokens = shared = 0
    for i, request in enumerate(requests):
        if type(request) is not NewRequestData:
            continue
        a, b = request.prompt_token_ids, request.prefill_token_ids
        if (type(a) is not list or type(b) is not list or a is b
                or len(a) < 8192 or len(a) != len(b)
                or request.mm_features or request.prompt_embeds is not None
                or request.prompt_is_token_ids is not None or request.lora_request is not None
                or request.pooling_params is not None or getattr(request, 'replay_start', 0)):
            continue
        # The existing CPython extension accepts only exact nonnegative int32
        # values, with no coercion. Comparing packed bytes also handles a resumed
        # request with equal-length but different prompt and prefill histories.
        raw = _pack_pair(a, b) if _pack_pair is not None else None
        if raw is None:
            raw = pack(a)
            if raw is None or raw != pack(b):
                continue
        else:
            if _pair_check and (raw != pack(a) or raw != pack(b)):
                raise RuntimeError("HY4 RPC pair mismatch")
            if os.getpid() not in _pair_seen:
                print("HY4 RPC pair active pid=%d tokens=%d verify=%s" %
                      (os.getpid(), len(a), _pair_check), flush=True)
                _pair_seen.add(os.getpid())
        if packed is None:
            packed = requests.copy()
            if len(requests) > 1:
                # A failed compression guess costs no semantic change.
                common = _Prefix(raw[:4 * ((len(a) * 15) // 16)])
        ref = None
        if common is not None and raw.startswith(common.payload):
            ref = common
            raw = raw[len(common.payload):]
            shared += 1
        packed[i] = _WireRequest(request, ref, raw)
        count += 1
        tokens += len(a)
    if packed is None:
        return output, (0, 0, 0)
    forwarded = copy(output)
    forwarded.scheduled_new_reqs = packed
    return forwarded, (count, tokens, shared)


def _eligible(config):
    p = config.parallel_config
    return (config.use_v2_model_runner
            and config.model_config.hf_text_config.model_type == 'hy_v4_flash'
            and getattr(config.kv_transfer_config, 'kv_role', None) == 'kv_producer'
            and config.speculative_config is None
            and p.prefill_context_parallel_size == 4 and p.enable_expert_parallel
            and p.data_parallel_size == p.tensor_parallel_size == p.pipeline_parallel_size == 1
            and p.decode_context_parallel_size == 1 and p.nnodes == 1
            and p.distributed_executor_backend == "mp" and config.scheduler_config.async_scheduling is True and os.environ.get("HY4_ASYNC37") == "1"
            and array('i').itemsize == 4)


_SEEN = set()


def _new_output():
    return object.__new__(SchedulerOutput)


class _Transport(SchedulerOutput):
    """Keep original data live in the engine. Compact only while serializing."""
    def __reduce_ex__(self, protocol):
        plain = object.__new__(SchedulerOutput)
        plain.__dict__.update(vars(self))
        if protocol < 5:
            return _new_output, (), vars(plain)
        payload, (n, tokens, shared) = compact(plain)
        key = (os.getpid(), n > 1)
        if n and key not in _SEEN:
            print('HY4_RPC_IDS pid=%d requests=%d tokens=%d shared=%d' %
                  (os.getpid(), n, tokens, shared), flush=True)
            _SEEN.add(key)
        return _new_output, (), vars(payload)


class HY4PackedSchedulerAsync(AsyncScheduler):
    """Inherit scheduling unmodified, including APC and the standard MP backend."""
    def schedule(self, throttle_prefills=False):
        from . import slots51
        root = os.getenv("HY4_FRESH_CACHE")
        snap = slots51.before(self, root)
        result = super().schedule(throttle_prefills=throttle_prefills)
        slots51.after(self, snap, result, root)
        if os.getenv('HCU_HY4_FLASH_RPC_IDS') != '1' or not result.scheduled_new_reqs:
            return result
        if not _eligible(self.vllm_config) or type(result) is not SchedulerOutput:
            raise ValueError('HY4 RPC IDs requires asynchronous MRV2 PCP4 EP4 MP producer')
        wire = object.__new__(_Transport)
        wire.__dict__.update(vars(result))
        return wire
