"""Opt-in source-qualified gfx936 PA decode; original native handles fallbacks."""
from collections import namedtuple
import contextvars
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import threading
from types import BuiltinFunctionType, FunctionType

import torch
from vllm_hcu.platforms import envs as henvs

_unit_scales = contextvars.ContextVar('qwen36_pa_unit_scales', default=False)
_unit_scale_tensors = contextvars.ContextVar('qwen36_pa_unit_scale_tensors', default=(None, None))
_PreparedPrecision = namedtuple('_PreparedPrecision', 'forward fa_commit library_sha256 entry arch')
_workspaces = {}
_prepared_operators = {}
_prepare_lock = threading.RLock()
_selected_entries = set()
_worker_devices = set()
_capture_disabled_devices = set()
_oracle_calls = 0
# One precision contract covers both original entry points. The former
# 4735/c626 FP16-P libraries lose finite probability tails even relative to
# original native FA, so neither is a permitted replacement at either entry.
# This exact BF16 high/residual entry passed independent 195-shape/Graph and
# strict analytical-tail qualification; the library also exports old unsafe
# entries, which must never be selected by name or used as a fallback.
_precision_qualified_entries = {
    ('96fe836ccb72a2ffe725b749ec274a0acef1b42c',
     '6cfed0f531788ac118221708702176260dda4587349fdf12207d2696985d3dac'):
        'forward_precise_bf16_residual',
}
# The guarded native contract bounds B<=64 and K<=40960. Reuse one stable
# maximum-sized buffer per device/stream, including across captured batch
# geometries. Never key persistent storage by dynamically changing lengths.
# PA and combine are sequential on that stream; each call consumes its
# partials before the next one writes. Keep the tensor alive for graph replay.
_workspace_bytes = 20_000_000 + 64*16*80*256*4


def enabled():
    return henvs.optional_custom_op_enabled(
        os.environ.get('VLLM_HCU_QWEN_PA_DECODE', '0') == '1')


class PAUnavailable(RuntimeError):
    """A preparation failure that leaves the saved attention entry usable."""


class PAAuditError(RuntimeError):
    """The candidate or its independent reference failed output validation."""


@functools.lru_cache(maxsize=1)
def _logger():
    from vllm.logger import init_logger
    return init_logger('vllm.' + __name__)


@functools.lru_cache(maxsize=1)
def qualified_proof():
    name = os.environ.get('VLLM_HCU_QWEN_PA_DECODE_MANIFEST')
    if not name:
        raise PAUnavailable('PA512 manifest is not configured')
    manifest = Path(name)
    try:
        proof = json.loads(manifest.read_text())
    except (OSError, ValueError) as error:
        raise PAUnavailable(f'Cannot read PA512 manifest: {error}') from error
    if not isinstance(proof, dict) or not all(
            isinstance(proof.get(key), str) and proof[key]
            for key in ('fa_commit', 'library_sha256', 'library')):
        raise PAUnavailable('Invalid PA512 manifest schema')
    entry = _precision_qualified_entries.get((proof['fa_commit'], proof['library_sha256']))
    if entry is None or proof.get('function') != entry:
        raise PAUnavailable('PA512 source/library/precision entry is not qualified')
    path = manifest.parent / proof['library']
    try:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
    except (OSError, ValueError) as error:
        raise PAUnavailable(f'Cannot read qualified PA512 library: {error}') from error
    if actual != proof['library_sha256']:
        raise PAUnavailable('PA512 library SHA256 does not match its qualified identity')
    return proof, path


@functools.lru_cache(maxsize=1)
def extension():
    proof, path = qualified_proof()
    spec = importlib.util.spec_from_file_location('qwen36_pa_decode_probe', path)
    if spec is None or spec.loader is None:
        raise PAUnavailable('PA512 library has no extension loader')
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except (ImportError, OSError) as error:
        raise PAUnavailable(f'Cannot load qualified PA512 library: {error}') from error
    entry = _precision_qualified_entries[(proof['fa_commit'], proof['library_sha256'])]
    if not callable(getattr(module, entry, None)):
        raise PAUnavailable('Qualified PA512 library lacks its precision entry point')
    return module


@functools.lru_cache(maxsize=4)
def _device_arch(device):
    return getattr(torch.cuda.get_device_properties(device), 'gcnArchName', '').split(':')[0]


def supported_device(device):
    device = _device_key(device)
    if device.type != 'cuda':
        return False
    if torch.cuda.is_current_stream_capturing():
        prepared = _prepared_operators.get(device, False)
        return prepared is not False and prepared.arch == 'gfx936'
    return _device_arch(device) == 'gfx936'


def _device_key(device):
    device = torch.device('cuda', device) if isinstance(device, int) else torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    return device


def prepare_for_device(device):
    """Qualify once after device binding, outside graph capture; never launch PA."""
    if not enabled():
        return False
    device = _device_key(device)
    if device.type != 'cuda' or device in _capture_disabled_devices:
        return False
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return _prepared_operators.get(device, False) is not False
        if not supported_device(device):
            return False
        with _prepare_lock:
            if device not in _prepared_operators:
                try:
                    operator = extension()
                    proof, _ = qualified_proof()
                    entry = _precision_qualified_entries[(proof['fa_commit'], proof['library_sha256'])]
                    _prepared_operators[device] = _PreparedPrecision(
                        getattr(operator, entry), proof['fa_commit'],
                        proof['library_sha256'], entry, _device_arch(device))
                except PAUnavailable as error:
                    _prepared_operators[device] = False
                    _logger().warning(
                        'HCU PA512 unavailable on %s; retaining original attention: %s', device, error)
            return _prepared_operators[device] is not False


def prepare_for_stream(device):
    """Reserve a stable per-stream workspace before profiling/capture."""
    if not prepare_for_device(device):
        return False
    device = _device_key(device)
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device).cuda_stream
        identity = (device, stream)
        if torch.cuda.is_current_stream_capturing():
            return identity in _workspaces
        with _prepare_lock:
            if identity not in _workspaces:
                # Allocation/OOM errors are deliberately not dependency fallbacks.
                _workspaces[identity] = torch.empty(
                    _workspace_bytes, device=device, dtype=torch.uint8)
    return True


def _candidate_resources(device):
    if not enabled():
        return None
    device = _device_key(device)
    # Unproven worker concurrency falls back for eager warmup as well as
    # capture; otherwise warmup could allocate an unbudgeted temporary stream.
    if device in _capture_disabled_devices:
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and not graph_preparation_allowed(device):
        return None
    stream = torch.cuda.current_stream(device).cuda_stream
    identity = (device, stream)
    operator = _prepared_operators.get(device, False)
    workspace = _workspaces.get(identity)
    if operator is False or workspace is None:
        # An unprepared capture must retain its own saved original route.
        if capturing or not prepare_for_stream(device):
            return None
        operator = _prepared_operators[device]
        workspace = _workspaces[identity]
    return operator, workspace


def configure_worker(device, *, allow_graphs):
    """Retain original attention for unqualified concurrent worker owners.

    The bounded worker integration currently qualifies serial TP1/PP1 runners
    without DBO/speculation. Unmanaged standalone callers retain their own
    explicit per-stream preparation contract.
    """
    device = _device_key(device)
    with _prepare_lock:
        if not allow_graphs or device in _worker_devices:
            _capture_disabled_devices.add(device)
        _worker_devices.add(device)


def graph_preparation_allowed(device):
    return enabled() and _device_key(device) not in _capture_disabled_devices


def workspace_size_bytes():
    return _workspace_bytes


def snapshot_prepared_streams(device):
    device = _device_key(device)
    with _prepare_lock:
        return frozenset(stream for owner, stream in _workspaces if owner == device)


def release_profile_workspaces(device, keep_streams):
    """Release only temporary profile streams after their graphs are destroyed.

    The caller must first tear down profiling graphs. Synchronization here
    ensures asynchronous writes finish before removing our persistent owner.
    Production captured workspaces must never be passed to this function.
    """
    device = _device_key(device)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Cannot release PA512 workspaces during capture')
    torch.cuda.synchronize(device)
    with _prepare_lock:
        for identity in tuple(_workspaces):
            if identity[0] == device and identity[1] not in keep_streams:
                del _workspaces[identity]


def capture_failure(args, expected, delta, rms):
    folder = os.environ.get('VLLM_HCU_QWEN_PA_DECODE_AUDIT_CAPTURE')
    if not folder:
        return
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    out,q,k,v,_,table,lengths = args[:7]
    margin = delta.abs()-.002-.03*expected.float().abs()
    margin = torch.where(lengths[:, None, None, None] > 0, margin, -float('inf'))
    index = int(margin.reshape(-1).argmax())
    row,head,channel = index//4096, index//256%16, index%256
    length = int(lengths[row])
    pages = table[row,:(length+63)//64].long()
    sample = {'query':q[row,0,head].detach().cpu(),
              'key_e5m2_bytes':k.view(torch.uint8)[pages,head//8].detach().cpu(),
              'value_e5m2_bytes':v.view(torch.uint8)[pages,head//8].detach().cpu(),
              'native_output':expected[row,0,head].detach().cpu(),
              'candidate_output':out[row,0,head].detach().cpu(),
              'metadata':{'length':length,'batch':q.shape[0],'row':row,'head':head,'channel':channel,
                          'rms':rms,'max_margin':float(margin.max()),'scale':.0625,
                          'q_stride':q.stride(),'k_stride':k.stride(),
                          'scope':'Complete failing real sequence/head for independent FP32 investigation; no performance result'}}
    for name, value in zip(('q_descale','k_descale','v_descale'),args[9:12]):
        sample[name] = value.detach().cpu() if value is not None else None
    torch.save(sample,path/'failed_head.pt')


def adjudicate_fp64(args, expected, candidate):
    """Audit-only independent reference when two BF16 outputs disagree.

    Native proximity is not an accuracy oracle: a more accurate partition
    representation can legitimately disagree with native. Keep the same
    pointwise tolerance against FP64 and require no L2 error regression for
    every disagreeing complete head. Never run this in performance mode.
    """
    global _oracle_calls
    if os.environ.get('VLLM_HCU_QWEN_PA_DECODE_AUDIT_ORACLE', '0') != '1':
        return False
    folder = os.environ.get('VLLM_HCU_QWEN_PA_DECODE_AUDIT_CAPTURE')
    if not folder:
        raise PAAuditError('Independent oracle requires persistent evidence')
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    _,q,k,v,scale,table,lengths = args[:7]
    differing = ((~torch.isclose(candidate,expected,atol=.002,rtol=.03))
                 & (lengths[:, None, None, None] > 0)).reshape(q.shape[0],16,256).any(-1).nonzero().cpu().tolist()
    records = []
    for row,head in differing:
        length = int(lengths[row])
        pages = table[row,:(length+63)//64].long()
        key_bytes = k.view(torch.uint8)[pages,head//8].cpu().contiguous().reshape(-1,256)[:length]
        value_bytes = v.view(torch.uint8)[pages,head//8].cpu().contiguous().reshape(-1,256)[:length]
        key = key_bytes.view(torch.float8_e5m2).float().double()
        value = value_bytes.view(torch.float8_e5m2).float().double()
        query = q[row,0,head].cpu().double()
        # Standalone auditing supplies the original, unrounded query/scales.
        # This oracle must also validate the scalar adaptation, not reproduce it.
        for name, tensor, descale in (('q', query, args[9]),
                                      ('k', key, args[10]),
                                      ('v', value, args[11])):
            if descale is not None:
                tensor.mul_(descale.detach().cpu().double().reshape(()))
        truth = ((key@query)*scale).softmax(0)@value
        actual = candidate[row,0,head].cpu().double()
        prior = expected[row,0,head].cpu().double()
        candidate_l2 = float((actual-truth).norm())
        native_l2 = float((prior-truth).norm())
        pointwise = bool(torch.allclose(actual,truth,atol=.002,rtol=.03))
        passed = pointwise and candidate_l2 <= native_l2+1e-12
        evidence = {'row':row,'head':head,'length':length,'query':query,
                    'key_e5m2_bytes':key_bytes,
                    'value_e5m2_bytes':value_bytes,
                    'native':prior,'candidate':actual,'fp64':truth,'scale':scale,
                    'descales': {name: value.detach().cpu() if value is not None else None
                                 for name, value in zip(('q', 'k', 'v'), args[9:12])}}
        name = f'oracle_{_oracle_calls}_{row}_{head}.pt'
        torch.save(evidence,path/name)
        records.append({'row':row,'head':head,'length':length,'pointwise_fp64':pointwise,
                        'candidate_l2':candidate_l2,'native_l2':native_l2,
                        'candidate_max_abs':float((actual-truth).abs().max()),
                        'native_max_abs':float((prior-truth).abs().max()),
                        'native_pointwise_fp64':bool(torch.allclose(prior,truth,atol=.002,rtol=.03)),
                        'passed':passed,'evidence':name,
                        'sha256':hashlib.sha256((path/name).read_bytes()).hexdigest()})
    result = {'call':_oracle_calls,'scope':'audit only; every native-disagreeing complete head',
              'gate':'FP64 atol.002 rtol.03 AND candidate L2 <= native L2; native RMS gate unchanged',
              'heads':records,'passed':bool(records) and all(r['passed'] for r in records)}
    with (path/'oracle_decisions.jsonl').open('a') as stream:
        stream.write(json.dumps(result)+'\n')
    _oracle_calls += 1
    return result['passed']


def install_backend(module):
    if not enabled():
        return
    original = module.FlashAttentionImpl.forward
    if getattr(original, '_qwen36_unit_scale_scope', False):
        return
    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        layer = args[0] if args else kwargs.get('layer')
        known = (getattr(layer, '_k_scale_float', None), getattr(layer, '_v_scale_float', None))
        unit = all(type(value) in (int, float) and value == 1. for value in known)
        token = _unit_scales.set(unit)
        bindings = _unit_scale_tensors.set(
            (getattr(layer, '_k_scale', None), getattr(layer, '_v_scale', None))
            if unit else (None, None))
        try:
            return original(self, *args, **kwargs)
        finally:
            _unit_scale_tensors.reset(bindings)
            _unit_scales.reset(token)
    forward._qwen36_unit_scale_scope = True
    module.FlashAttentionImpl.forward = forward


def _overlaps(left, right):
    """Conservatively reject overlapping storage spans without device reads."""
    if not left.numel() or not right.numel() or left.device != right.device:
        return False
    def interval(tensor):
        start = tensor.data_ptr()
        span = 1 + sum((size - 1) * stride for size, stride in
                       zip(tensor.shape, tensor.stride()))
        return start, start + span * tensor.element_size()
    left_start, left_end = interval(left)
    right_start, right_end = interval(right)
    return left_start < right_end and right_start < left_end


def _abi_int32_indices_supported(q, table):
    """Bound native int Q/table row products using host metadata only.

    Callers already validate fixed Q geometry and contiguous int32 tables.
    KV physical-page offsets use int64 separately, so cache byte spans above
    2GiB remain admissible. Table numel<=INT_MAX is deliberately conservative.
    """
    limit = torch.iinfo(torch.int32).max
    max_query_index = (q.shape[0] - 1) * q.stride(0) + 4095
    max_table_index = table.numel() - 1
    return (0 <= max_query_index <= limit and 0 <= max_table_index < limit)


def _common_supported(out, q, k, v, table, lengths):
    if not all(isinstance(t, torch.Tensor) for t in (out, q, k, v, table, lengths)):
        return False
    if (not q.is_cuda or any(t.device != q.device for t in (out, k, v, table, lengths))
            or q.ndim != 4 or q.shape[1:] != (1, 16, 256)
            or not 1 <= q.shape[0] <= 64 or q.dtype != torch.bfloat16
            or out.shape != q.shape or out.dtype != q.dtype or not out.is_contiguous()
            or q.stride(3) != 1 or q.stride(2) != 256
            or not 4096 <= q.stride(0) <= torch.iinfo(torch.int32).max
            or k.ndim != 4 or k.shape[1:] != (2, 64, 256) or v.shape != k.shape
            or k.dtype != torch.float8_e5m2 or v.dtype != k.dtype
            or k.stride() != v.stride() or k.stride()[1:] != (16384, 256, 1)
            or not 32768 <= k.stride(0) <= torch.iinfo(torch.int32).max
            or k.numel() > torch.iinfo(torch.int32).max
            or table.ndim != 2 or table.dtype != torch.int32 or not table.is_contiguous()
            or table.shape[1] > torch.iinfo(torch.int32).max
            or lengths.ndim != 1 or lengths.dtype != torch.int32 or not lengths.is_contiguous()
            or table.shape[0] != q.shape[0] or lengths.numel() != q.shape[0]
            or not supported_device(q.device)):
        return False
    return (_abi_int32_indices_supported(q, table)
            and not any(_overlaps(out, tensor) for tensor in (q, k, v, table, lengths)))


def _native_supported(args):
    if len(args) != 18 or not _unit_scales.get():
        return False
    out, q, k, v, scale, table, lengths = args[:7]
    if not isinstance(out, torch.Tensor) or not isinstance(q, torch.Tensor):
        return False
    if out.ndim == 3:
        out = out.unsqueeze(1)
    if (not _common_supported(out, q, k, v, table, lengths)
            or type(scale) not in (int, float) or scale != .0625 or args[7] is not None
            or any(value is not None for value in args[9:12])
            or args[13] is not None or args[14:] != (1, -1, -1, True)):
        return False
    upper = args[12]
    return type(upper) is int and 1 <= upper <= 40960 and upper <= table.shape[1] * 64


def _check_requested(audit, marker):
    return (audit and not torch.cuda.is_current_stream_capturing()
            and (marker is None or Path(marker).exists()))


def _audit_outputs(native_args, expected, candidate, final_zero=False, oracle_args=None):
    """Compare independent buffers at one entry's complete output boundary."""
    expected = expected.unsqueeze(1) if expected.ndim == 3 else expected
    candidate = candidate.unsqueeze(1) if candidate.ndim == 3 else candidate
    lengths = native_args[6]
    positive = lengths > 0
    if final_zero:
        # Zero contexts are a route-finalization contract, not kernel writes.
        expected.masked_fill_(~positive[:, None, None, None], 0.)
        if not bool((candidate[~positive] == 0).all()):
            raise PAAuditError('PA512 standalone zero-context output is not zero')
    actual, reference = candidate[positive], expected[positive]
    if not bool(torch.isfinite(reference).all()):
        raise PAAuditError('PA512 reference did not fully write finite positive rows')
    if not bool(torch.isfinite(actual).all()):
        raise PAAuditError('PA512 candidate did not fully write finite positive rows')
    if actual.numel() == 0:
        return
    delta = actual.float() - reference.float()
    rms = (delta.square().mean() / reference.float().square().mean().clamp_min(1e-12)).sqrt().item()
    native_close = torch.allclose(actual, reference, atol=.002, rtol=.03)
    args = oracle_args if oracle_args is not None else native_args
    passed = rms <= .02 and (native_close or adjudicate_fp64(args, expected, candidate))
    if not passed:
        capture_failure((candidate, *args[1:]), expected,
                        candidate.float() - expected.float(), rms)
        raise PAAuditError(f'PA512 output mismatch: max_abs={float(delta.abs().max())} rms={rms}')
    _logger().info(
        'HCU PA decode shadow_pass batch=%s max_abs=%s rms=%s',
        candidate.shape[0], float(delta.abs().max()), rms)


def _log_selected(entry, prepared):
    if entry not in _selected_entries:
        _logger().info(
            'HCU PA decode512 selected: source%s library=%s entry=%s callable=%s; '
            'FP32 scores/partials and BF16 high/residual probabilities',
            prepared.fa_commit[:8], prepared.library_sha256[:8], entry, prepared.entry)
        _selected_entries.add(entry)


def _is_original_pa_entry(fn, module, name):
    # PA512 replaces the computation outright. A decorated entry or even
    # a plain Python proxy can add behavior that the candidate cannot replay.
    if hasattr(fn, '__wrapped__'):
        return False
    if name == 'paged_attention':
        return isinstance(fn, BuiltinFunctionType) and fn.__name__ == name
    return (isinstance(fn, FunctionType) and fn.__globals__ is vars(module)
            and fn.__code__.co_name == name and not fn.__closure__)


def install_interface():
    if not enabled():
        return
    import flash_attn_2_cuda as native
    original = native.paged_attention
    if not _is_original_pa_entry(original, native, 'paged_attention'):
        return
    audit = os.environ.get('VLLM_HCU_QWEN_PA_DECODE_AUDIT', '0') == '1'
    if audit and os.environ.get('VLLM_HCU_QWEN_PA_DECODE_AUDIT_ORACLE', '0') == '1':
        torch.set_num_threads(4)
    marker = os.environ.get('VLLM_HCU_QWEN_PA_DECODE_AUDIT_AFTER')
    @functools.wraps(original)
    def paged(*args, **kwargs):
        if not enabled() or kwargs or not _native_supported(args):
            return original(*args, **kwargs)
        resources = _candidate_resources(args[1].device)
        if resources is None:
            return original(*args)
        operator, workspace = resources
        caller_out, q, k, v, _, table, lengths = args[:7]
        check = _check_requested(audit, marker)
        if check:
            expected = torch.full_like(caller_out, float('nan'))
            out = torch.full_like(caller_out, float('nan'))
            original(expected, *args[1:])
        else:
            out = caller_out
        normalized = out.unsqueeze(1) if out.ndim == 3 else out
        operator.forward(normalized, q, k, v, table, lengths, args[12], 512, workspace)
        if check:
            _audit_outputs(args, expected, out)
            # The raw ABI does not require the kernel to write zero contexts.
            mask = (lengths > 0).reshape((-1,) + (1,) * (caller_out.ndim - 1))
            caller_out.copy_(torch.where(mask, out, caller_out))
        _log_selected('native', operator)
        return None
    paged._qwen36_decode512 = True
    native.paged_attention = paged


def _standalone_route_supported(arguments):
    """Admit only the existing unit-scale single-token PA512 contract."""
    if not _unit_scales.get():
        return False
    q, k, v, table, lengths = (arguments.get(name) for name in
                               ('q', 'k', 'v', 'block_table', 'seqused_k'))
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v, table, lengths)):
        return False
    if (not q.is_cuda or not supported_device(q.device)
            or any(t.device != q.device for t in (k, v, table, lengths))
            or q.ndim != 3 or q.shape[1:] != (16, 256)
            or not 1 <= q.shape[0] <= 64 or q.dtype != torch.bfloat16
            or q.stride(2) != 1 or q.stride(1) != 256
            or not 4096 <= q.stride(0) <= torch.iinfo(torch.int32).max
            or k.ndim != 4 or k.shape[1:] != (2, 64, 256) or v.shape != k.shape
            or k.dtype != torch.float8_e5m2 or v.dtype != k.dtype
            or k.stride() != v.stride() or k.stride()[1:] != (16384, 256, 1)
            or not 32768 <= k.stride(0) <= torch.iinfo(torch.int32).max
            or k.numel() > torch.iinfo(torch.int32).max
            or table.ndim != 2 or table.dtype != torch.int32 or not table.is_contiguous()
            or table.shape[1] > torch.iinfo(torch.int32).max
            or lengths.ndim != 1 or lengths.dtype != torch.int32 or not lengths.is_contiguous()
            or table.shape[0] != q.shape[0] or lengths.numel() != q.shape[0]
            or arguments.get('layout') != 'bhsd' or arguments.get('max_seqlen_q') != 1
            or arguments.get('causal') is not True
            or tuple(arguments.get('window_size') or (-1, -1)) != (-1, -1)
            or (arguments.get('softmax_scale') is not None
                and (type(arguments['softmax_scale']) not in (int, float)
                     or arguments['softmax_scale'] != .0625))
            or any(arguments.get(name) not in (None, False, 0, 0.) for name in
                   ('dropout_p', 'softcap', 'return_softmax_lse', 'return_attn_probs'))
            or arguments.get('cp_world_size', 1) != 1 or arguments.get('cp_rank', 0) != 0
            or any(arguments.get(name) is not None for name in
                   ('q_v', 's_aux', 'alibi_slopes', 'cu_seqlens_k', 'q_descale'))):
        return False
    if not _abi_int32_indices_supported(q, table):
        return False
    upper = arguments.get('max_seqlen_k')
    if type(upper) is not int or not 1 <= upper <= 40960 or table.shape[1] * 64 < upper:
        return False
    out = arguments.get('out')
    if out is not None and (not isinstance(out, torch.Tensor) or out.device != q.device
                            or out.shape != q.shape or out.dtype != q.dtype or not out.is_contiguous()):
        return False
    for name, bound in zip(('k_descale', 'v_descale'), _unit_scale_tensors.get()):
        value = arguments.get(name)
        if value is not None and (not isinstance(value, torch.Tensor)
                                  or value.numel() != 1 or value.device != q.device
                                  or value.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                                  or not isinstance(bound, torch.Tensor)
                                  or bound.numel() != 1 or bound.device != value.device
                                  or bound.dtype != value.dtype or bound.data_ptr() != value.data_ptr()):
            return False
    inputs = [q, k, v, table, lengths]
    inputs.extend(arguments[name] for name in ('k_descale', 'v_descale')
                  if arguments.get(name) is not None)
    if out is not None and any(_overlaps(out, t) for t in inputs):
        return False
    return True


def _standalone_precision_qualified(device):
    """Use only the immutable per-device precision record, including capture."""
    prepared = _prepared_operators.get(_device_key(device), False)
    return (enabled() and prepared is not False
            and _precision_qualified_entries.get(
                (prepared.fa_commit, prepared.library_sha256)) == prepared.entry)


def install_standalone_route(module):
    """Reach the existing PA extension from upstream's large-cache fallback.

    This entry is independent of G1's legacy-native ABI admission, but shares
    native's qualified precision/callable record. Unqualified libraries and
    scales retain the exact original stride-aware route.
    """
    if not enabled():
        return
    original = module._run_stride_aware_paged_attention
    if not _is_original_pa_entry(original, module, '_run_stride_aware_paged_attention'):
        return
    audit = os.environ.get('VLLM_HCU_QWEN_PA_DECODE_AUDIT', '0') == '1'
    marker = os.environ.get('VLLM_HCU_QWEN_PA_DECODE_AUDIT_AFTER')

    @functools.wraps(original)
    def routed(arguments):
        if not enabled() or not _standalone_route_supported(arguments):
            return original(arguments)
        resources = _candidate_resources(arguments['q'].device)
        if resources is None or not _standalone_precision_qualified(arguments['q'].device):
            return original(arguments)
        operator, workspace = resources
        q, k, v, table, lengths = (arguments[name] for name in
                                   ('q', 'k', 'v', 'block_table', 'seqused_k'))
        out = arguments.get('out')
        if out is None:
            out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        check = _check_requested(audit, marker)
        caller_out = out
        if check:
            oracle_args = (out.unsqueeze(1), q.unsqueeze(1), k, v, .0625, table,
                           lengths, None, '', None, arguments.get('k_descale'),
                           arguments.get('v_descale'), arguments['max_seqlen_k'],
                           None, 1, -1, -1, True)
            expected = torch.full_like(out, float('nan'))
            reference_arguments = dict(arguments, out=expected)
            original(reference_arguments)
            out = torch.full_like(out, float('nan'))
        operator.forward(
            out.unsqueeze(1), q.unsqueeze(1), k, v, table, lengths,
            arguments['max_seqlen_k'], 512, workspace)
        out.masked_fill_(lengths[:, None, None] == 0, 0.)
        if check:
            _audit_outputs(oracle_args, expected, out, final_zero=True, oracle_args=oracle_args)
            caller_out.copy_(out)
        _log_selected('standalone stride-aware route', operator)
        return caller_out

    routed._qwen36_standalone_pa512 = True
    module._run_stride_aware_paged_attention = routed
