"""REVIEW ONLY. Qwen4 cold opt-in; no import-time torch/vllm or automatic hooks.

Changes exactly two caller-owned process-local bindings. Never patches utils,
native conv, JIT, decodeupdate, installed source, or another model's backend.
"""
from collections import Counter
from pathlib import Path
import hashlib
import importlib
import importlib.util
import os
import sys

ENV = 'HCU_QWEN4_FP8_NATIVE_CONV_BM_POLICY'
CONV = 'vllm.model_executor.layers.mamba.ops.causal_conv1d'
UTILS = 'vllm.v1.attention.backends.utils'
QWEN = 'vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn'
GDN = 'vllm.v1.attention.backends.gdn_attn'
MAMBA = 'vllm.v1.attention.backends.mamba_attn'
ROOT = Path('/usr/local/lib/python3.12/site-packages/vllm')
SOURCE_PINS = {
    CONV: ('model_executor/layers/mamba/ops/causal_conv1d.py', '52f56188b2a08f1214dbe70e04235fb1260f94ffaaae2b5ab8f72f281643fad2'),
    UTILS: ('v1/attention/backends/utils.py', 'c1b7f17960f02c5e40b89a06356f13c9be26d2486df151b671a4e81bc7d2ebb0'),
    QWEN: ('model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py', 'c6c037ad94d217aa2710cf29d25d8fa6e3856d1be9fc67fa8bd8681b1f5417f9'),
    GDN: ('v1/attention/backends/gdn_attn.py', '90f67d9fa8b06fd531579ed1198678c3251baabb47a7b0c9dfdc828d4361ec5e'),
    MAMBA: ('v1/attention/backends/mamba_attn.py', 'e11112b6e764434a72af75fd09ad75a8ded9e3408184db3e9b0ff07f9833837a'),
}
BUILDER_SHA256 = '2ffe6269583a5929840f4395e1d16c858c9034a79526db83ea0edf05f38433d2'
_state = None  # modules/functions only; NEVER stores request metadata/tensors
_counts = Counter()


def _source_hashes():
    result = {}
    for name, (relative, expected) in SOURCE_PINS.items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError('Installed source SHA mismatch: ' + name)
        result[name] = actual
    return result


def _load_builder():
    path = Path(__file__).with_name('native_bm.py')
    if hashlib.sha256(path.read_bytes()).hexdigest() != BUILDER_SHA256:
        raise RuntimeError('Frozen native_bm.py bytes changed')
    spec = importlib.util.spec_from_file_location('_qwen4_private_native_bm32_builder', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build()


def _assert_owned():
    s = _state
    if s is None:
        raise RuntimeError('cold_prepare has not installed this policy')
    if not (s['qwen'].causal_conv1d_fn is prefill_conv
            and s['gdn'].compute_causal_conv1d_metadata is step_metadata
            and s['conv'].causal_conv1d_fn is s['native_conv']
            and s['utils'].compute_causal_conv1d_metadata is s['native_builder']
            and s['conv']._causal_conv1d_fwd_kernel is s['jit']
            and s['selected_conv'].__globals__.get('_causal_conv1d_fwd_kernel') is s['jit']
            and s['qwen'].causal_conv1d_update is s['decode_update']
            and s['conv'].causal_conv1d_update is s['decode_update']):
        raise RuntimeError('Binding ownership/native identity changed; fail closed')
    mamba = sys.modules.get(MAMBA)
    if mamba is not None and mamba.compute_causal_conv1d_metadata is not s['native_builder']:
        raise RuntimeError('Unrelated mamba binding is not original; fail closed')


def _assert_not_capturing(torch):
    # A capture query can initialize CUDA on some builds. Do not query before
    # initialization; initialized, NON-capturing model-__init__ hooks are valid.
    if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Refuse binding changes during CUDA graph capture')


def cold_prepare(*, model_family, cold_start=False):
    """Explicit Qwen4 cold construction hook, before prefill/graph capture.

    This function is NOT invoked by this CPU-only delivery. Off returns before
    any torch/vllm/native_bm import or source-file read. CUDA initialization is
    allowed. Caller must invoke from the externally cold model-construction
    hook after model/CT/TP1/DP1 guards, not hot-patch a running graph process.
    No GPU property queries and no capture query when CUDA is uninitialized.
    """
    global _state
    if os.environ.get(ENV, '0') != 'bm32':
        return False
    if model_family != 'Qwen4' or cold_start is not True:
        raise RuntimeError('Explicit Qwen4 cold-start scope required')
    if _state is not None:
        _assert_not_capturing(_state['torch'])
        _assert_owned()
        return True
    hashes = _source_hashes()
    torch = importlib.import_module('torch')
    _assert_not_capturing(torch)
    conv = importlib.import_module(CONV)
    utils = importlib.import_module(UTILS)
    qwen = importlib.import_module(QWEN)
    gdn = importlib.import_module(GDN)
    for name, module in ((CONV, conv), (UTILS, utils), (QWEN, qwen), (GDN, gdn)):
        if Path(module.__file__).resolve() != (ROOT / SOURCE_PINS[name][0]).resolve():
            raise RuntimeError('Unexpected imported module path: ' + name)
    if qwen.causal_conv1d_fn is not conv.causal_conv1d_fn:
        raise RuntimeError('Refuse existing Qwen conv hook')
    if gdn.compute_causal_conv1d_metadata is not utils.compute_causal_conv1d_metadata:
        raise RuntimeError('Refuse existing GDN builder hook')
    if qwen.causal_conv1d_update is not conv.causal_conv1d_update:
        raise RuntimeError('Unexpected decodeupdate binding')
    mamba = sys.modules.get(MAMBA)
    if mamba is not None and mamba.compute_causal_conv1d_metadata is not utils.compute_causal_conv1d_metadata:
        raise RuntimeError('Unexpected unrelated mamba builder binding')
    functions, builders, audit = _load_builder()
    jit = conv._causal_conv1d_fwd_kernel
    if functions['bm32'].__globals__.get('_causal_conv1d_fwd_kernel') is not jit:
        raise RuntimeError('Clone does not use SAME installed JIT')
    if not audit['installed_globals_unchanged']:
        raise RuntimeError('Builder audit failed')
    # Source hashes are checked again after imports/build; no source writes.
    if _source_hashes() != hashes:
        raise RuntimeError('Sources changed during preparation')
    _assert_not_capturing(torch)
    s = dict(torch=torch, conv=conv, utils=utils, qwen=qwen, gdn=gdn,
             native_conv=conv.causal_conv1d_fn, native_builder=utils.compute_causal_conv1d_metadata,
             decode_update=conv.causal_conv1d_update, jit=jit, jit_src=jit.src,
             selected_conv=functions['bm32'], selected_builder=builders['bm32'],
             source_hashes=hashes, build_audit=audit)
    # Cold, single-thread coordinator only. Roll back only our own bindings on error.
    _state = s
    try:
        qwen.causal_conv1d_fn = prefill_conv
        gdn.compute_causal_conv1d_metadata = step_metadata
        _assert_owned()
    except BaseException:
        if qwen.causal_conv1d_fn is prefill_conv:
            qwen.causal_conv1d_fn = s['native_conv']
        if gdn.compute_causal_conv1d_metadata is step_metadata:
            gdn.compute_causal_conv1d_metadata = s['native_builder']
        _state = None
        raise
    _counts['cold_installs'] += 1
    return True


def _storage_id(tensor):
    # Storage identity, not view.data_ptr(): offset views must not hide aliasing.
    return tensor.untyped_storage().data_ptr()


def _separate_maps(nums8, p8, o8, nums32, p32, o32):
    if set(nums8) != {8} or set(nums32) != {32}:
        raise RuntimeError('Expected two independent native single-BM builders')
    if not (nums8[8]['batch_ptr'] is p8 and nums8[8]['token_chunk_offset_ptr'] is o8
            and nums32[32]['batch_ptr'] is p32 and nums32[32]['token_chunk_offset_ptr'] is o32):
        raise RuntimeError('Builder default/entry pointer mismatch')
    if len({_storage_id(t) for t in (p8, o8, p32, o32)}) != 4:
        raise RuntimeError('Metadata8/32 GPU storage alias; refuse shared loop buffers')
    # Entries retain BOTH builders' pinned mlist/offsetlist + GPU buffers.
    merged = dict(nums8)
    merged.update(nums32)
    return merged, p8, o8  # Default pointers MUST remain native8.


def step_metadata(query_start_loc_p_cpu, *, device):
    """One caller invocation per backend step; NOT called by prefill_conv.

    Always original8; additionally independent32 only CPU total>4096. No D2H,
    no persistent request cache. Backend metadata owns returned entries/lifetime.
    """
    _assert_owned()
    if query_start_loc_p_cpu.device.type != 'cpu':
        raise AssertionError('Existing CPU query_start_loc required; no D2H')
    _counts['step_builder_calls'] += 1
    native = _state['native_builder'](query_start_loc_p_cpu, device=device)
    _counts['metadata8_builds'] += 1
    if os.environ.get(ENV, '0') != 'bm32':
        return native
    if query_start_loc_p_cpu.numel() < 2:
        return native
    # ONLY existing CPU scalars; never inspect GPU CU contents.
    total = int(query_start_loc_p_cpu[-1].item()) - int(query_start_loc_p_cpu[0].item())
    if total <= 4096:
        return native
    extra = _state['selected_builder'](query_start_loc_p_cpu, device=device)
    result = _separate_maps(*native, *extra)
    _counts['metadata32_builds'] += 1
    _counts['dual_metadata_steps'] += 1
    return result


def _supports(x, weight, bias, conv_states, query_start_loc, cache_indices,
              has_initial_state, activation, pad_slot_id, null_block_id, metadata):
    try:
        t = _state['torch']
        tensors = (x, weight, conv_states, query_start_loc, cache_indices, has_initial_state)
        entries = metadata.nums_dict
        a, b = entries[8], entries[32]
        ptrs = (a['batch_ptr'], a['token_chunk_offset_ptr'], b['batch_ptr'], b['token_chunk_offset_ptr'])
        return (all(isinstance(v, t.Tensor) for v in tensors)
                and x.ndim == 2 and x.shape[0] == 8192 and 4096 < x.shape[1] <= 16384
                and x.dtype == weight.dtype == conv_states.dtype == t.bfloat16
                and x.is_cuda and x.stride(0) == 1 and x.stride(1) in (8192, 12288)
                and weight.shape == (8192, 4) and weight.stride(1) == 1
                and conv_states.ndim == 3 and conv_states.shape[1] == 8192
                and conv_states.shape[2] >= 3 and conv_states.stride(1) == 1
                and query_start_loc.dtype == cache_indices.dtype == t.int32
                and has_initial_state.dtype == t.bool
                and query_start_loc.numel() == cache_indices.numel() + 1
                and has_initial_state.numel() == cache_indices.numel()
                and query_start_loc.is_contiguous()
                and (cache_indices.is_contiguous() or (cache_indices.ndim == 1 and cache_indices.stride(0) == 4))
                and has_initial_state.is_contiguous()
                and all(v.device == x.device for v in tensors)
                and bias is None and activation in ('silu', 'swish', True)
                and pad_slot_id == -1 and null_block_id == 0
                and all(isinstance(v, t.Tensor) and v.is_cuda and v.dtype == t.int32
                        and v.device == x.device and v.is_contiguous() for v in ptrs)
                and len({_storage_id(v) for v in ptrs}) == 4
                and metadata.batch_ptr is a['batch_ptr']
                and metadata.token_chunk_offset_ptr is a['token_chunk_offset_ptr'])
    except (AttributeError, TypeError, KeyError, IndexError, ValueError):
        return False


def prefill_conv(x, weight, bias, conv_states, query_start_loc, cache_indices=None,
                 has_initial_state=None, activation='silu', pad_slot_id=-1,
                 null_block_id=0, metadata=None, validate_data=False):
    _assert_owned()
    args = (x, weight, bias, conv_states, query_start_loc, cache_indices,
            has_initial_state, activation, pad_slot_id, null_block_id, metadata, validate_data)
    if os.environ.get(ENV, '0') == 'bm32' and _supports(*args[:-1]):
        _counts['selected_calls'] += 1  # actual call branch, never support predicate
        output = _state['selected_conv'](*args)
        _counts['selected_completed'] += 1
        return output
    _counts['native_fallback_calls'] += 1
    return _state['native_conv'](*args)


def runtime_audit(*, verify_sources=True):
    """Explicit CPU-side audit. Do not call SHA reads in the hot layer path."""
    result = dict(enabled=_state is not None, selected='bm32' if _state else None,
                  flag=os.environ.get(ENV, '0'),
                  calls=dict(_counts), scope='Qwen4 cold opt-in only',
                  persistent_request_cache_bytes=0, layer_builds_metadata=False,
                  GPU_model_qualification=False)
    if _state is None:
        return result  # off audit imports nothing
    _assert_owned()
    s = _state
    if s['jit'].src != s['jit_src']:
        raise RuntimeError('Installed JIT body changed')
    if verify_sources:
        _source_hashes()
    path = Path(__file__).with_name('native_bm.py')
    if hashlib.sha256(path.read_bytes()).hexdigest() != BUILDER_SHA256:
        raise RuntimeError('Frozen builder changed after prepare')
    result.update(binding_owned=True, installed_native_wrapper_unchanged=True,
                  utils_native_builder_unchanged=True, same_installed_JIT=True,
                  decode_update_untouched=True, mamba_binding_untouched=True,
                  source_hashes=dict(s['source_hashes']), builder_sha256=BUILDER_SHA256,
                  sources_verified=verify_sources,
                  jit_source_sha256=hashlib.sha256(s['jit_src'].encode()).hexdigest(),
                  launch=dict(BLOCK_M=32,BLOCK_N=256,num_warps=4,num_stages=2),
                  default_metadata_pointers='8', merged_metadata_keys=[8, 32],
                  CPU_total_gate='>4096', dispatch_rows='4097..16384')
    return result
