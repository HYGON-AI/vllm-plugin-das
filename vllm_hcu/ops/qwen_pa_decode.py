"""Opt-in source-qualified gfx936 PA decode; original native handles fallbacks."""
import contextvars
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch

_unit_scales = contextvars.ContextVar('qwen36_pa_unit_scales', default=False)
_workspaces = {}
_oracle_calls = 0
# The guarded native contract bounds B<=64 and K<=40960. Reuse one stable
# maximum-sized buffer per device/stream, including across captured batch
# geometries. Never key persistent storage by dynamically changing lengths.
# PA and combine are sequential on that stream; each call consumes its
# partials before the next one writes. Keep the tensor alive for graph replay.
_workspace_bytes = 20_000_000 + 64*16*80*256*4


def enabled():
    return os.environ.get('VLLM_HCU_QWEN_PA_DECODE', '0') == '1'


@functools.lru_cache(maxsize=1)
def qualified_proof():
    manifest = Path(os.environ['VLLM_HCU_QWEN_PA_DECODE_MANIFEST'])
    proof = json.loads(manifest.read_text())
    qualified = {
        ('eb616c4b452c360dd63cc0e9f702ea8ae36bbf65',
         'c626f4596b3af9c342bd824ffacebe5cbfb74a93ab64b509fe0767d14d3ff4cc'),
        ('f68c1a8dd163701a729d4c4adaeb2d552b7c5b6b',
         '4735927f575674dcef6b20b8778f6c6c4a0258289abc4ecc43e9c7f26f4b2815'),
    }
    assert (proof['fa_commit'], proof['library_sha256']) in qualified
    path = manifest.parent / proof['library']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == proof['library_sha256']
    return proof, path


@functools.lru_cache(maxsize=1)
def extension():
    proof, path = qualified_proof()
    spec = importlib.util.spec_from_file_location('qwen36_pa_decode_probe', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=4)
def supported_device(device):
    return torch.cuda.get_device_properties(device).gcnArchName.split(':')[0] == 'gfx936'


def capture_failure(args, expected, delta, rms):
    folder = os.environ.get('VLLM_HCU_QWEN_PA_DECODE_AUDIT_CAPTURE')
    if not folder:
        return
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    out,q,k,v,_,table,lengths = args[:7]
    margin = delta.abs()-.002-.03*expected.float().abs()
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
    assert folder, 'Independent oracle requires persistent evidence'
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    _,q,k,v,scale,table,lengths = args[:7]
    differing = (~torch.isclose(candidate,expected,atol=.002,rtol=.03)).reshape(q.shape[0],16,256).any(-1).nonzero().cpu().tolist()
    records = []
    for row,head in differing:
        length = int(lengths[row])
        pages = table[row,:(length+63)//64].long()
        key = k.view(torch.uint8)[pages,head//8].cpu().contiguous().view(torch.float8_e5m2).float().reshape(-1,256)[:length].double()
        value = v.view(torch.uint8)[pages,head//8].cpu().contiguous().view(torch.float8_e5m2).float().reshape(-1,256)[:length].double()
        query = q[row,0,head].cpu().double()
        truth = ((key@query)*scale).softmax(0)@value
        actual = candidate[row,0,head].cpu().double()
        prior = expected[row,0,head].cpu().double()
        candidate_l2 = float((actual-truth).norm())
        native_l2 = float((prior-truth).norm())
        pointwise = bool(torch.allclose(actual,truth,atol=.002,rtol=.03))
        passed = pointwise and candidate_l2 <= native_l2+1e-12
        evidence = {'row':row,'head':head,'length':length,'query':query,
                    'key_e5m2_bytes':key.to(torch.float8_e5m2).view(torch.uint8),
                    'value_e5m2_bytes':value.to(torch.float8_e5m2).view(torch.uint8),
                    'native':prior,'candidate':actual,'fp64':truth,'scale':scale}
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
    @functools.wraps(original)
    def forward(self, layer, *args, **kwargs):
        token = _unit_scales.set(getattr(layer, '_k_scale_float', None) == 1.
                                 and getattr(layer, '_v_scale_float', None) == 1.)
        try:
            return original(self, layer, *args, **kwargs)
        finally:
            _unit_scales.reset(token)
    module.FlashAttentionImpl.forward = forward


def install_interface():
    if not enabled():
        return
    import flash_attn_2_cuda as native
    from vllm.logger import init_logger
    logger = init_logger('vllm.' + __name__)
    original = native.paged_attention
    if getattr(original, '_qwen36_decode512', False):
        return
    operator = extension()
    audit = os.environ.get('VLLM_HCU_QWEN_PA_DECODE_AUDIT', '0') == '1'
    if audit and os.environ.get('VLLM_HCU_QWEN_PA_DECODE_AUDIT_ORACLE', '0') == '1':
        torch.set_num_threads(4)
    marker = os.environ.get('VLLM_HCU_QWEN_PA_DECODE_AUDIT_AFTER')
    @functools.wraps(original)
    def paged(*args, **kwargs):
        if kwargs or len(args) != 18 or not _unit_scales.get():
            return original(*args, **kwargs)
        out, q, k, v, scale, table, lengths = args[:7]
        # Varlen FA exposes [B,H,D] output while KVCACHE exposes [B,1,H,D].
        # Both own the same contiguous writeback; normalize only the view
        # passed to the already-qualified private extension.
        if (q.ndim == 4 and q.shape[1:] == (1,16,256) and out.ndim == 3
                and out.shape == (q.shape[0],16,256) and out.is_contiguous()):
            out = out.unsqueeze(1)
        if (q.ndim != 4 or q.shape[1:] != (1,16,256) or not 1 <= q.shape[0] <= 64
                or q.dtype != torch.bfloat16 or out.dtype != torch.bfloat16
                or out.shape != q.shape or not out.is_contiguous()
                or q.stride(3) != 1 or q.stride(2) != 256 or q.stride(0) < 4096
                or k.ndim != 4 or k.shape[1:] != (2,64,256) or v.shape != k.shape
                or k.dtype != torch.float8_e5m2 or v.dtype != k.dtype or k.stride() != v.stride()
                or k.stride()[1:] != (16384,256,1) or scale != .0625
                or table.dtype != torch.int32 or table.ndim != 2 or not table.is_contiguous()
                or lengths.dtype != torch.int32 or lengths.ndim != 1 or not lengths.is_contiguous()
                or args[7] is not None or args[13] is not None or args[14:] != (1,-1,-1,True)
                or not supported_device(q.device)):
            return original(*args)
        upper = min(int(args[12]), table.shape[1]*64)
        if not 1 <= upper <= 40960:
            return original(*args)
        stream = torch.cuda.current_stream(q.device).cuda_stream
        identity = (q.device, stream)
        if identity not in _workspaces:
            _workspaces[identity] = torch.empty(_workspace_bytes,
                                                device=q.device, dtype=torch.uint8)
        check = (audit and not torch.cuda.is_current_stream_capturing()
                 and (marker is None or Path(marker).exists()))
        if check:
            original(*args)
            expected = out.clone()
        operator.forward_precise_fp32_partial(out,q,k,v,table,lengths,upper,512,_workspaces[identity])
        if check:
            assert torch.isfinite(out).all(), 'Nonfinite source PA decode'
            delta = out.float()-expected.float()
            rms = (delta.square().mean()/expected.float().square().mean().clamp_min(1e-12)).sqrt().item()
            native_close = torch.allclose(out,expected,atol=.002,rtol=.03)
            passed = rms <= .02 and (native_close or adjudicate_fp64((out,*args[1:]),expected,out))
            if not passed:
                capture_failure((out,*args[1:]),expected,delta,rms)
                raise AssertionError((float(delta.abs().max()),rms))
            logger.info('HCU PA decode shadow_pass batch=%s max_abs=%s rms=%s', q.shape[0], float(delta.abs().max()), rms)
        logger.info_once('HCU PA decode512 selected: source%s library=%s FP32-scores-and-partials FP16-probability-PV; BF16/E5M2 HND and unit descales', qualified_proof()[0]['fa_commit'][:8], qualified_proof()[0]['library_sha256'][:8])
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
            or q.stride(2) != 1 or q.stride(1) != 256 or q.stride(0) < 4096
            or k.ndim != 4 or k.shape[1:] != (2, 64, 256) or v.shape != k.shape
            or k.dtype != torch.float8_e5m2 or v.dtype != k.dtype
            or k.stride() != v.stride() or k.stride()[1:] != (16384, 256, 1)
            or k.numel() > torch.iinfo(torch.int32).max
            or table.ndim != 2 or table.dtype != torch.int32 or not table.is_contiguous()
            or lengths.ndim != 1 or lengths.dtype != torch.int32 or not lengths.is_contiguous()
            or table.shape[0] != q.shape[0] or lengths.numel() != q.shape[0]
            or arguments.get('layout') != 'bhsd' or arguments.get('max_seqlen_q') != 1
            or arguments.get('causal') is not True
            or tuple(arguments.get('window_size') or (-1, -1)) != (-1, -1)
            or arguments.get('softmax_scale') not in (None, .0625)
            or any(arguments.get(name) not in (None, False, 0, 0.) for name in
                   ('dropout_p', 'softcap', 'return_softmax_lse', 'return_attn_probs'))
            or arguments.get('cp_world_size', 1) != 1 or arguments.get('cp_rank', 0) != 0
            or any(arguments.get(name) is not None for name in
                   ('q_v', 's_aux', 'alibi_slopes', 'cu_seqlens_k', 'q_descale'))):
        return False
    upper = arguments.get('max_seqlen_k')
    if not isinstance(upper, int) or not 1 <= upper <= 40960 or table.shape[1] * 64 < upper:
        return False
    out = arguments.get('out')
    if out is not None and (not isinstance(out, torch.Tensor) or out.device != q.device
                            or out.shape != q.shape or out.dtype != q.dtype or not out.is_contiguous()):
        return False
    for name in ('k_descale', 'v_descale'):
        value = arguments.get(name)
        if value is not None and (not isinstance(value, torch.Tensor)
                                  or value.numel() != 1 or value.device != q.device):
            return False
    return True


def install_standalone_route(module):
    """Reach the existing PA extension from upstream's large-cache fallback.

    This entry is independent of G1's legacy-native ABI admission. It retains
    the same bounded contract, scalar adaptation and zero-context writeback.
    Unsupported calls use the upstream stride-aware implementation unchanged.
    """
    if not enabled():
        return
    original = module._run_stride_aware_paged_attention
    if getattr(original, '_qwen36_standalone_pa512', False):
        return
    install_interface()
    import flash_attn_2_cuda as native
    from vllm.logger import init_logger
    logger = init_logger('vllm.' + __name__)

    @functools.wraps(original)
    def routed(arguments):
        if not _standalone_route_supported(arguments):
            return original(arguments)
        q, k, v, table, lengths = (arguments[name] for name in
                                   ('q', 'k', 'v', 'block_table', 'seqused_k'))
        out = arguments.get('out')
        if out is None:
            out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        key_scale, value_scale = arguments.get('k_descale'), arguments.get('v_descale')
        if key_scale is not None:
            q = (q.float() * key_scale).to(q.dtype)
        native.paged_attention(out.unsqueeze(1), q.unsqueeze(1), k, v, .0625,
                               table, lengths, None, '', None, None, None,
                               arguments['max_seqlen_k'], None, 1, -1, -1, True)
        if value_scale is not None:
            out.mul_(value_scale)
        out.masked_fill_(lengths[:, None, None] == 0, 0.)
        logger.info_once('HCU PA decode512 standalone stride-aware route selected')
        return out

    routed._qwen36_standalone_pa512 = True
    module._run_stride_aware_paged_attention = routed
