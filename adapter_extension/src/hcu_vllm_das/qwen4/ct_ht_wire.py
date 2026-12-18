"""Experimental DP2 HT transport for prepared Qwen4 W4A8. No EP global mutation.

Move the existing input INT8 quantizer from receive to send. Wire bytes use
DeepEP's single-byte tuple transport; view() is bit reinterpretation, never
float conversion. The second tensor is 16 copies of one FP32 row scale, to
fit the documented 128-column group ABI. Combine stays BF16. The baseline
path owns the actual handle/output on every shadowed forward.
"""
from __future__ import annotations
import os
import torch
from vllm.forward_context import get_forward_context
from vllm.v1.worker.ubatching import dbo_enabled
from .ct_ht_transport import QwenHTTransport


_state = dict(ep_sum_trials=0,ep_sum_large=0,ep_sum_bad=0,ep_sum_active=0,recv_fused=0,recv_consumed=0,recv_shadow=0,recv_bad=0,recv_rows=0,wire='off', check_ids=False, verified_ids=0, agreements=0, corrections=0, fixed_eligible=0, checked=0, mismatch=0, full=0, smaller=0,
              active=0, tokens=0, valid=0, bypass=0, direct=0, fixed_checked=0, fixed_bad=0, fixed_pad=0, fixed=False, fixed_used=0)


_enable_recv = os.environ.get('DAS_QWEN4_HT_RECV_FUSE') == '1'


def wire_policy(tag):
    if tag == 'shadow':
        if _state['wire'] != 'off':
            raise RuntimeError('one wire qualification per process')
        _state['wire'] = 'shadow'
    elif tag == 'on':
        if (_state['wire'] != 'shadow' or _state['checked'] < 40
                or not _state['full'] or _state['mismatch']):
            raise RuntimeError(('unqualified INT8 wire', _state))
        if _enable_recv and (_state['recv_shadow'] < 40 or _state['recv_bad']):
            raise RuntimeError(('receive handoff not proven', _state))
        _state['wire'] = 'on'
    elif tag == 'fixed-on':
        if (_state['wire'] != 'on' or _state['fixed_checked'] != _state['checked']
                or _state['fixed_bad'] or _state['fixed_pad'] <= 0):
            raise RuntimeError('fixed HT not qualified')
        _state['fixed'] = True
    elif tag in ('ids-check','ids-end'):
        if _state['wire']!='on':raise RuntimeError('transport is not active')
        _state['check_ids']=tag=='ids-check'
    elif tag == 'off':
        _state['fixed'] = False
        _state['wire'] = 'off'
    elif tag != 'status':
        raise ValueError(tag)
    return dict(_state, source=__file__)


def per_token_quant_int8(x):
    from aiter.fused_moe_c import per_token_quant_int8 as native
    return native(x)


def send_quant(x, large):
    from aiter.fused_moe_c import _per_token_quant_int8
    # Match the installed AITER auto policy at the receiving side, where
    # sufficiently large batches use its Triton instead of the HIP path.
    if not large:
        return per_token_quant_int8(x)
    q = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
    if x.shape[0]:
        _per_token_quant_int8[(x.shape[0],)](x, q, s, stride_x=2048,
            stride_xq=2048, N=2048, BLOCK=2048, num_warps=2, num_stages=1)
    return q, s


def to_wire(q, scale):
    if (q.dtype != torch.int8 or q.ndim != 2 or q.shape[1] != 2048
            or not q.is_contiguous() or scale.dtype != torch.float32
            or scale.shape != (q.shape[0], 1)):
        raise ValueError('invalid packed W4A8 input')
    return q.view(torch.float8_e4m3fn), scale.expand(-1, 16).contiguous()


def check_received_ids(ids, path):
    # Synchronous only during the independent diagnostic, never the timed run.
    if not _state['check_ids'] or ids.numel()==0:
        return
    low, high = torch.aminmax(ids)
    values = torch.stack((low,high)).tolist()
    if values[0] < -1 or values[1] >= 128 or (len(ids)>sum(_last_shape)):
        raise RuntimeError(('HT_BAD_LOCAL_IDS',path,_last_shape,tuple(ids.shape),values))
    _state['verified_ids'] += 1


def _checked_meta(ids, scales, prepare):
    # Run only while the real BF16 provider is still authoritative. Verify
    # signed sentinels, stable slot keys and all 32 bits of each scale.
    loc, keys, sc = prepare(ids, scales[:, :1])
    expected = ids.to(torch.int32).contiguous()
    other = 128 + torch.arange(8, device=ids.device, dtype=torch.int32)
    gold = torch.where(expected >= 0, expected, other)
    ok = (loc.dtype == keys.dtype == torch.int32 and sc.dtype == torch.float32
          and loc.is_contiguous() and keys.is_contiguous() and sc.is_contiguous()
          and torch.equal(loc, expected) and torch.equal(keys, gold)
          and torch.equal(sc.view(torch.int32), scales[:, :1].contiguous().view(torch.int32)))
    _state['recv_shadow'] += 1
    _state['recv_bad'] += int(not ok)
    _state['recv_rows'] += ids.size(0)


def from_wire(payload, ids, weights, path='int8'):
    x, scales = payload
    n = x.size(0)
    if (x.dtype != torch.float8_e4m3fn or x.shape != (n, 2048)
            or scales.shape != (n, 16) or scales.dtype != torch.float32
            or not x.is_contiguous() or ids.shape != (n, 8)
            or ids.dtype != torch.int64 or weights.dtype != torch.float32
            or weights.shape != (n, 8) or not weights.is_contiguous()):
        raise ValueError('unexpected received W4A8 wire data')
    check_received_ids(ids,'int8')
    if _state['check_ids']:
        from .ct_ht_integrity import run
        run.received(path, ids, weights)
    # Only eligible AFTER qualification, with the dynamic receiver. Retain
    # both original view owners through the Core handoff. CPU validation and
    # fallback paths keep the established -1 sentinel and contiguous tensors.
    if (_enable_recv and not _state['fixed'] and path=='int8' and 6104<=n<=16384
            and ids.is_contiguous() and scales.stride()==(16,1) and x.is_cuda
            and weights.device==ids.device==x.device==scales.device):
        if _state['wire']=='shadow':
            from .ct_ht_recv_meta import prepare
            _checked_meta(ids, scales, prepare)
        elif _state['wire']=='on':
            _state['recv_fused'] += 1
            return x.view(torch.int8),scales[:, :1],None,ids,weights
    return (x.view(torch.int8), scales[:, :1].contiguous(), None,
            ids.to(torch.int32).contiguous(), weights)


def route_policy(counts):
    # This decision MUST be collective; never use local n or receive shape.
    if len(counts) != 2 or min(counts) < 0:
        raise ValueError(('DP2 eager sizes', counts))
    total = sum(counts)
    # Larger scheduler budgets are allowed: only shapes explicitly qualified
    # for this HT path use wire; anything above the proven 8192 envelope
    # degrades to the original BF16 receiver/provider.
    if max(counts) > 8192:
        return 'bf16'
    # No crossover band around AITER's 25M-element threshold. Tiny batches
    # keep the native receiver/provider, including dummy and decode steps.
    return 'large' if total >= 13312 else ('small' if 2048 <= total <= 12000 else 'bf16')


_last_meta = None
_last_shape = None


def agreed_sizes(meta, local_rows, rank):
    # Use exactly the rank-local tensors sent into DeepEP. Each forward has
    # a distinct DPMetadata. Eager only, no DBO; cache only across its layers.
    global _last_meta, _last_shape
    if meta is _last_meta and _last_shape is not None:
        if local_rows != _last_shape[rank]:
            raise ValueError('input changed within a forward')
        return _last_shape
    from vllm.distributed.parallel_state import get_dp_group
    group = get_dp_group()
    if group.world_size!=2 or group.rank_in_group!=rank:
        raise RuntimeError('expected linear DP2')
    actual = torch.zeros(2,dtype=torch.int32,device='cpu')
    actual[rank] = local_rows
    group.cpu_all_reduce_(actual)
    counts = actual.tolist()
    previous = meta.num_tokens_across_dp_cpu.tolist()
    _state['agreements'] += 1
    if counts != previous:
        _state['corrections'] += 1
        if _state['corrections']<=12:
            print('HT_SIZE_CORRECTION',rank,previous,counts,flush=True)
    if _state['agreements']<=12 or (max(counts)>4096 and min(counts)<2048 and _state['agreements']<=120):
        print('HT_AGREED_SIZE',rank,previous,counts,flush=True)
    _last_meta, _last_shape = meta, counts
    return counts


class QwenHTWire(QwenHTTransport):
    def __init__(self, original):
        super().__init__(original)
        if (os.environ.get('AITER_PTQ_I8_BACKEND', 'auto') != 'auto'
                or int(os.environ.get('AITER_PTQ_I8_HIP_MAX_ELEMS', '25000000')) != 25000000):
            raise ValueError('wrong AITER backend policy')

    def _fixed_receive(self, payload, groups, ids, weights, capacity):
        # DP2 intranode: each source row visits this rank at most once.
        # The sum of the real dispatch input sizes is an exact upper bound,
        # NOT a heuristic number of experts or a user-supplied batch limit.
        if not (2048 <= capacity <= 16384 and self.buffer.group_size == 2
                and self.buffer.num_rdma_bytes == 0 and not dbo_enabled()):
            raise RuntimeError('unsupported fixed HT extent')
        a, b, c, mask, ready = self.buffer.get_dispatch_layout(
            topk_idx=ids, num_experts=256, async_finish=False,
            allocate_on_comm_stream=False)
        data, local, w, _, handle, event = self.buffer.dispatch(
            x=(payload, groups), num_tokens_per_rank=a, num_tokens_per_rdma_rank=b,
            is_token_in_rank=mask, num_tokens_per_expert=c, topk_idx=ids,
            topk_weights=weights, expert_alignment=1, num_worst_tokens=capacity,
            config=self._get_dispatch_config(), previous_event=ready,
            async_finish=True, allocate_on_comm_stream=False)
        if handle is None or local.size(0) != capacity:
            raise RuntimeError('fixed HT ABI returned wrong receive extent')
        self.handles[0] = handle
        def receive(keep_layout=(a,b,c,mask,ready)):
            if event.event is not None:
                event.current_stream_wait()
            # Only the compact provider may consume this result. It excludes
            # every -1 route before either GEMM and masks them during reduce.
            return from_wire(data, local, w, 'fixed')
        return receive

    def _receiver(self, event, has_scales, token_data, expert_topk_ids,
                  num_experts, expert_num_tokens_per_expert_list,
                  expert_topk_weights, a1_scale, quant_config, defer_input_quant):
        if not has_scales:
            if _state['check_ids']:
                if event.event is not None: event.current_stream_wait()
                check_received_ids(expert_topk_ids,'bf16')
                from .ct_ht_integrity import run
                run.received('bf16', expert_topk_ids, expert_topk_weights)
            return super()._receiver(event, has_scales, token_data, expert_topk_ids,
                num_experts, expert_num_tokens_per_expert_list, expert_topk_weights,
                a1_scale, quant_config, defer_input_quant)
        if dbo_enabled() or not defer_input_quant or num_experts != 256:
            raise ValueError('only guarded eager linear TP1 DP2 EP supported')
        if event.event is not None:
            event.current_stream_wait()
        # The only consumer uses local int32 IDs, ignores expert count
        # metadata, and reduces top-k inside the packed provider. No DBO.
        return from_wire(token_data, expert_topk_ids, expert_topk_weights)

    def _do_dispatch(self, tokens, token_scales, rank_topk_ids, rank_topk_weights,
                     num_experts, a1_scale, quant_config, defer_input_quant):
        parent = super()._do_dispatch
        args = (rank_topk_ids, rank_topk_weights, num_experts, a1_scale,
                quant_config, defer_input_quant)
        mode = _state['wire']
        if mode == 'off':
            return parent(tokens, token_scales, *args)
        if (dbo_enabled() or token_scales is not None or not defer_input_quant
                or tokens.dtype != torch.bfloat16 or not tokens.is_contiguous()
                or num_experts != 256 or tokens.shape[1] != 2048):
            raise ValueError('unexpected HT prepare path')
        meta = get_forward_context().dp_metadata
        sizes = meta.num_tokens_across_dp_cpu
        if sizes.device.type != 'cpu':
            raise ValueError('no device synchronization for DP metadata')
        counts = agreed_sizes(meta, tokens.shape[0], self.buffer.rank)
        kind = route_policy(counts)
        if counts[self.buffer.rank] != tokens.shape[0]:
            raise RuntimeError(('DP batch changed', counts, tokens.shape))
        # Limit validation overhead and cover both shape families if seen.
        large = kind == 'large'
        bypass = (kind == 'small' and mode == 'on' and not _state['smaller']) or kind == 'bf16' or (mode == 'shadow' and _state['full' if large else 'smaller'] >= 80)
        use_fixed = mode == 'on' and _state['fixed'] and large and min(counts)>=6144
        if _state['check_ids']:
            from .ct_ht_integrity import run
            run.sent(self.buffer.rank, _state['agreements'], counts,
                     'bf16' if bypass else ('fixed' if use_fixed else 'int8'),
                     rank_topk_ids, rank_topk_weights)
        if bypass:
            _state['bypass'] += 1
            return parent(tokens, token_scales, *args)
        q, scale = send_quant(tokens, large)
        payload, groups = to_wire(q, scale)
        if use_fixed:
            _state['fixed_eligible'] += 1
            receiver = self._fixed_receive(payload, groups, rank_topk_ids,
                                           rank_topk_weights, sum(counts))
            _state['fixed_used'] += 1
        else:
            receiver = parent(payload, groups, *args)
        if mode == 'on':
            _state['active'] += 1
            _state['tokens'] += tokens.shape[0]
            # Keep sender storage alive until the consumer has enqueued its
            # wait on the compute stream. In the old branch the local q/scale
            # temporaries could die immediately after the async dispatch.
            def receive_live(keep=(payload,groups,rank_topk_ids,rank_topk_weights)):
                return receiver()
            return receive_live
        landed, ls, _, lids, lw = receiver()
        # End this diagnostic collective before the reference reuses the IPC
        # buffers. We return only the reference and its own handle to Core.
        scratch = torch.zeros(landed.shape, device=tokens.device, dtype=torch.bfloat16)
        if os.getenv('DAS_QWEN4_HT_CHECK_FIXED') == '1':
            tag = (torch.arange(landed.shape[0], device=landed.device) % 127 + 1).bfloat16()
            scratch.copy_(tag[:, None])
        orig_back, _, _ = self.buffer.combine(x=scratch, handle=self.handles[0],
                            config=self._get_combine_config(), async_finish=False)
        if os.getenv('DAS_QWEN4_HT_CHECK_FIXED') == '1':
            full = self._fixed_receive(payload, groups, rank_topk_ids,
                                       rank_topk_weights, sum(counts))()
            fq, fs, _, fi, fw = full
            r = landed.shape[0]
            # Compare both receive and return paths, including padded rows.
            # Each valid row gets a deterministic nonzero tag; the baseline
            # and the fixed path each combine once with their OWN handle.
            tag = (torch.arange(fi.shape[0], device=fi.device) % 127 + 1).bfloat16()
            z = tag[:, None].expand(-1, 2048).contiguous()
            fixed_back, _, _ = self.buffer.combine(x=z, handle=self.handles[0],
                config=self._get_combine_config(), async_finish=False)
            valid = lids >= 0
            good = (r <= sum(counts) and torch.equal(lids, fi[:r])
                    and bool((fi[r:] == -1).all()) and torch.equal(landed, fq[:r])
                    and torch.equal(ls, fs[:r]) and torch.equal(lw[valid], fw[:r][valid])
                    and torch.equal(orig_back, fixed_back))
            _state['fixed_checked'] += 1
            _state['fixed_bad'] += int(not good)
            _state['fixed_pad'] += sum(counts) - r
            if not good and _state['fixed_bad'] <= 2:
                print('FIXED_HT_SHADOW_DIFF', counts, r, fi.shape[0], flush=True)
        ref = parent(tokens, token_scales, *args)()
        x, _, _, global_ids, rw = ref
        expected = global_ids - self.rank_expert_offset
        local = torch.where((expected >= 0) & (expected < 128), expected, -1).int()
        q0, s0 = per_token_quant_int8(x)
        ok = (torch.equal(local, lids) and torch.equal(q0, landed)
              and torch.equal(s0, ls) and torch.equal(rw[local >= 0], lw[lids >= 0]))
        _state['checked'] += 1
        _state['full' if large else 'smaller'] += 1
        _state['valid'] += int((local >= 0).sum().item())
        if not ok:
            _state['mismatch'] += 1
            if _state['mismatch'] < 3:
                print('HT_I8_SHADOW_DIFF', counts, x.shape, torch.equal(local, lids),
                      torch.equal(q0, landed), torch.equal(s0, ls), flush=True)
        return lambda: ref
