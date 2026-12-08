# SPDX-License-Identifier: Apache-2.0
"""Opt-in paired target-screen/draft-input evidence; never a timing path.

Two private learned-MTP head calls are copied inside their captured graphs.
The following eager target projection flushes them alongside the preceding
target center matrix. Samples with any other call count are rejected.
"""
from pathlib import Path
import hashlib
import json
import os
import torch
import triton
import triton.language as tl

_bank = None
_count = None
_head = None
_pending = None
_epoch = 0
_samples = []
_per_request = {}
_rejected = []


def enabled():
    return os.getenv('HCU_QWEN4_TARGET_DRAFT_PAIR_DIAGNOSTIC', '0') == '1'


def initialize(head):
    global _bank, _count, _head
    if not enabled():
        return
    if _bank is not None:
        raise RuntimeError('Paired diagnostic expects one private draft head')
    _head = head
    _bank = torch.zeros((2, 2048), device=head.weight.device, dtype=torch.bfloat16)
    _count = torch.zeros((1,), device=head.weight.device, dtype=torch.int32)


@triton.jit
def record_draft(X, BANK, COUNT, B: tl.constexpr):
    slot = tl.load(COUNT)
    k = tl.arange(0, B)
    value = tl.load(X + k, k < 2048, 0)
    tl.store(BANK + slot * 2048 + k, value, (slot < 2) & (k < 2048))
    tl.store(COUNT, slot + 1)


def record(x):
    if enabled():
        if _bank is None or x.shape != (1, 2048):
            raise RuntimeError('Paired diagnostic was not initialized before graph capture')
        record_draft[(1,)](x, _bank, _count, 2048, num_warps=4)


def _directory():
    from vllm import envs
    p = Path(envs.VLLM_CACHE_ROOT).expanduser().parent / 'paired-target-draft'
    p.mkdir(exist_ok=True)
    return p


def flush():
    global _pending
    if _pending is None:
        return
    calls = int(_count.item())
    info = {k:v for k,v in _pending.items() if k != 'target_center'}
    if calls == 2:
        hidden = _bank.detach().cpu().clone()
        path = _directory() / ('pair-%04d.pt' % len(_samples))
        payload = dict(_pending, draft_hidden=hidden, draft_calls=calls,
                       source='two graph-recorded private learned-MTP inputs following this target projection')
        torch.save(payload, path)
        _samples.append(dict(info, path=str(path), draft_calls=calls,
            hidden_sha256=hashlib.sha256(hidden.view(torch.uint8).numpy().tobytes()).hexdigest()))
        req = info['request_id']
        _per_request[req] = _per_request.get(req, 0) + 1
    else:
        _rejected.append(dict(info, draft_calls=calls, reason='Expected exactly two intervening private draft head calls'))
    _pending = None


def target(center, request_id):
    global _pending, _epoch
    if not enabled():
        return
    if _bank is None or center.shape != (3, 248320) or not request_id:
        raise RuntimeError('Unexpected paired target diagnostic source')
    flush()
    _epoch += 1
    _count.zero_()
    if _per_request.get(request_id, 0) < 8 and len(_samples) < 80:
        _pending = dict(epoch=_epoch, request_id=request_id,
                        target_center=center.detach().cpu().clone())


def export():
    if not enabled():
        return dict(enabled=False)
    flush()
    directory = _directory()
    weights = directory / 'private-int8-weights.pt'
    if not weights.exists():
        torch.save(dict(qweight=_head._hcu_head_int8_weight.detach().cpu(),
                        scales=_head._hcu_head_int8_scale.detach().cpu()), weights)
    result = dict(enabled=True, samples=_samples, rejected=_rejected,
                  private_weights=str(weights), epochs=_epoch,
                  scope='Diagnostic copies and CPU synchronization invalidate throughput. Every accepted pair has exactly two graph-recorded private learned-MTP head inputs after its target projection, before the next eligible target projection or final explicit export. No every-step/population claim.')
    (directory/'manifest.json').write_text(json.dumps(result, indent=2))
    return result
