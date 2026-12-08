# SPDX-License-Identifier: Apache-2.0
"""Opt-in certified candidate projection for unprocessed BS1 greedy sampling.

Dense logits are intentionally incomplete. This path is admitted only where
the native sampler consumes argmax and no probability or logits transformation.
No synthetic or periodic speculation is used. The target BF16 weight remains
the source of every admitted candidate's final projection.
"""
import functools
import json
import os
from contextvars import ContextVar
from pathlib import Path
import torch

_allowed = ContextVar('hcu_qwen4_certified_greedy_head_allowed', default=False)
_request = ContextVar('hcu_qwen4_certified_greedy_head_request', default=None)
_stats = dict(selected_calls=0, fallback_calls=0, verified_calls=0,
              verification_failures=0, eligible_sample_calls=0, ineligible_sample_calls=0)
_installed = False
_heads = []


def allowed_rows():
    return (3, 4) if os.getenv('HCU_QWEN4_CERTIFIED_HEAD_M4', '0') == '1' else (3,)


def admitted(runner, batch, grammar):
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
    s = runner.sampler
    if (grammar is not None or runner.batch_sharder is not None
            or getattr(runner, "masked_token_ids", None) is not None or batch.num_reqs != 1
            or type(s) is not Sampler or s.return_sampling_mask
            or s.trace_replay_state is not None or s.compute_nans):
        return False
    idx = batch.idx_mapping_np
    if (len(idx) != 1 or idx[0] < 0 or batch.logits_indices.numel() not in allowed_rows()
            or s.sampling_states.temperature.np[idx[0]] != 0.
            or s.needs_logits_processing[idx[0]]
            or s.get_logprobs_dims(idx) is not None):
        return False
    if (len(batch.req_ids) != 1
            or batch.req_ids[0].startswith("_warmup_")
            or runner.req_states.req_id_to_index.get(batch.req_ids[0]) != idx[0]):
        return False
    if [type(p).__name__ for p in s.logits_processors] != ['LogitBiasState', 'PenaltiesState', 'BadWordsState']:
        return False
    # Do not change masked/filtering distributions, even when argmax happens
    # to survive them. Only the native standard greedy rejection path is used.
    if (s.sampling_states.top_k.np[idx[0]] != s.sampling_states.vocab_size
            or s.sampling_states.top_p.np[idx[0]] != 1.
            or s.sampling_states.min_p.np[idx[0]] != 0.):
        return False
    rejection = runner.rejection_sampler
    if (type(rejection) is not RejectionSampler or rejection.watermark_key is not None
            or rejection.synthetic_conditional_rates is not None
            or rejection.use_block_verification or rejection.fly_window_size != 0
            or rejection.enable_adaptive_verification
            or runner.speculator is None or runner.speculator.draft_logits is not None):
        return False
    return True


def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_CERTIFIED_GREEDY_HEAD', '1') == '1',
                tile_tail_enabled=os.getenv('HCU_QWEN4_CERTIFIED_HEAD_TILE_TAIL', '1') == '1',
                m4_enabled=os.getenv('HCU_QWEN4_CERTIFIED_HEAD_M4', '0') == '1',
                allowed_rows=list(allowed_rows()),
                installed=_installed, **_stats,
                scope='BS1 with explicitly admitted rows, unprocessed temperature0, no logprobs/grammar/masks. Interval-screening plus BF16 refinement; not full logits.',
                heads=[dict(id=id(h), weight_ptr=h.weight.data_ptr(),
                            shape=list(h.weight.shape), dtype=str(h.weight.dtype),
                            q_shape=list(h._hcu_certified_qweight.shape)) for h in _heads],
                verification_budget=int(os.getenv('HCU_QWEN4_CERTIFIED_HEAD_VERIFY_STEPS', '32')))


def install(module):
    global _installed
    head = getattr(module, 'lm_head', None)
    if head is not None and type(module).__name__ != 'Qwen4ExpMTP':
        head._hcu_certified_target = True
    if _installed or os.getenv('HCU_QWEN4_CERTIFIED_GREEDY_HEAD', '1') != '1':
        return
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from .low_latency import DecodeLMHeadMethod, DecodeLinearLMHeadMethod
    from .low_latency_head_certified_candidate import prepare
    from .low_latency_head_certified_compact_candidate import project
    if os.getenv('HCU_QWEN4_CERTIFIED_HEAD_TILE_TAIL', '1') == '1':
        from .low_latency_head_certified_tune_candidate import project as tuned_project
        project = functools.partial(tuned_project, screen_stages=1)

    original_sample = GPUModelRunner.sample

    @functools.wraps(original_sample)
    def sample(runner, hidden_states, input_batch, grammar_output):
        allowed = admitted(runner, input_batch, grammar_output)
        _stats['eligible_sample_calls' if allowed else 'ineligible_sample_calls'] += 1
        token = _allowed.set(allowed)
        request_token = _request.set(input_batch.req_ids[0] if allowed else None)
        try:
            return original_sample(runner, hidden_states, input_batch, grammar_output)
        finally:
            _request.reset(request_token)
            _allowed.reset(token)

    GPUModelRunner.sample = sample

    def patch(method):
        original_load = method.process_weights_after_loading
        original_apply = method.apply

        def process(self, layer):
            original_load(self, layer)
            if (not getattr(layer, '_hcu_certified_target', False)
                    or layer.weight.shape != (248320, 2048)
                    or layer.weight.dtype != torch.bfloat16 or not layer.weight.is_cuda):
                return
            signature = (layer.weight.data_ptr(), layer.weight._version)
            if getattr(layer, '_hcu_certified_weight_signature', None) == signature:
                return
            qw, ws, error, norm = prepare(layer.weight)
            for name, value in [('qweight', qw), ('scale', ws), ('error', error), ('norm', norm)]:
                layer.register_buffer('_hcu_certified_' + name, value, persistent=False)
            layer._hcu_certified_weight_signature = signature
            if not any(h is layer for h in _heads):
                _heads.append(layer)

        def apply(self, layer, x, bias=None):
            if (not _allowed.get() or (x.ndim != 2 or x.shape[0] not in allowed_rows() or x.shape[1] != 2048) or x.dtype != torch.bfloat16
                    or bias is not None or not hasattr(layer, '_hcu_certified_qweight')):
                _stats['fallback_calls'] += 1
                return original_apply(self, layer, x, bias)
            _stats['selected_calls'] += 1
            bank = tuple(getattr(layer, '_hcu_certified_' + n) for n in ['qweight', 'scale', 'error', 'norm'])
            budget = int(os.getenv('HCU_QWEN4_CERTIFIED_HEAD_VERIFY_STEPS', '32'))
            if _stats['verified_calls'] < budget:
                y, center, radius, selected = project(x, layer.weight, bank, diagnostics=True)
                ref = original_apply(self, layer, x, bias)
                row = dict(index=_stats['verified_calls'],
                           request_id=_request.get(), source='real_request', hidden_shape=list(x.shape),
                           interval_valid=bool(((ref.float() >= center-radius) & (ref.float() <= center+radius)).all()),
                           candidates_exact=bool(torch.equal(ref[selected], y[selected])),
                           argmax_equal=bool(torch.equal(ref.argmax(1), y.argmax(1))),
                           candidates_per_row=selected.sum(1).tolist())
                from vllm import envs
                directory = Path(envs.VLLM_CACHE_ROOT).expanduser().parent/'head-certification'
                directory.mkdir(parents=True, exist_ok=True)
                if row['index'] < 12:
                    torch.save(dict(hidden_states=x.detach().cpu(), reference_top1=ref.argmax(1).cpu(),
                                    request_id=_request.get(), source='real_request'),
                               directory/('hidden-'+str(row['index'])+'.pt'))
                (directory/('verify-'+str(row['index'])+'.json')).write_text(json.dumps(row, indent=2))
                if not all(row[k] for k in ['interval_valid', 'candidates_exact', 'argmax_equal']):
                    _stats['verification_failures'] += 1
                    raise RuntimeError('Certified greedy head verification failed: ' + repr(row))
                _stats['verified_calls'] += 1
                if os.getenv("HCU_QWEN4_TARGET_DRAFT_PAIR_DIAGNOSTIC", "0") == "1":
                    from .low_latency_target_draft_pair_diagnostic import target
                    target(center, _request.get())
                return y
            if os.getenv("HCU_QWEN4_TARGET_DRAFT_PAIR_DIAGNOSTIC", "0") == "1":
                from .low_latency_target_draft_pair_diagnostic import target
                y, center, _, _ = project(x, layer.weight, bank, diagnostics=True)
                target(center, _request.get())
                return y
            return project(x, layer.weight, bank)

        method.process_weights_after_loading = process
        method.apply = apply

    patch(DecodeLMHeadMethod)
    patch(DecodeLinearLMHeadMethod)
    _installed = True
