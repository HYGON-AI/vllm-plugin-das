# SPDX-License-Identifier: Apache-2.0
"""Instance-owned admission for exact W4A8 greedy draft sampling."""
from functools import lru_cache
import logging
import os
from types import MethodType, SimpleNamespace

import torch
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead
from vllm.models.deepseek_v41.amd import dspark as native_model
from vllm.v1.worker.gpu.spec_decode.dspark import speculator as native_spec

from hcu_adapter.operator_contracts import supports_operator_contract

from .quantization.v41_int8_consumer import (
    bound_method_matches, native_channel_int8_consumer, native_module_call,
    markov_scales_first, native_scaled_mm, original_method,
)
from .quantization.v41_int8_quant import declared_method


_LOG = logging.getLogger('vllm.' + __name__)
_EMBEDDING_FORWARD = declared_method(torch.nn.Embedding, 'forward')
_HEAD_EMBED = declared_method(DSparkMarkovHead, 'embed')
_HEAD_BIAS = declared_method(DSparkMarkovHead, 'bias')
_PROCESSOR_FORWARD = declared_method(LogitsProcessor, 'forward')
_GET_LOGITS = declared_method(LogitsProcessor, '_get_logits')
_APPLY_HEAD = declared_method(LogitsProcessor, '_apply_head')


# Snapshot what the native sampling loop calls. Looking the functions up again
# on the class during admission would accept class-wide replacements.
_MODEL = getattr(native_model, 'DSparkDeepseekV4ForCausalLM', None)
_SPEC = getattr(native_spec, 'DSparkSpeculator', None)
_MODEL_METHODS = tuple(
    (name, declared_method(_MODEL, name))
    for name in ('markov_embed', 'markov_bias', 'map_draft_to_target')
)
_SAMPLE_SEQUENTIAL = declared_method(_SPEC, '_sample_sequential')
_SAMPLER_METHODS = (
    ('_sample_sequential', _SAMPLE_SEQUENTIAL),
    ('_sample_logits', declared_method(_SPEC, '_sample_logits')),
    ('_sample_markov_chain', declared_method(_SPEC, '_sample_markov_chain')),
    ('_markov_step', declared_method(_SPEC, '_markov_step')),
)


@lru_cache(maxsize=1)
def _native_contract():
    return (supports_operator_contract(native_model, 'dsv41_greedy_markov')
            and supports_operator_contract(native_spec, 'dsv41_greedy_markov'))


def _native_sampling_methods(model, spec):
    # The preflight probe explicitly binds the saved methods to itself.
    return (
        all(original_method(model, name, fn) for name, fn in _MODEL_METHODS)
        and all(bound_method_matches(spec, name, fn) for name, fn in _SAMPLER_METHODS)
    )


def _int8_markov_kernel():
    from .adapter_api import optional_adapter_module

    return optional_adapter_module('hcu_adapter.kernels.dsv41_int8_markov_triton')


def _has_sglang_vocab_head_provider(w2_mod) -> bool:
    from .w4a8_projections import _hip_requested

    if _hip_requested():
        return True
    quant_method = getattr(w2_mod, 'quant_method', None)
    if quant_method is None:
        return False
    apply_fn = getattr(quant_method, 'apply', None)
    if (getattr(quant_method, '_hcu_sglang_hip_vocab_head', False)
            or getattr(apply_fn, '_hcu_sglang_hip_vocab_head', False)):
        return True
    cls_apply = getattr(type(quant_method), 'apply', None)
    return cls_apply is not None and not bound_method_matches(quant_method, 'apply', cls_apply)


def _native_embedding(embedding):
    return (
        type(embedding) is torch.nn.Embedding
        and native_module_call(embedding)
        and original_method(embedding, 'forward', _EMBEDDING_FORWARD)
        and embedding.max_norm is None
    )


def _native_int8_markov(model, head):
    # The fused loop reads W1/W2 directly instead of calling head.embed and
    # head.bias. A processor hook can change only the Markov projection.
    processor = getattr(model, 'logits_processor', None)
    return (
        type(head) is DSparkMarkovHead
        and original_method(head, 'embed', _HEAD_EMBED)
        and original_method(head, 'bias', _HEAD_BIAS)
        and type(processor) is LogitsProcessor
        and native_module_call(processor)
        and original_method(processor, 'forward', _PROCESSOR_FORWARD)
        and original_method(processor, '_get_logits', _GET_LOGITS)
        and original_method(processor, '_apply_head', _APPLY_HEAD)
        and _is_int8_markov_w2(head)
    )


def _is_int8_markov_w2(head):
    w2_mod = getattr(head, 'markov_w2', None)
    if (w2_mod is None or _has_sglang_vocab_head_provider(w2_mod)
            or not native_channel_int8_consumer(w2_mod) or native_scaled_mm() is None):
        return False
    w2 = getattr(w2_mod, 'weight', None)
    w2_scale = getattr(w2_mod, 'weight_scale', None)
    return (
        isinstance(w2, torch.Tensor)
        and w2.dtype == torch.int8
        and w2.shape == (256, 129280)
        and w2.t().is_contiguous() and not w2.is_neg()
        and isinstance(w2_scale, torch.Tensor)
        and w2_scale.dtype == torch.float32
        and w2_scale.shape in ((129280, 1), (129280,))
        and w2_scale.is_contiguous() and not w2_scale.is_neg()
        and w2_scale.device == w2.device
        and getattr(w2_mod, 'bias', None) is None
        and getattr(w2_mod, 'tp_size', 0) == 1
    )


def _preflight_key(model, steps):
    provider = native_scaled_mm() if getattr(model, '_hcu_markov_int8_fused', False) else None
    return os.getpid(), _SAMPLE_SEQUENTIAL, steps, provider


def supported(model, spec, num_reqs, hidden, *, require_qualification=True):
    steps = getattr(spec, 'num_speculative_steps', None)
    tokens = getattr(spec, 'draft_tokens', None)
    bf16_enabled = bool(getattr(model, '_hcu_markov_pointwise', False))
    int8_enabled = bool(getattr(model, '_hcu_markov_int8_fused', False))
    if (bf16_enabled == int8_enabled
            or getattr(spec, 'model', None) is not model
            or type(num_reqs) is not int or not 1 <= num_reqs <= 64
            or type(steps) is not int or not 1 <= steps <= 7
            or getattr(spec, 'draft_logits', False) is not None
            or getattr(spec, 'draft_watermarker', False) is not None
            or getattr(spec, '_d2t_scatter_index', False) is not None
            or getattr(spec, '_draft_topk', False) is not None
            or getattr(spec, 'use_confidence_head', True) is not False
            or getattr(spec, 'acceptance_estimator', False) is not None
            or getattr(model, 'has_recurrent_markov_head', False)
            or getattr(model, 'sample_markov_chain', None) is not None
            or getattr(spec, '_fuse_markov_bias', False)
            or hasattr(model, 'apply_output_logit_transform')
            or torch.is_grad_enabled() or torch.is_autocast_enabled('cuda')):
        return False
    head = getattr(getattr(model, 'model', None), 'markov_head', None)
    if not _native_embedding(getattr(head, 'markov_w1', None)):
        return False
    w1 = head.markov_w1.weight
    w2 = getattr(getattr(head, 'markov_w2', None), 'weight', None)
    if not isinstance(w2, torch.Tensor):
        return False
    if (w1.shape != (129280, 256)
            or w1.dtype != torch.bfloat16
            or not (w1.is_cuda and w1.is_contiguous()) or w1.is_neg()
            or w2.device != w1.device or hidden.device != w1.device
            or hidden.dtype != torch.bfloat16 or hidden.ndim != 2
            or hidden.shape[1] != 5120):
        return False
    processor = getattr(model, 'logits_processor', None)
    if int8_enabled and not _native_int8_markov(model, head):
        return False
    if (processor is None or processor.head_dtype not in (None, torch.bfloat16)
            or processor.scale != 1.0 or processor.soft_cap is not None
            or processor.logits_as_input or processor.org_vocab_size != 129280):
        return False
    if bf16_enabled:
        if (w2.shape != w1.shape or w2.dtype != torch.bfloat16
                or not w2.is_contiguous()
                or head.markov_w2.quant_method.__class__.__name__ != 'UnquantizedEmbeddingMethod'
                or head.markov_w2.tp_size != 1):
            return False
    else:
        kernel = _int8_markov_kernel()
        if not callable(getattr(kernel, 'fused_int8_markov_greedy', None)):
            return False
    if (not isinstance(tokens, torch.Tensor) or tokens.ndim != 2
            or tokens.shape[0] < num_reqs or tokens.shape[1] != steps
            or tokens.dtype != torch.int64 or tokens.stride(1) != 1
            or tokens.device != w1.device or tokens.is_neg()
            or (num_reqs > 1 and tokens.stride(0) < steps)):
        return False
    if not _native_sampling_methods(model, spec):
        return False
    if (require_qualification and not _native_contract()
            and getattr(model, '_hcu_markov_preflight', None)
            != _preflight_key(model, steps)):
        return False
    props = torch.cuda.get_device_properties(w1.device)
    return props.gcnArchName.split(':')[0] == 'gfx938' and props.multi_processor_count == 64


@lru_cache(maxsize=2)
def _log_admission(int8_enabled):
    if int8_enabled:
        _LOG.info('HCU W4A8 INT8 greedy Markov admitted with fused bias projection (V129280 R256)')
    else:
        _LOG.info('HCU W4A8 BF16 greedy Markov admitted with native bias projection (V129280 R256)')


@torch.inference_mode()
def qualify_markov(model, spec):
    """Compare against the native sampling loop with the loaded draft weights."""
    if getattr(spec, 'model', None) is not model or not _native_sampling_methods(model, spec):
        return False
    head = getattr(getattr(model, 'model', None), 'markov_head', None)
    if not _native_embedding(getattr(head, 'markov_w1', None)):
        return False
    # A native model contract cannot vouch for a replaced INT8 consumer.
    if getattr(model, '_hcu_markov_int8_fused', False) and not _native_int8_markov(model, head):
        return False
    if _native_contract():
        return True
    if type(spec) is not _SPEC:
        return False
    if head is None or not (getattr(model, '_hcu_markov_pointwise', False)
                            or getattr(model, '_hcu_markov_int8_fused', False)):
        return False
    device = head.markov_w1.weight.device
    if device.type != 'cuda':
        return False
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return False
        from triton.errors import TritonError

        try:
            steps = spec.num_speculative_steps
            if type(steps) is not int or not 1 <= steps <= 7:
                return False
            key = _preflight_key(model, steps)
            generator = torch.Generator(device=device).manual_seed(7851)
            for requests, dtype, magnitude in (
                    (1, torch.int32, 0.), (8, torch.int64, 1.),
                    (32, torch.int32, 8.), (64, torch.int64, 1.)):
                n = requests * steps
                indices = torch.arange(n, device=device)
                hidden = torch.empty((n, 5120), device=device, dtype=torch.bfloat16)
                probe = SimpleNamespace(
                    model=model, num_speculative_steps=spec.num_speculative_steps,
                    draft_logits=spec.draft_logits, draft_watermarker=spec.draft_watermarker,
                    _d2t_scatter_index=spec._d2t_scatter_index, _draft_topk=spec._draft_topk,
                    use_confidence_head=spec.use_confidence_head, _fuse_markov_bias=False,
                    acceptance_estimator=spec.acceptance_estimator,
                    sample_indices=indices, sample_idx_mapping=indices // steps,
                    sample_pos=torch.ones_like(indices), _step_cols=spec._step_cols,
                    input_buffers=SimpleNamespace(input_ids=torch.randint(
                        129280, (requests,), device=device, dtype=dtype, generator=generator)),
                    _anchor_idx=torch.arange(requests, device=device),
                    draft_tokens=torch.full((requests + 1, steps), -1, device=device, dtype=torch.int64))
                for name, fn in _SAMPLER_METHODS:
                    setattr(probe, name, MethodType(fn, probe))
                if not supported(model, probe, requests, hidden, require_qualification=False):
                    return False
                base = torch.randn((n, 129280), device=device, dtype=torch.bfloat16,
                                   generator=generator).mul_(magnitude)
                # The proxy omits the optimization hook. The oracle executes the
                # installed sequential loop with the same logits and live head.
                probe.model = SimpleNamespace(
                    compute_draft_logits=lambda _: base, markov_embed=model.markov_embed,
                    markov_bias=model.markov_bias, map_draft_to_target=model.map_draft_to_target)
                probe._sample_sequential(requests, hidden)
                expected = probe.draft_tokens.clone()
                probe.draft_tokens.fill_(-1)
                if not _write_draft_tokens(model, probe, requests, base):
                    return False
                if not torch.equal(expected, probe.draft_tokens):
                    _LOG.warning('HCU greedy Markov preflight differs from the native sampling loop')
                    return False
        except (AttributeError, OSError, TypeError, ValueError, RuntimeError, TritonError) as error:
            _LOG.warning('HCU greedy Markov preflight unavailable: %s', error)
            return False
    if key != _preflight_key(model, steps):
        return False
    model._hcu_markov_preflight = key
    _LOG.info('HCU greedy Markov admitted after native sampling preflight')
    return True


def _write_draft_tokens(model, spec, num_reqs, base):
    anchors = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
    head = model.model.markov_head
    base_3d = base.view(num_reqs, spec.num_speculative_steps, 129280)
    if getattr(model, '_hcu_markov_int8_fused', False):
        # A cold eager shape must go through the native loop once. During
        # capture the live stream can fall back to Core even on a warm device.
        scales_first = markov_scales_first(num_reqs, base.device)
        if scales_first is None:
            return False
        kernel = _int8_markov_kernel()
        kernel.fused_int8_markov_greedy(
            head.markov_w1.weight,
            head.markov_w2.weight.t(),
            head.markov_w2.weight_scale,
            base_3d,
            anchors,
            out=spec.draft_tokens[:num_reqs],
            **({'scales_first': True} if scales_first else {}),
        )
        return True
    from .dspark_greedy_pointwise import greedy

    greedy(head.markov_w1.weight, head.markov_w2.weight,
           base_3d, anchors,
           bias_fn=model.markov_bias, embed_fn=model.markov_embed,
           out=spec.draft_tokens[:num_reqs])
    return True


def sample_sequential(model, spec, num_reqs, head_hidden):
    if not supported(model, spec, num_reqs, head_hidden):
        return False
    int8_enabled = bool(getattr(model, '_hcu_markov_int8_fused', False))
    provider = native_scaled_mm() if int8_enabled else None
    # On a cold stream let the native loop gather and project exactly once.
    # The route is checked again after the callback, before any draft writes.
    if int8_enabled and (provider is None or markov_scales_first(num_reqs, head_hidden.device) is None):
        return False
    n = num_reqs * spec.num_speculative_steps
    sample_hidden = head_hidden[spec.sample_indices[:n]]
    base = model.compute_draft_logits(sample_hidden)
    # The layout check runs before any custom writes to the draft buffer.
    if (base.dtype != torch.bfloat16 or base.shape != (n, 129280)
            or not base.is_contiguous() or base.is_neg()):
        return False
    # A model callback can rebind the provider while computing base logits.
    if int8_enabled and native_scaled_mm() is not provider:
        return False
    if not _write_draft_tokens(model, spec, num_reqs, base):
        return False
    _log_admission(int8_enabled)
    return True
