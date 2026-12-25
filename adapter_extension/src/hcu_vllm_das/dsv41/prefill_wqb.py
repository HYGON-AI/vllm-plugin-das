# SPDX-License-Identifier: Apache-2.0
"""Optional Humming WQ-B for static channel-INT8 weights on the PCP8 producer."""
from __future__ import annotations

from functools import partial
import logging

import torch

_LOG = logging.getLogger("vllm." + __name__)
_K, _N = 1280, 32768
_MIN_ROWS = 512


def _version(tensor):
    # Inference tensors do not track mutations. These require a static checkpoint.
    return None if tensor.is_inference() else tensor._version


def _eligible_input(qr, qr_scale, device, pages):
    return (
        pages is not None and pages.complete_prompts and not pages.transport_only
        and not pages.has_cached_prefix
        and qr_scale is None and isinstance(qr, torch.Tensor)
        and qr.ndim == 2 and qr.shape[0] >= _MIN_ROWS and qr.shape[1] == _K
        and qr.dtype == torch.bfloat16
        and qr.device == device and qr.is_contiguous() and not qr.is_neg()
        and not qr.requires_grad
    )


def _project(qr, scale, packed, quantize, gemm):
    codes, sx, azp = quantize(qr, None, None, symmetric=True)
    if (azp is not None or codes.shape != qr.shape or codes.dtype != torch.int8
            or sx.shape != (qr.shape[0], 1) or sx.dtype != torch.float32
            or codes.device != qr.device or sx.device != qr.device
            or not codes.is_contiguous() or not sx.is_contiguous()):
        raise RuntimeError('Invalid dynamic INT8 operands for Humming WQ-B')
    out = gemm(codes, packed, sx, scale, gemm_type='dense',
               weight_format='mmac_n32', output_dtype=torch.bfloat16)
    if (out.shape != (qr.shape[0], scale.numel()) or out.dtype != torch.bfloat16
            or out.device != qr.device or not out.is_contiguous()):
        raise RuntimeError('Invalid Humming WQ-B output')
    return out


class _Projection:
    def __init__(self, attn, pack, gemm, quantize, matches, pages, check):
        self.attn = attn
        self.original = attn._wq_b_proj
        self.layer = attn.wq_b
        weight = self.layer.weight
        self.witness = self.layer._hcu_int8_empty_witness
        self.version = _version(weight)
        self.device = weight.device
        # CT has finalized [K,N] with stride (1,K). Transpose is a view.
        self.packed = pack(weight.t())
        if (self.packed.device != weight.device or self.packed.dtype != torch.int32
                or not self.packed.is_contiguous()
                or self.packed.shape != (_K // 64, _N // 32, 2, 64, 4)):
            raise RuntimeError('Unexpected Humming N32 weight layout')
        self.gemm, self.quantize = gemm, quantize
        self.matches, self.pages = matches, pages
        self.check = check
        self.reported = False

    def __call__(self, qr, qr_scale=None):
        layer = self.layer
        if (torch.compiler.is_compiling()
                or not _eligible_input(qr, qr_scale, self.device, self.pages())
                or self.attn.wq_b is not layer
                or getattr(layer, '_hcu_int8_empty_witness', None) is not self.witness
                or not self.matches(layer, self.device)
                or _version(layer.weight) != self.version
                or torch.cuda.current_device() != self.device.index
                or torch.cuda.is_current_stream_capturing()):
            return self.original(qr, qr_scale)
        out = _project(qr, layer.weight_scale, self.packed, self.quantize, self.gemm)
        if self.check:
            ref = self.original(qr, qr_scale)
            if not torch.equal(out.view(torch.int16), ref.view(torch.int16)):
                raise RuntimeError('Humming WQ-B BF16 mismatch against native projection')
            out = ref
        if not self.reported:
            _LOG.info('DSV41_PREFILL_WQB hit rows=%d check=%s layer=%s',
                      qr.shape[0], self.check, getattr(layer, 'prefix', '?'))
            self.reported = True
        return out


def _matches(layer, device):
    from ..int8_wq_b import _layer_matches
    from ..quantization.v41_int8_consumer import native_module_call

    return (_layer_matches(layer, device, indexer=False) and native_module_call(layer)
            and not layer.weight.is_neg() and not layer.weight_scale.is_neg())


def _finalize(original, attn, pack, gemm, quantize, pages, check, layer, *, strict=False):
    result = original(layer)
    if (layer is attn.wq_b and layer.weight.is_cuda
            and '_wq_b_proj' not in vars(attn) and _matches(layer, layer.weight.device)):
        try:
            attn._wq_b_proj = _Projection(attn, pack, gemm, quantize, _matches, pages, check)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            if strict:
                raise
            _LOG.warning("Humming WQ-B pack failed, keeping native: %s", exc)
    elif strict:
        raise RuntimeError("Humming WQ-B requires finalized native CT weights")
    else:
        _LOG.info('DSV41_PREFILL_WQB skipped after CT finalize layer=%s kernel=%s',
                  getattr(layer, 'prefix', '?'),
                  type(getattr(getattr(layer, 'scheme', None), 'kernel', None)).__name__)
    return result


def full_batch_layers(model):
    """Keep the replay suffix native, including the KV-only boundary layer."""
    layers = model.layers
    cut = getattr(model, 'decoder_replay_start', None)
    if (getattr(model, 'decoder_replay_layers', None) is not None
            and getattr(model, 'start_layer', None) == 0
            and getattr(model, 'end_layer', None) == len(layers)
            and type(cut) is int and 0 <= cut < len(layers)):
        return (layers[i] for i in range(cut))
    return layers


def bind(layers, cfg, mode, *, provider=None, strict=False):
    """Register only on the producer, before CT finalization and KV sizing."""
    from ..dsa_prefill_pages import active_prefill_pages, is_layer_split_mooncake_producer
    from ..environment import optional_custom_ops_allowed

    if mode not in ('check', 'run'):
        raise ValueError('HCU_DSV41_PREFILL_HUMMING_WQB must be 0, check or run')
    offload = getattr(cfg, 'offload_config', None)
    if (getattr(getattr(offload, 'uva', None), 'cpu_offload_gb', 0)
            or getattr(getattr(offload, 'prefetch', None), 'offload_group_size', 0)):
        _LOG.warning('DSV41_PREFILL_WQB skipped: packed copies require resident weights')
        return
    if (not optional_custom_ops_allowed() or not cfg.model_config.enforce_eager
            or cfg.parallel_config.prefill_context_parallel_size != 8
            or cfg.parallel_config.tensor_parallel_size != 1
            or not is_layer_split_mooncake_producer(cfg) or not torch.version.hip):
        return
    from ..fp4_indexer import Fp4LayerSplitPcpAttention
    from ..int8_wq_b import HcuDSV41Int8LinearMethod
    from vllm import _custom_ops as ops

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.gcnArchName.split(':')[0] != 'gfx938':
        return
    if provider is None:
        try:
            from humming.ops.hip_w8a8 import hip_w8a8_gemm, pack_w8a8_n32
        except (ImportError, OSError) as exc:
            if strict:
                raise
            _LOG.warning('Humming WQ-B unavailable, keeping native projection: %s', exc)
            return
    else:
        pack_w8a8_n32, hip_w8a8_gemm = provider

    count = 0
    for decoder in layers:
        attn = getattr(decoder, 'attn', None)
        if type(attn) is not Fp4LayerSplitPcpAttention:
            continue
        method = getattr(attn.wq_b, 'quant_method', None)
        if (type(method) is not HcuDSV41Int8LinearMethod
                or 'process_weights_after_loading' in vars(method)
                or '_wq_b_proj' in vars(attn)):
            continue
        method.process_weights_after_loading = partial(
            _finalize, method.process_weights_after_loading, attn, pack_w8a8_n32,
            hip_w8a8_gemm, ops.scaled_int8_quant, active_prefill_pages, mode == 'check', strict=strict)
        count += 1
    _LOG.info('DSV41_PREFILL_WQB mode=%s eligible=%d extra_weight_limit=%d MiB arch=%s cu=%d',
              mode, count, count * _K * _N // (1024 * 1024),
              props.gcnArchName, props.multi_processor_count)
    return count
