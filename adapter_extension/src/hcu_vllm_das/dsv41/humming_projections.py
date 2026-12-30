# SPDX-License-Identifier: Apache-2.0
"""Optional W8A8 projections on 1214 PCP8 prefill batches."""
from __future__ import annotations

from functools import partial
import logging
import os

import torch

from . import humming_backend as backend
from . import prefill_wqb

_LOG = logging.getLogger("vllm." + __name__)
# Output channels, input channels and the preferred gfx938 schedule.
_SPEC = {"gate_up": (4608, 5120, 35), "down": (5120, 2304, 34),
         "wo_b": (5120, 8192, 34), "indexer": (4096, 1280, 34),
         "engram": (25600, 6144, 19)}
_MIN_ROWS = {"gate_up": 1024, "down": 1024, "wo_b": 1024, "indexer": 2048}


def _cold_prefill(pages):
    return (pages is not None and pages.complete_prompts
            and not pages.transport_only and not pages.has_cached_prefix)


def eligible_batch(name, rows, pages):
    if name == "engram":
        # Only WKV is replaced. Lookup and cross-rank exchange stay native
        # even on first chunks and continuations validated by prefill_requests.
        return pages is not None and (
            49 <= rows <= 128 or 257 <= rows <= 640
            or 769 <= rows <= 897 or 4032 <= rows <= 4112
        )
    # On gfx938 both auto and the tuned schedules lose to native in this band.
    return (rows >= _MIN_ROWS[name] and _cold_prefill(pages)
            and not (name in ("wo_b", "gate_up") and 1536 < rows <= 1792))


def _eligible(name, x, extra, device, pages):
    if (not isinstance(x, torch.Tensor) or x.ndim != 2
            or not eligible_batch(name, x.shape[0], pages) or x.shape[1] != _SPEC[name][1]
            or not x.is_contiguous()
            or x.device != device or x.requires_grad or x.is_neg()):
        return False
    if name == "down":
        return (x.dtype == torch.int8 and isinstance(extra, torch.Tensor)
                and extra.shape == (x.shape[0], 1) and extra.dtype == torch.float32
                and extra.device == device and extra.is_contiguous() and not extra.is_neg())
    return x.dtype == torch.bfloat16 and extra is None


def _valid_weight_scale(layer, n, device):
    scale = getattr(layer, "weight_scale", None)
    return (isinstance(scale, torch.Tensor) and scale.layout == torch.strided
            and scale.dtype == torch.float32 and scale.device == device
            and scale.shape in ((n,), (n, 1)) and scale.is_contiguous() and not scale.is_neg())


class _Projection:
    def __init__(self, name, layer, original, provider, quant, pages):
        self.name, self.layer, self.original = name, layer, original
        pack, self.gemm = provider
        self.quant, self.pages = quant, pages
        self.n, self.k, self.schedule = _SPEC[name]
        self.witness = layer._hcu_int8_empty_witness
        self.device = layer.weight.device
        self.version = prefill_wqb._version(layer.weight)
        self.packed = backend.pack_projection(pack, layer.weight, self.n, self.k)
        self.reported = False

    def apply(self, layer, x, bias=None):
        return self._run(layer, x, bias)

    def apply_prequantized(self, layer, x_q, x_scale):
        return self._run(layer, x_q, x_scale)

    def allow_large_shared_input(self, layer, x):
        # Before SwiGLU, x is the MLP input [M, hidden], not the INT8 operand.
        return (layer is self.layer and x.shape[1] == self.n and x.device == self.device
                and not x.requires_grad and not torch.compiler.is_compiling()
                and not torch.cuda.is_current_stream_capturing() and _cold_prefill(self.pages()))

    def _run(self, layer, x, extra):
        if (torch.compiler.is_compiling() or layer is not self.layer
                or not _eligible(self.name, x, extra, self.device, self.pages())
                or getattr(layer, "_hcu_int8_empty_witness", None) is not self.witness
                or getattr(layer, "_hcu_int8_empty_state", None) != "ready"
                or layer.weight is not self.witness.weight or layer.weight.data_ptr() != self.witness.data_ptr
                or layer.weight.stride() != (1, self.k) or layer.weight.shape != (self.k, self.n)
                or layer.weight.is_neg() or prefill_wqb._version(layer.weight) != self.version
                or layer.scheme is not self.witness.scheme or layer.scheme.kernel is not self.witness.kernel
                or not _valid_weight_scale(layer, self.n, self.device)
                or torch.cuda.current_device() != self.device.index or torch.cuda.is_current_stream_capturing()):
            return self.original(layer, x, extra)
        rows = x.shape[0]
        if self.name == "down":
            q, sx = x, extra
        else:
            q, sx, azp = self.quant(x, None, None, symmetric=True)
            if (azp is not None or q.shape != x.shape or q.dtype != torch.int8
                    or sx.dtype != torch.float32 or sx.shape != (rows, 1)
                    or sx.device != self.device or q.device != self.device
                    or not q.is_contiguous() or not sx.is_contiguous()):
                raise RuntimeError("Invalid dynamic INT8 operands")
        # The fixed tiles lose to automatic dispatch on these smaller batches.
        schedule = 0 if rows <= 1152 else self.schedule
        if self.name == "engram":
            schedule = 51 if rows <= 64 else 11 if rows <= 128 else 19
        y = self.gemm(q, self.packed, sx, layer.weight_scale, weight_format="mmac_n32",
                      gemm_type="dense", output_dtype=torch.bfloat16, schedule_id=schedule)
        if y.shape != (rows, self.n) or y.dtype != torch.bfloat16 or y.device != self.device:
            raise RuntimeError(f"Invalid Humming output for {self.name}")
        if not self.reported:
            _LOG.info("Humming %s hit layer=%s rows=%d schedule_id=%d",
                      self.name, getattr(layer, "prefix", "?"), rows, schedule)
            self.reported = True
        return y


def _install(layer, name, provider, quant, pages, selection, index):
    from ..quantization.v41_int8_consumer import native_channel_int8_consumer

    n, k, _ = _SPEC[name]
    method = layer.quant_method
    attr = "apply_prequantized" if name == "down" else "apply"
    if (layer.bias is not None or not layer.weight.is_cuda
            or layer.weight.shape != (k, n) or layer.weight.dtype != torch.int8
            or layer.weight.stride() != (1, k) or layer.weight.is_neg()
            or not _valid_weight_scale(layer, n, layer.weight.device)
            or getattr(layer, "_hcu_int8_empty_state", None) != "ready"
            or getattr(layer, "_hcu_int8_empty_witness", None) is None
            or attr in vars(method) or not callable(getattr(method, attr, None))
            or not native_channel_int8_consumer(layer, allow_hcu_linear=True)):
        backend.fallback(name, selection, f"unsupported CT layout or consumer at layer {index}")
        return False
    op = backend.prepare_projection(name, index, selection == "humming", partial(
        _Projection, name, layer, getattr(method, attr), provider, quant, pages))
    if op is None:
        return False
    setattr(method, attr, getattr(op, attr))
    if name == "down":
        method._hcu_humming_large_down = op.allow_large_shared_input
    return True


def _targets(dec, index, extras=()):
    if "engram" in extras and index in (1, 14):
        yield "engram", getattr(getattr(dec, "engram", None), "wkv", None)
    mlp = getattr(getattr(dec, "ffn", None), "shared_experts", None)
    attn = getattr(dec, "attn", None)
    yield "gate_up", getattr(mlp, "gate_up_proj", None)
    # Only the bound INT8 forward consumes Down via apply_prequantized.
    fused = getattr(mlp, "_hcu_shared_int8_forward", None)
    if fused is not None and getattr(mlp, "forward", None) is fused:
        yield "down", getattr(mlp, "down_proj", None)
    yield "wo_b", getattr(attn, "wo_b", None)
    if index in (2, 8, 14):
        yield "indexer", getattr(getattr(attn, "indexer", None), "wq_b", None)


def bind_projections(model, cfg):
    selection = backend.mode("PROJECTIONS")
    if selection == "native":
        backend.fallback("projections", selection, "disabled")
        return
    # Without bounded replay full_batch_layers returns the entire model.
    # An explicit WQ-B mode must never expand the projection group's scope.
    layers = list(prefill_wqb.full_batch_layers(model))
    if len(model.layers) != 40 or len(layers) != 20:
        backend.fallback("projections", selection, "requires 40 layers and a 20-layer full-batch prefix")
        return
    wqb = os.getenv("HCU_DSV41_PREFILL_HUMMING_WQB", "run")
    if wqb not in ("0", "check", "run"):
        raise ValueError("HCU_DSV41_PREFILL_HUMMING_WQB must be 0, check or run")
    from . import humming_extra

    counts = {}
    extras = humming_extra.selected()
    if extras:
        humming_extra.bind_dense(model, cfg, extras, selection, counts)
    provider, reason = backend.probe(cfg, None, backend.probe_projections)
    if reason:
        backend.fallback("projections", selection, reason)
        if counts:
            _LOG.info("Humming BF16 projections installed: %s", counts)
        return

    from vllm import _custom_ops as ops
    from ..dsa_prefill_pages import active_prefill_pages
    from ..int8_wq_b import HcuDSV41Int8LinearMethod

    strict = selection == "humming"
    if wqb != "0":
        counts["wq_b"] = prefill_wqb.bind(layers, cfg, wqb, provider=provider, strict=strict)
        if strict and counts["wq_b"] != len(layers):
            raise RuntimeError("Humming WQ-B could not bind all full-batch layers")
    if "engram" in extras:
        _, reason = backend.probe(cfg, None, humming_extra.check_engram_abi)
        if reason:
            backend.fallback("engram", selection, reason)
            extras = extras - {"engram"}
    for index, dec in enumerate(layers):
        for name, layer in _targets(dec, index, extras):
            method = getattr(layer, "quant_method", None)
            if (type(method) is not HcuDSV41Int8LinearMethod
                    or "process_weights_after_loading" in vars(method)):
                backend.fallback(name, selection, f"unsupported linear method at layer {index}")
                continue
            if _install(layer, name, provider, ops.scaled_int8_quant, active_prefill_pages, selection, index):
                counts[name] = counts.get(name, 0) + 1
    if strict and not any(counts.values()):
        raise RuntimeError("Humming projections required but no projections were registered")
    _LOG.info("Humming projections installed after CT finalization: %s", counts)


def finalize_projections(model, cfg):
    """One common post-load vote, independent of local provider or hook count."""
    if cfg.parallel_config.prefill_context_parallel_size != 8:
        return bind_projections(model, cfg)
    from vllm.distributed import get_ep_group

    group = get_ep_group()
    error = None
    try:
        bind_projections(model, cfg)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = [None] * group.world_size
    with torch.inference_mode(False):
        torch.distributed.all_gather_object(errors, error, group=group.cpu_group)
    for rank, reason in enumerate(errors):
        if reason is not None:
            raise RuntimeError(f"Humming projection load failed on EP rank {rank}: {reason}")
