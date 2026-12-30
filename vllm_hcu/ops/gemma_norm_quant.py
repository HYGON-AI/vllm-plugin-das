"""Opt-in gfx936 BF16 Gemma norm and dynamic INT8 operand fusion.

Normalization may differ by one BF16 ULP from LightOp. Quantization must
exactly match LightOp applied to the returned BF16 carrier. Model accuracy
qualification is required before enabling this experiment in a profile.
"""
from functools import cache
import inspect
import sys
from types import MethodType
import weakref

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from vllm.logger import init_logger

from vllm_hcu.platforms.gemma_policy import fusion_available, requested_flags

logger = init_logger("vllm." + __name__)
ENABLED, COMPILED_ENABLED, BOUND_ONLY, AUDIT = requested_flags()
_CARRIER_ATTRIBUTE = "_hcu_gemma_norm_quanted"
_PRODUCER_ATTRIBUTE = "_hcu_gemma_norm_producer_ref"
_VERSION_ATTRIBUTE = "_hcu_gemma_norm_carrier_version"
_STOCK_MODULES = {
    "Qwen3_5DecoderLayer": "vllm.model_executor.models.qwen3_5",
    "Qwen3NextAttention": "vllm.model_executor.models.qwen3_next",
    "QwenGatedDeltaNetAttention": "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "HcuGemmaRMSNorm": "vllm_hcu.ops.gemma_rms_norm",
    "QKVParallelLinear": "vllm_hcu.model_executor.layers.linear",
    "MergedColumnParallelLinear": "vllm_hcu.model_executor.layers.linear",
}


def fusion_enabled(*, compiled=False):
    """Construction, production and consumption share one effective policy."""
    return (COMPILED_ENABLED if compiled else ENABLED) and fusion_available()


def hooks_allow(producer, consumer=None):
    """Recheck hooks at execution, including hooks added after binding."""
    from torch.nn.modules import module as module_hooks

    parents = getattr(producer, '_hcu_gemma_input_parent_refs', ())
    parent_hooks = any(reference() is None or reference()._forward_pre_hooks
                       for reference in parents)
    return not (parent_hooks or getattr(producer, '_forward_hooks', None)
                or getattr(producer, '_forward_pre_hooks', None)
                or (consumer is not None and getattr(consumer, '_forward_pre_hooks', None))
                or module_hooks._global_forward_hooks
                or module_hooks._global_forward_pre_hooks)


def _version(x):
    try:
        return x._version
    except RuntimeError:
        # Inference tensors deliberately have no version counter.
        return None


@cache
def _gfx936(device):
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx936"


@triton.jit
def _native_bf16(value):
    # LightOp uses c10 BF16 conversion (canonical NaN 0x7fc0), whereas
    # Triton's conversion emits 0x7fff. Preserve finite bits and match the
    # native payload for every NaN, including warmup's undefined inputs.
    bits = value.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    bits = tl.where((bits & 0x7fff) > 0x7f80, 0x7fc0, bits).to(tl.uint16)
    return bits.to(tl.bfloat16, bitcast=True)


@triton.jit
def _kernel(X, R, W, Y, Q, S, HAS_RES: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 2048)
    value = tl.load(X + row * 2048 + col).to(tl.float32)
    if HAS_RES:
        value += tl.load(R + row * 2048 + col).to(tl.float32)
        tl.store(R + row * 2048 + col, _native_bf16(value))
    variance = tl.sum(value * value, 0) / 2048
    inverse = tl.rsqrt(variance + 1e-6)
    weight = tl.load(W + col).to(tl.float32) + 1.0
    normalized = _native_bf16((value * inverse) * weight)
    tl.store(Y + row * 2048 + col, normalized)
    fp32 = normalized.to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(fp32), 0), 1e-10)
    tl.store(Q + row * 2048 + col, libdevice.nearbyint(fp32 * (127.0 / peak)).to(tl.int8))
    tl.store(S + row, peak / 127.0)


def discard(x):
    # In-place residual normalization can reuse a previous carrier object.
    # Never leave its old operand attached after a later normalization.
    for name in (_CARRIER_ATTRIBUTE, _PRODUCER_ATTRIBUTE, _VERSION_ATTRIBUTE):
        if hasattr(x, name):
            delattr(x, name)


def supports(x, residual, weight, eps, minimum_rows=8192):
    if torch.compiler.is_compiling():
        return False
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2
            and x.shape[1] == 2048 and minimum_rows <= x.shape[0] <= 65535
            and x.is_contiguous() and not torch.is_grad_enabled() and eps == 1e-6
            and weight.shape == (2048,) and weight.dtype == x.dtype
            and weight.device == x.device and weight.is_contiguous()):
        return False
    if residual is not None and not (residual.shape == x.shape
            and residual.dtype == x.dtype and residual.device == x.device
            and residual.is_contiguous() and residual.data_ptr() != x.data_ptr()):
        return False
    return _gfx936(x.device)


def _execute(x, residual, weight):
    audit = AUDIT and not torch.cuda.is_current_stream_capturing()
    if audit:
        reference_x = x.clone()
        reference_r = residual.clone() if residual is not None else None
    output = x if residual is not None else torch.empty_like(x)
    quanted = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    _kernel[(x.shape[0],)](x, residual, weight, output, quanted, scale,
                         residual is not None, num_warps=4 if residual is not None else 2,
                         num_stages=1, enable_fp_fusion=False)
    if audit:
        from lightop.quant import per_token_quant_int8

        reference_y, reference_q, _ = _native(reference_x, reference_r, weight, 1e-6)
        own_q, own_s = per_token_quant_int8(output)
        ulp = int((output.view(torch.int16).int() - reference_y.view(torch.int16).int()).abs().max())
        qdelta = int((quanted.int() - reference_q.int()).abs().max())
        exact_quant = torch.equal(quanted, own_q) and torch.equal(scale.view(torch.int32), own_s.view(torch.int32))
        exact_residual = reference_r is None or torch.equal(residual.view(torch.int16), reference_r.view(torch.int16))
        if not (ulp <= 1 and qdelta <= 1 and exact_quant and exact_residual):
            raise RuntimeError(f"Gemma fusion shadow failed: ULP={ulp} INT8={qdelta} own_quant={exact_quant} residual={exact_residual}")
        logger.info("HCU Gemma norm quant shadow_pass rows=%d residual=%s max_bf16_ulp=%d max_int8_delta=%d own_quant=bitwise residual_state=bitwise",
                    x.shape[0], residual is not None, ulp, qdelta)
    logger.info_once("HCU Gemma norm quant selected; gfx936 BF16 width2048")
    return output, quanted, scale


def apply(x, residual, weight, producer=None):
    output, quanted, scale = _execute(x, residual, weight)
    setattr(output, _CARRIER_ATTRIBUTE, (quanted, scale))
    setattr(output, _PRODUCER_ATTRIBUTE, weakref.ref(producer) if producer is not None else None)
    setattr(output, _VERSION_ATTRIBUTE, _version(output))
    return output


def _native(x, residual, weight, eps):
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.ops.gemma_rms_norm import _lightop_norm

    out = torch.empty_like(x) if residual is None else None
    output = _lightop_norm(x, residual, weight, eps, out=out)
    return output, *per_token_quant_int8(output)


@torch.library.custom_op("vllm_hcu::gemma_norm_quant", mutates_args=())
def compiled_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if supports(x, None, weight, eps, minimum_rows=1):
        return _execute(x, None, weight)
    return _native(x, None, weight, eps)


@compiled_norm.register_fake
def _fake_norm(x, weight, eps):
    return torch.empty_like(x), torch.empty_like(x, dtype=torch.int8), torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)


@torch.library.custom_op("vllm_hcu::gemma_add_norm_quant_", mutates_args=("x", "residual"))
def compiled_add_norm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    if supports(x, residual, weight, eps, minimum_rows=1):
        _, q, s = _execute(x, residual, weight)
    else:
        _, q, s = _native(x, residual, weight, eps)
    return q, s


@compiled_add_norm.register_fake
def _fake_add_norm(x, residual, weight, eps):
    return torch.empty_like(x, dtype=torch.int8), torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)


def supports_graph(x, residual, weight, eps):
    # Host geometry only: device inspection and unsupported sizes fall back
    # inside the opaque op, without a symbolic row threshold in Dynamo.
    return (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2
            and x.shape[1] == 2048 and x.is_contiguous() and eps == 1e-6
            and weight.shape == (2048,) and weight.dtype == x.dtype
            and weight.device == x.device and weight.is_contiguous()
            and not torch.is_grad_enabled()
            and (residual is None or (residual.shape == x.shape and residual.dtype == x.dtype
                                     and residual.device == x.device and residual.is_contiguous())))


def _stock_type(name):
    # Resolve only modules already loaded by the worker. A subclass can have
    # a perfectly ordinary forward declaration and still mutate its input.
    source = _STOCK_MODULES.get(name)
    module = sys.modules.get(source)
    cls = vars(module).get(name) if module is not None else None
    if isinstance(cls, type) and cls.__module__ == source and cls.__qualname__ == name:
        return cls
    return None


def _declared_path(module):
    """Record class declarations, never a decorator or a bound instance."""
    if type(module) is not _stock_type(type(module).__name__):
        return ()
    entries = []
    for name in ("forward", "forward_hip", "forward_cuda", "_forward_with_hcu_quanted"):
        owner = next((base for base in type(module).__mro__ if name in vars(base)), None)
        if owner is None:
            continue
        fn = vars(owner)[name]
        if (not inspect.isfunction(fn) or hasattr(fn, "__wrapped__") or fn.__code__.co_name != name
                or fn.__qualname__ != f"{owner.__qualname__}.{name}"
                or fn.__module__ != owner.__module__):
            return ()
        entries.append((name, fn, fn.__code__))
    # CustomOp and GDN can cache a different bound method on the instance.
    if hasattr(module, "_forward_method"):
        dispatch = getattr(module._forward_method, "__func__", None)
        if not any(dispatch is fn for _, fn, _ in entries):
            return ()
        entries.append(("_forward_method", dispatch, dispatch.__code__))
    return tuple(entries)


def _unchanged(module, entries):
    from vllm_hcu.patch.worker.op_opt._common import has_vision_call_override

    if not entries or has_vision_call_override(module):
        return False
    for name, expected, code in entries:
        current = getattr(module, name, None)
        if (not isinstance(current, MethodType) or current.__self__ is not module
                or current.__func__ is not expected or current.__func__.__code__ is not code):
            return False
    return True


def _direct_path(norm, layer):
    # Inference tensors have no version counter. A wrapper can write in place
    # between normalization and projection without changing the tensor identity.
    attention = norm._hcu_gemma_input_parent_refs[0]()
    decoder_ref, names, entries = layer._hcu_gemma_entries
    decoder = decoder_ref()
    return (getattr(decoder, "input_layernorm", None) is norm
            and getattr(decoder, names[0], None) is attention
            and getattr(attention, names[1], None) is layer
            and all(_unchanged(module, methods) for module, methods in
                    zip((decoder, norm, attention, layer), entries)))


def bind_model(model):
    """Bind the stock Qwen Norm -> input projection path for compilation.

    The compiled carrier assumes that this direct path does not write the
    returned Norm tensor before the projection. Unknown implementations
    skip binding and quantize their current input instead. Eager calls
    never consume the module carrier, including with the compile flag enabled:
    inference tensors have no version counter that could prove no intervening
    write. No device value or version counter is read while tracing a graph.
    """
    if not fusion_enabled(compiled=True):
        return
    from vllm.model_executor.models.utils import PPMissingLayer

    layers = model.language_model.model.layers
    if not layers:
        raise RuntimeError("No Gemma normalization producers bound")
    bindings = []
    for index, layer in enumerate(layers):
        if isinstance(layer, PPMissingLayer):
            continue
        norm = getattr(layer, "input_layernorm", None)
        names = ("linear_attn", "in_proj_qkvz")
        attention = getattr(layer, names[0], None)
        projection = getattr(attention, names[1], None)
        if projection is None:
            names = ("self_attn", "qkv_proj")
            attention = getattr(layer, names[0], None)
            projection = getattr(attention, names[1], None)
        entries = tuple(_declared_path(m) for m in (layer, norm, attention, projection))
        if not all(entries):
            continue
        method = getattr(projection, "quant_method", None)
        if not (norm is not None and projection is not None
                and getattr(projection, "tp_size", None) == 1
                and callable(getattr(method, "supports_quanted_inputs", None))
                and method.supports_quanted_inputs()
                and getattr(projection, "weight", None) is not None
                and projection.weight.dtype == torch.int8):
            dtype = getattr(getattr(projection, "weight", None), "dtype", None)
            raise RuntimeError(
                "Gemma module fusion requires an explicit TP1 INT8 input projection "
                f"per decoder layer (layer={index}, tp_size={getattr(projection, 'tp_size', None)}, dtype={dtype})"
            )
        bindings.append((norm, projection, weakref.ref(attention), (weakref.ref(layer), names, entries)))

    # Validate the entire model before publishing any producer/consumer pair.
    for norm, projection, parent, entries in bindings:
        norm._hcu_gemma_bound = True
        norm._hcu_gemma_packed = None
        # Attention's input hook runs between this norm and its projection.
        # Weak references preserve the module/state_dict ownership tree.
        object.__setattr__(norm, "_hcu_gemma_input_parent_refs", (parent,))
        # The norm is already registered in the decoder. This non-owning
        # reference creates neither duplicate state_dict entries nor cycles.
        object.__setattr__(projection, "_hcu_gemma_norm_producer", norm)
        projection._hcu_gemma_entries = entries
    logger.info("HCU Gemma module producers bound count=%d", len(bindings))
    if BOUND_ONLY:
        logger.info("HCU Gemma bound-only quantization enabled; unbound norms keep native RMS")


@torch.library.custom_op("vllm_hcu::gemma_quant_operand_audit", mutates_args=())
def _compiled_operand_audit(q: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # A trace-time Python log cannot prove consumption by an executed graph.
    # Audit-only clones preserve exact values and satisfy custom-op alias rules.
    assert q.dtype == torch.int8 and scale.dtype == torch.float32
    logger.info("HCU Gemma norm quant operand_consumed rows=%d projection=compiled_module_carrier", q.shape[0])
    return q.clone(), scale.clone()


@_compiled_operand_audit.register_fake
def _compiled_operand_audit_fake(q, scale):
    return torch.empty_like(q), torch.empty_like(scale)


def take(layer, x):
    """Consume once on the bound, compiled, direct path; otherwise requantize."""
    from vllm_hcu.patch.worker.op_opt._common import has_vision_quant_override

    if COMPILED_ENABLED:
        producer = getattr(layer, "_hcu_gemma_norm_producer", None)
        if producer is not None:
            packed = producer._hcu_gemma_packed
            producer._hcu_gemma_packed = None
            if not torch.compiler.is_compiling():
                # Identity cannot detect an eager x.neg_(), especially for
                # inference tensors. Requantize x without a device readback.
                discard(x)
                return None
            if (packed is not None and packed[0] is x
                    and fusion_enabled(compiled=True) and hooks_allow(producer, layer)
                    and _direct_path(producer, layer) and not has_vision_quant_override(layer)
                    and not (getattr(layer, 'input_is_parallel', True) is False
                             and getattr(layer, 'tp_size', 1) > 1)):
                if AUDIT:
                    return _compiled_operand_audit(packed[1], packed[2])
                return packed[1], packed[2]
        return None
    if torch.compiler.is_compiling():
        return None
    packed = getattr(x, _CARRIER_ATTRIBUTE, None)
    if packed is None:
        return None
    if not fusion_enabled():
        discard(x)
        return None
    reference = getattr(x, _PRODUCER_ATTRIBUTE, None)
    producer = reference() if reference is not None else None
    version = getattr(x, _VERSION_ATTRIBUTE, None)
    # A module binding cannot rule out an in-place write in eager mode.
    safe = (version is not None and version == _version(x)
            and producer is not None and hooks_allow(producer, layer)
            # A wrapped projection can still change x after this version check.
            and _unchanged(layer, _declared_path(layer)) and not has_vision_quant_override(layer)
            and not (getattr(layer, 'input_is_parallel', True) is False
                     and getattr(layer, 'tp_size', 1) > 1))
    discard(x)
    method = layer.quant_method
    if (not safe or not callable(getattr(method, "supports_quanted_inputs", None))
            or not method.supports_quanted_inputs()
            or getattr(layer, "weight", None) is None or layer.weight.dtype != torch.int8):
        return None
    if AUDIT:
        logger.info("HCU Gemma norm quant operand_consumed rows=%d projection=%s", x.shape[0], type(layer).__name__)
    return packed
