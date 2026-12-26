# SPDX-License-Identifier: Apache-2.0
"""Use channel INT8 projections in the owned DSV4.1 CT W4A8 models."""

from functools import lru_cache, partial
import os
from types import MethodType

import torch
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
    CompressedTensorsW8A8Int8,
)

from .adapter_api import optional_adapter_module

logger = init_logger(f"vllm.{__name__}")

# Retain the existing opt-in for this SGLang-DAS numerical contract. The
# implementation and optional HIP artifact are now owned by adapter-das.
_SGLANG_WOA_ENV = "HCU_DSV41_WOA_SGLANG_INT8"
_SGLANG_TRITON_ENV = "HCU_DSV41_SGLANG_TRITON_SCALED_MM"
_STATS = {"hits": 0, "preflight_off": 0, "zero_row_native": 0, "exec_failed": 0}


def sglang_woa_stats():
    """Existing receipt API used by projection experiments."""
    state = None
    if _STATS["hits"]:
        state = "active"
    elif _STATS["preflight_off"]:
        state = "preflight-off"
    elif not _hip_requested():
        state = "disabled"
    return {"state": state, "pid": os.getpid(), **_STATS}


def _hip_requested():
    return os.environ.get(_SGLANG_WOA_ENV, "0").strip().lower() in ("1", "true", "on", "yes")


@lru_cache(maxsize=1)
def _hip_provider():
    module = optional_adapter_module('hcu_adapter.kernels.dsv41_int8_cpp')
    provider = getattr(module, 'try_projection', None)
    if not callable(provider):
        logger.warning("DSV4.1 INT8 HIP projection API is unavailable; keeping existing provider")
        return None
    return provider


def _try_packaged_projection(x, weight, scale, projection):
    if torch.compiler.is_compiling():
        return None
    provider = _hip_provider()
    try:
        out = None if provider is None else provider(x, weight, scale)
    except (RuntimeError, ValueError):
        _STATS["exec_failed"] += 1
        raise
    if out is None:
        _STATS["preflight_off"] += 1
    else:
        _STATS["hits"] += 1
        logger.info_once("DSV4.1 INT8 HIP projection hit: %s", projection)
    return out


def _is_dynamic_channel_int8(scheme):
    return (
        isinstance(scheme, CompressedTensorsW8A8Int8)
        and scheme.strategy == "channel"
        and not scheme.is_static_input_scheme
        and scheme.input_symmetric
    )


def bind_vocab_head(head, quant_config, prefix):
    # Core constructs these two DSV4.1 vocabulary projections without CT.
    # Ask CT to select and allocate the quantized method for the actual prefix.
    if quant_config.get_scheme_dict(head, prefix) is None:
        return False
    method = quant_config.get_quant_method(head, prefix)
    if not _is_dynamic_channel_int8(getattr(head, "scheme", None)):
        raise ValueError(f"Unsupported DSV4.1 CT vocabulary projection: {prefix}")
    if head.tp_size != 1 or head.num_embeddings_per_partition != head.org_vocab_size:
        raise ValueError("DSV4.1 INT8 vocabulary projection requires an unpadded TP1 head")
    with torch.device(head.weight.device):
        method.create_weights(
            head,
            head.input_size_per_partition,
            head.output_partition_sizes,
            head.input_size,
            head.output_size,
            params_dtype=head.params_dtype,
            weight_loader=head.weight_loader,
        )
    head.quant_method = method
    head.update_param_tp_status()
    _bind_hip_vocab_head(method, prefix)
    logger.info_once("DSV4.1 channel INT8 vocabulary projection: %s", prefix)
    return True


def _bind_hip_vocab_head(method, prefix):
    if not _hip_requested():
        return
    original = method.apply

    def apply(layer, x, bias=None):
        if (not torch.compiler.is_compiling() and isinstance(x, torch.Tensor)
                and x.ndim and layer.weight.ndim == 2
                and x.shape[-1] > 0 and x.shape[-1] == layer.weight.shape[0]):
            # Keep CT finalization. Its [K,N] storage transposes back into a
            # [N,K] checkpoint-order view without copying the weight.
            width = x.shape[-1]
            x3 = x.reshape(x.numel() // width, 1, width)
            out = _try_packaged_projection(x3, layer.weight.t(), layer.weight_scale, prefix)
            if out is not None:
                out = out.reshape(x.shape[:-1] + (out.shape[-1],))
                return out if bias is None else out + bias
        return original(layer, x, bias)

    apply._hcu_sglang_hip_vocab_head = True
    method._hcu_sglang_hip_vocab_head = True
    method.apply = apply


def _try_packaged_wo_a(x, weight, scale):
    return _try_packaged_projection(x, weight, scale, "WO-A")


def _project_wo_a(self, attn_out, positions, *, try_projection=None):
    # On HCU the attention backend has already run inverse RoPE. Each WO-A
    # group has its own K inputs, so quantize each (token, group) independently.
    groups, rank = self.n_local_groups, self.o_lora_rank
    rows = attn_out.shape[0]
    if rows == 0:
        _STATS["zero_row_native"] += 1
        return self._wo_b_after_wo_a(attn_out.new_empty((0, groups * rank)))
    width = self.n_local_heads * self.head_dim // groups
    live = attn_out[:, :self.n_local_heads]
    # The packaged provider is an explicit opt-in with a different rounding
    # contract. Offer it the rows before the default grouped implementation.
    if try_projection is not None and self.wo_a.weight.shape == (width, groups * rank):
        result = try_projection(live.reshape(rows, groups, width),
                                self.wo_a.weight.t(), self.wo_a.weight_scale)
        if result is not None:
            return self._wo_b_after_wo_a(result.flatten(1))
    grouped = getattr(self, "_wo_a_grouped_int8", None)
    if grouped is not None:
        from hcu_adapter.kernels.grouped_int8_wo_a_triton import supported

        if supported(live, self.wo_a.weight, self.wo_a.weight_scale, groups, rank):
            return self._wo_b_after_wo_a(grouped(
                live, self.wo_a.weight, self.wo_a.weight_scale, groups, rank,
            ))
    x = live.reshape(rows, groups, width)
    q, scale, _ = ops.scaled_int8_quant(
        x.transpose(0, 1).reshape(groups * rows, width).contiguous(),
        symmetric=True,
    )
    q = q.view(groups, rows, width)
    scale = scale.view(groups, rows, 1)
    # CT finalizes WO-A as [K, G*R], with one scale per output channel.
    weight = self.wo_a.weight.split(rank, dim=1)
    weight_scale = self.wo_a.weight_scale.reshape(-1, 1).split(rank, dim=0)
    out = [
        torch.ops.vllm.int8_scaled_mm_func(
            q[g], weight[g], scale[g], weight_scale[g], attn_out.dtype, None,
        )
        for g in range(groups)
    ]
    return self._wo_b_after_wo_a(torch.stack(out, dim=1).flatten(1))


def _project_checkpoint_wo_a(self, attn_out, positions):
    # The upstream load method retains [G*R, K]. Its transpose is the exact
    # [K, G*R] view consumed by our decode kernel; no weight copy is required.
    from .dsa_prefill_pages import active_prefill_pages

    fallback = self._wo_a_checkpoint_projection
    # Page plans are host-side state for eager LayerSplit prefills. Do not
    # trace ContextVar.get or freeze its value into a reusable decode graph.
    if not torch.compiler.is_compiling():
        pages = active_prefill_pages()
        if pages is not None and not pages.transport_only:
            return fallback(attn_out, positions)
    # Keep the explicitly selected eager provider and its preflight fallback
    # together under their checkpoint owner. Compiled decode skips this eager
    # provider, so it must also skip the owner's host-side page-plan lookup.
    if (not torch.compiler.is_compiling()
            and getattr(self, "_hcu_grouped_int8_candidate", None) is not None):
        return fallback(attn_out, positions)
    groups, rank = self.n_local_groups, self.o_lora_rank
    if attn_out.shape[0] == 0:
        return self._wo_b_after_wo_a(attn_out.new_empty((0, groups * rank)))
    from hcu_adapter.kernels.grouped_int8_wo_a_triton import supported

    weight = self.wo_a.weight
    live = attn_out[:, :self.n_local_heads]
    if (isinstance(weight, torch.Tensor) and weight.ndim == 2
            and supported(live, weight.T, self.wo_a.weight_scale, groups, rank)):
        return self._wo_b_after_wo_a(self._wo_a_grouped_int8(
            live, weight.T, self.wo_a.weight_scale, groups, rank,
        ))
    return fallback(attn_out, positions)


def _is_sglang_int8_scaled_mm_contract(input, weight, scale_a, scale_b):
    """只允许 channel-INT8 契约进入 SGLang LightOp 内核。

    `triton_scaled_mm` 是模块级函数，FP8 provider 也调同一个符号：
    `TritonFp8LinearKernel.apply_scaled_mm`（scaled_mm/triton.py）在
    `VLLM_BATCH_INVARIANT=1` + ROCm 时会被 force 到这个 Triton 实现，传进来的是 fp8
    张量与 fp8 scale。全局重绑若不判 dtype，fp8 的位模式会被 INT8 内核算成整数，
    错误是静默的（不崩、不报错），所以入口先做类型闸门，其余一律回落原生。
    """
    return (
        getattr(input, "dtype", None) is torch.int8
        and getattr(weight, "dtype", None) is torch.int8
        and getattr(scale_a, "dtype", None) is torch.float32
        and getattr(scale_b, "dtype", None) is torch.float32
    )


def install_sglang_triton_scaled_mm():
    """①普通 CT W8A8 INT8：把 Core 的 scaled_mm 全局换成 SGLang `quant_ops.triton_scaled_mm`。

    SGLang `compressed_tensors/quant_ops.py:27-37` 就是转调
    `lightop.gemm_ops.triton_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias, best_config)`，
    所以这里做同签名重绑；默认关闭，ABI 不符直接报错而不是静默。
    重绑是进程级的：只有 int8 权重/激活 + fp32 scale 才转发，其他 dtype（FP8）回落原生。
    """
    if os.environ.get(_SGLANG_TRITON_ENV, "0").strip().lower() not in ("1", "true", "on", "yes"):
        return False
    import inspect
    from importlib import import_module

    module = import_module("vllm.model_executor.kernels.linear.int8.triton")
    marker = "_hcu_sglang_triton_scaled_mm"
    if getattr(module, marker, None) is not None:
        return False
    vendor = import_module("lightop.gemm_ops").triton_scaled_mm
    expected = ("a", "b", "scale_a", "scale_b", "out_dtype", "bias", "best_config")
    if tuple(inspect.signature(vendor).parameters) != expected:
        raise ValueError("LightOp triton_scaled_mm ABI changed: %s" % (inspect.signature(vendor),))
    from hcu_adapter.bridges.vllm_scaled_mm import requires_native_scaled_mm

    original = module.triton_scaled_mm
    corrections = tuple(inspect.signature(original).parameters)[6:]

    def routed(input, weight, scale_a, scale_b, out_dtype, bias=None, *args, **kwargs):
        if requires_native_scaled_mm(corrections, args, kwargs) or not _is_sglang_int8_scaled_mm_contract(
                input, weight, scale_a, scale_b):
            return original(input, weight, scale_a, scale_b, out_dtype, bias, *args, **kwargs)
        return vendor(input, weight, scale_a, scale_b, out_dtype, bias, None)

    module.triton_scaled_mm = routed
    setattr(module, marker, routed)
    logger.info("DSV4.1 CT INT8: SGLang LightOp triton_scaled_mm active pid=%d", os.getpid())
    return True


def bind_wo_a(layers, quant_config=None):
    from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

    install_sglang_triton_scaled_mm()
    try_projection = _try_packaged_wo_a if _hip_requested() else None

    bound = 0
    for layer in layers:
        attn = getattr(layer, "attn", None)
        if (isinstance(attn, DeepseekV41ROCMAiterMLAAttention)
                and _is_dynamic_channel_int8(getattr(attn.wo_a, "scheme", None))):
            # Qualify the owned instance before compilation/capture. Other
            # devices and unsupported metadata retain the original INT8 path.
            attn._wo_a_grouped_int8 = None
            weight = attn.wo_a.weight
            if weight.device.type == "cuda" and torch.version.hip is not None:
                arch = torch.cuda.get_device_properties(weight.device).gcnArchName.split(":")[0]
                if arch == "gfx938":
                    # The paired kernel ships in a later adapter build than the
                    # declared hcu-adapter floor. Retain the existing channel
                    # INT8 projection instead of failing model construction.
                    # An import failure inside an installed module propagates.
                    kernel = optional_adapter_module(
                        "hcu_adapter.kernels.grouped_int8_wo_a_triton"
                    )
                    if kernel is None:
                        logger.warning_once(
                            "DSV4.1 grouped channel INT8 WO-A skipped because this "
                            "adapter build has no "
                            "hcu_adapter.kernels.grouped_int8_wo_a_triton"
                        )
                    else:
                        attn._wo_a_grouped_int8 = kernel.grouped_int8_wo_a
            if quant_config is not None and weight.device.type == "cuda":
                from .quantization.v41_int8_projections import try_bind_grouped_wo_a

                if try_bind_grouped_wo_a(attn, quant_config, try_projection=try_projection):
                    if attn._wo_a_grouped_int8 is not None:
                        attn._wo_a_checkpoint_projection = attn._o_proj
                        attn._o_proj = MethodType(_project_checkpoint_wo_a, attn)
                    bound += 1
                    continue
            project = MethodType(_project_wo_a, attn)
            attn._o_proj = project if try_projection is None else partial(
                project, try_projection=try_projection)
            bound += 1
    if bound:
        logger.info_once("DSV4.1 grouped channel INT8 WO-A: %d layers", bound)
