# SPDX-License-Identifier: Apache-2.0
"""Use channel INT8 projections in the owned DSV4.1 CT W4A8 models."""

import os
from types import MethodType

import torch
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
    CompressedTensorsW8A8Int8,
)

logger = init_logger(f"vllm.{__name__}")

# SGLang-DAS `python/sglang/kernels/ops/gemm/dsv41_int8.py` 的同契约入口：
# 一次 strided-batched INT8->INT32 GEMM（dsv41_int8_gemm_out）+ 一次融合 scale
# （dsv41_int8_scale_out）+ per-(group,token) 对称量化（dsv41_int8_quantize_out）。
# 这三个 op 由任务私有扩展从上游 `kernels/aot/csrc/gemm/int8_gemm_kernel.cu` 编出并注册，
# 默认关闭。只有**metadata preflight**（开关/op 是否存在/权重布局）可以回落原生；
# op 一旦下发后出现 RuntimeError 不自动重跑原生，直接抛出让本次实验失败。
_SGLANG_WOA_ENV = "HCU_DSV41_WOA_SGLANG_INT8"
_SGLANG_EXT_ENV = "HCU_DSV41_INT8_EXT"
_SGLANG_TRITON_ENV = "HCU_DSV41_SGLANG_TRITON_SCALED_MM"
# None=未决议；'active'=走 SGLang 同契约；'disabled'=开关没开；'preflight-off'=preflight 没过
_SGLANG_STATE = None
_SGLANG_OPS = None
_SGLANG_STATS = {"hits": 0, "preflight_off": 0, "zero_row_native": 0, "exec_failed": 0}


def sglang_woa_stats():
    """给验收/实验读取的实际分支命中计数（本进程）。"""
    return {"state": _SGLANG_STATE, "pid": os.getpid(), **_SGLANG_STATS}


def _sglang_preflight_off(reason):
    global _SGLANG_STATE, _SGLANG_OPS
    if _SGLANG_STATE != "preflight-off":
        _SGLANG_STATE = "preflight-off"
        _SGLANG_OPS = None
        _SGLANG_STATS["preflight_off"] += 1
        logger.warning("DSV4.1 WO-A: preflight fallback to native (%s) pid=%d", reason, os.getpid())
    return None


def _sglang_woa_ops():
    """metadata preflight：开关 -> 私有 .so -> 3 个 op。任一不过就永久返回 None。"""
    global _SGLANG_STATE, _SGLANG_OPS
    if _SGLANG_STATE is not None:
        return _SGLANG_OPS
    if os.environ.get(_SGLANG_WOA_ENV, "0").strip().lower() not in ("1", "true", "on", "yes"):
        _SGLANG_STATE = "disabled"
        return None
    extension = os.environ.get(_SGLANG_EXT_ENV)
    if extension:
        import torch.ops as _torch_ops
        try:
            # 每个 worker 进程各自加载一次任务私有扩展（同名重复加载是幂等的）。
            _torch_ops.load_library(extension)
        except (OSError, RuntimeError) as error:
            return _sglang_preflight_off(f"load_library {extension}: {error}")
    namespace = getattr(torch.ops, "sgl_kernel", None)
    try:
        _SGLANG_OPS = (
            namespace.dsv41_int8_quantize_out,
            namespace.dsv41_int8_gemm_out,
            namespace.dsv41_int8_scale_out,
        )
    except (AttributeError, RuntimeError) as error:
        return _sglang_preflight_off(f"dsv41_int8 ops {error}")
    _SGLANG_STATE = "active"
    logger.info(
        "DSV4.1 WO-A: SGLang dsv41_int8 active pid=%d plugin=%s ext=%s",
        os.getpid(), __file__, extension or "<already registered>",
    )
    return _SGLANG_OPS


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
    _bind_sglang_vocab_head(head, method)
    logger.info_once("DSV4.1 channel INT8 vocabulary projection: %s", prefix)
    return True


def _sglang_linear_int8(x, layer, sglang_ops):
    """SGLang `w8a8_int8.py: linear` 的 group=1 同契约：同一个 unpacked project。

    SGLang 里词表头走 `_grouped(..., groups=1, rank=N)` -> `dsv41_int8.project`，
    所以这里用 groups=1 的 quantize_out + gemm_out + scale_out，不引入 packed/VP。
    """
    weight = layer.weight.t()                       # CT finalize: [K, N] stride (1,K)
    weight_scale = layer.weight_scale.reshape(-1, 1)
    if not weight.is_contiguous() or not weight_scale.is_contiguous():
        return None
    if weight.dtype != torch.int8 or weight_scale.dtype != torch.float32:
        return None
    n, width = weight.shape
    if x.shape[-1] != width or weight_scale.shape != (n, 1):
        return None
    rows = x.numel() // width
    if rows == 0:
        return x.new_empty(x.shape[:-1] + (n,))
    quantize_out, gemm_out, scale_out = sglang_ops
    x3 = x.reshape(rows, 1, width).contiguous()
    q = torch.empty_like(x3, dtype=torch.int8)
    scales = torch.empty((rows, 1, 1), dtype=torch.float32, device=x.device)
    quantize_out(x3, q, scales)
    acc = torch.empty((rows, 1, n), dtype=torch.int32, device=x.device)
    gemm_out(q, weight, acc, 1, 0, False, 0)
    out = torch.empty((rows, 1, n), dtype=x.dtype, device=x.device)
    scale_out(acc, scales, weight_scale, out, 1, False)
    return out.reshape(x.shape[:-1] + (n,))


def _bind_sglang_vocab_head(head, method):
    """把词表头（lm_head / markov_w2）的 CT apply 换成 SGLang 同契约；默认关闭。

    开关没开时完全不包装，默认路径与改动前逐字同行为。
    """
    if os.environ.get(_SGLANG_WOA_ENV, "0").strip().lower() not in ("1", "true", "on", "yes"):
        return head
    original = method.apply

    def apply(layer, x, bias=None):
        sglang_ops = _sglang_woa_ops()
        if sglang_ops is not None:
            out = _sglang_linear_int8(x, layer, sglang_ops)
            if out is not None:
                _SGLANG_STATS["hits"] += 1
                if _SGLANG_STATS["hits"] == 1:
                    logger.info(
                        "DSV4.1 INT8 head: SGLang dsv41_int8 first hit pid=%d rows=%d n=%d k=%d",
                        os.getpid(), out.shape[0], out.shape[-1], x.shape[-1],
                    )
                return out if bias is None else out + bias
            _sglang_preflight_off("vocabulary head weight layout/dtype/shape")
        return original(layer, x, bias)

    method.apply = apply
    return head


def _sglang_grouped_int8(x, wo_a, groups, rank, out_dtype, sglang_ops):
    """SGLang-DAS 同契约：一次 strided-batched INT8->INT32 GEMM + 一次融合 scale。

    权重走 `wo_a.weight.t()` 的只读视图：CT finalize 后它是 [K, G*R] 且 stride (1, K)，
    转置即 checkpoint 的连续 [G*R, K]，所以每步不复制权重。
    这里只做 metadata 校验，返回 None 表示 preflight 不过；一旦下发 op，异常向上抛。
    """
    weight = wo_a.weight.t()
    weight_scale = wo_a.weight_scale.reshape(-1, 1)
    if not weight.is_contiguous() or not weight_scale.is_contiguous():
        return None
    if weight.dtype != torch.int8 or weight_scale.dtype != torch.float32:
        return None
    rows, _, width = x.shape
    if weight.shape != (groups * rank, width) or weight_scale.shape != (groups * rank, 1):
        return None
    quantize_out, gemm_out, scale_out = sglang_ops
    x = x.contiguous()
    # per-(group, token) 对称量化，与现网 scaled_int8_quant(symmetric=True) 同为 int8 + fp32 scale。
    q = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty(x.shape[:-1] + (1,), dtype=torch.float32, device=x.device)
    quantize_out(x, q, scales)
    acc = torch.empty((rows, groups, rank), dtype=torch.int32, device=x.device)
    gemm_out(q, weight, acc, groups, 0, False, 0)
    out = torch.empty((rows, groups, rank), dtype=out_dtype, device=x.device)
    scale_out(acc, scales, weight_scale, out, groups, False)
    return out.flatten(1)


def _project_wo_a(self, attn_out, positions):
    # On HCU the attention backend has already run inverse RoPE. Each WO-A
    # group has its own K inputs, so quantize each (token, group) independently.
    groups, rank = self.n_local_groups, self.o_lora_rank
    rows = attn_out.shape[0]
    if rows == 0:
        # 零行永远走原生早退，不进入 SGLang 分支（验收里单独计 zero_row_native）。
        _SGLANG_STATS["zero_row_native"] += 1
        return self._wo_b_after_wo_a(attn_out.new_empty((0, groups * rank)))
    width = self.n_local_heads * self.head_dim // groups
    x = attn_out[:, :self.n_local_heads].reshape(rows, groups, width)
    # 默认关闭的 SGLang 对齐候选。只有 metadata preflight 可以回落原生；
    # op 已下发后不吞异常、不重跑原生，否则验收无法区分“没命中”与“算错”。
    sglang_ops = _sglang_woa_ops()
    if sglang_ops is not None:
        packed = _sglang_grouped_int8(x, self.wo_a, groups, rank, attn_out.dtype, sglang_ops)
        if packed is not None:
            _SGLANG_STATS["hits"] += 1
            if _SGLANG_STATS["hits"] == 1:
                logger.info(
                    "DSV4.1 WO-A: SGLang dsv41_int8 first hit pid=%d rows=%d groups=%d rank=%d dtype=%s",
                    os.getpid(), rows, groups, rank, attn_out.dtype,
                )
            return self._wo_b_after_wo_a(packed)
        _sglang_preflight_off("wo_a weight layout/dtype/shape")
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


def _is_sglang_int8_scaled_mm_contract(input, weight, scale_a, scale_b):
    """只允许 channel-INT8 契约进入 SGLang LightOp 内核。

    `triton_scaled_mm` 是模块级函数，FP8 provider 也调同一个符号：
    `TritonFP8ScaledMMLinearKernel.apply_scaled_mm`（scaled_mm/triton.py）在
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

    module = import_module("vllm.model_executor.kernels.linear.scaled_mm.triton")
    marker = "_hcu_sglang_triton_scaled_mm"
    if getattr(module, marker, None) is not None:
        return False
    vendor = import_module("lightop.gemm_ops").triton_scaled_mm
    expected = ("a", "b", "scale_a", "scale_b", "out_dtype", "bias", "best_config")
    if tuple(inspect.signature(vendor).parameters) != expected:
        raise ValueError("LightOp triton_scaled_mm ABI changed: %s" % (inspect.signature(vendor),))
    original = module.triton_scaled_mm

    def routed(input, weight, scale_a, scale_b, out_dtype, bias=None, *args, **kwargs):
        if args or kwargs or not _is_sglang_int8_scaled_mm_contract(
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

    bound = 0
    for layer in layers:
        attn = getattr(layer, "attn", None)
        if (isinstance(attn, DeepseekV41ROCMAiterMLAAttention)
                and _is_dynamic_channel_int8(getattr(attn.wo_a, "scheme", None))):
            if quant_config is not None and attn.wo_a.weight.device.type == "cuda":
                from .quantization.v41_int8_projections import try_bind_grouped_wo_a

                if try_bind_grouped_wo_a(attn, quant_config):
                    bound += 1
                    continue
            attn._o_proj = MethodType(_project_wo_a, attn)
            bound += 1
    if bound:
        logger.info_once("DSV4.1 grouped channel INT8 WO-A: %d layers", bound)
