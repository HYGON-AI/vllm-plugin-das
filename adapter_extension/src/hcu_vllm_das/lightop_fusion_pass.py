# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Unified Post-Grad Inductor fusion & lowering pass for vetted LightOp ops.

Runs inside vLLM 0.36's ``PostGradPassManager`` *after* Core's official
``RMSNormQuantFusionPass`` and ``ActivationQuantFusionPass`` (preserving
upstream-first priority) and *before* ``VllmIRLoweringPass`` and
``FixFunctionalizationPass``.

Vetted patterns covered across model families (gfx936 & gfx938):
  1. SiluAndMul + dynamic per-token INT8 quant -> ``fuse_silu_mul_per_token_quant``
  2. SiluAndMul + dynamic per-token FP8 quant  -> ``fuse_silu_mul_per_token_quant`` (gfx938)
  3. FusedAddRMSNorm + dynamic per-token INT8  -> ``rms_norm_dynamic_per_token_quant_sglang``
  4. Core RMS/AddRMS + dynamic per-token FP8   -> ``rms_norm_per_token_fp8_quant`` (gfx938)
  5. GemmaRMS / GemmaAddRMS + dynamic FP8      -> ``gemma_rms_norm_per_token_fp8_quant`` (gfx938)
  6. GemmaRMS + dynamic per-token INT8         -> ``gemma_rms_norm_per_token_int8_quant``
  7. Standalone SiluAndMul                     -> ``fuse_silu_and_mul``
  8. Standalone compiled GemmaRMS / GemmaAddRMS -> ``gemma_rmsnorm`` / ``gemma_fused_add_rmsnorm``

Disabled completely when ``VLLM_HCU_USE_CUSTOM_OPS=0`` or
``VLLM_BATCH_INVARIANT=1``; also respects Core ``PassConfig`` flags and
per-operator ``compilation_config.custom_ops`` opt-outs.
"""

from __future__ import annotations

from functools import lru_cache, wraps
import math
import operator
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from torch import fx

from .environment import gemma_rms_norm_enabled, optional_custom_ops_allowed

_LOCK = threading.Lock()
_OPS_REGISTERED = False
_PASS_MANAGER_HOOKED = False
_LIGHTOP_CACHE: dict[str, Any] = {}
_UNAVAILABLE = object()


def _logger():
    from vllm.logger import init_logger

    return init_logger(f"vllm.{__name__}")


@lru_cache(maxsize=None)
def _device_arch(device_index: int = 0) -> str:
    try:
        import torch

        if not torch.cuda.is_available():
            return ""
        props = torch.cuda.get_device_properties(device_index)
        return getattr(props, "gcnArchName", "").split(":")[0]
    except Exception:
        return ""


def _current_device_index() -> int:
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.current_device())
    except Exception:
        pass
    return 0


def _visible_device_arches() -> tuple[str, ...]:
    try:
        import torch

        if not torch.cuda.is_available():
            return ()
        count = int(torch.cuda.device_count())
        return tuple(_device_arch(i) for i in range(count))
    except Exception:
        return ()


def _node_device_index(node: Any) -> int | None:
    val = _node_val(node)
    if val is None:
        return None
    dev = getattr(val, "device", None)
    if dev is None or getattr(dev, "type", None) != "cuda":
        return None
    idx = getattr(dev, "index", None)
    if isinstance(idx, int) and idx >= 0:
        return idx
    return None


def _is_fp8_device_supported(*nodes: Any) -> bool:
    """True only when every non-None node carries a concrete gfx938 CUDA device index."""
    seen: int | None = None
    for node in nodes:
        if node is None:
            continue
        idx = _node_device_index(node)
        if idx is None:
            return False
        if seen is None:
            seen = idx
        elif idx != seen:
            return False
    return seen is not None and _device_arch(seen) == "gfx938"


def _resolve_lightop(module_name: str, attr: str):
    key = f"{module_name}.{attr}"
    cached = _LIGHTOP_CACHE.get(key)
    if cached is _UNAVAILABLE:
        return None
    if cached is not None:
        return cached
    with _LOCK:
        cached = _LIGHTOP_CACHE.get(key)
        if cached is _UNAVAILABLE:
            return None
        if cached is not None:
            return cached
        try:
            import importlib

            mod = importlib.import_module(module_name)
            fn = getattr(mod, attr, None)
            if not callable(fn):
                _LIGHTOP_CACHE[key] = _UNAVAILABLE
                return None
            _LIGHTOP_CACHE[key] = fn
            return fn
        except Exception:
            _LIGHTOP_CACHE[key] = _UNAVAILABLE
            return None


def _has_lightop(module_name: str, attr: str) -> bool:
    return _resolve_lightop(module_name, attr) is not None


# ---------------------------------------------------------------------------
# Registered torch custom ops (functional wherever possible, alias-safe)
# ---------------------------------------------------------------------------


def _silu_mul_int8_quant_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    fn = _resolve_lightop("lightop.activation", "fuse_silu_mul_per_token_quant")
    if fn is None:
        raise RuntimeError("lightop.activation.fuse_silu_mul_per_token_quant unavailable")
    x_c = x if x.is_contiguous() else x.contiguous()
    d = x_c.shape[-1] // 2
    scale_shape = (*x_c.shape[:-1], 1)
    if x_c.numel() == 0:
        return (
            torch.empty((*x_c.shape[:-1], d), dtype=torch.int8, device=x_c.device),
            torch.empty(scale_shape, dtype=torch.float32, device=x_c.device),
        )
    x_2d = x_c.view(-1, x_c.shape[-1])
    out_q = torch.empty((x_2d.shape[0], d), dtype=torch.int8, device=x_c.device)
    out_s = torch.empty((x_2d.shape[0], 1), dtype=torch.float32, device=x_c.device)
    fn(x_2d, output=out_q, scales=out_s, dtype=torch.int8)
    return out_q.view(*x_c.shape[:-1], d), out_s.view(scale_shape)


def _silu_mul_int8_quant_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    d = x.shape[-1] // 2
    return (
        torch.empty((*x.shape[:-1], d), dtype=torch.int8, device=x.device),
        torch.empty((*x.shape[:-1], 1), dtype=torch.float32, device=x.device),
    )


def _silu_mul_fp8_quant_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    fn = _resolve_lightop("lightop.activation", "fuse_silu_mul_per_token_quant")
    if fn is None:
        raise RuntimeError("lightop.activation.fuse_silu_mul_per_token_quant unavailable")
    x_c = x if x.is_contiguous() else x.contiguous()
    d = x_c.shape[-1] // 2
    scale_shape = (*x_c.shape[:-1], 1)
    if x_c.numel() == 0:
        return (
            torch.empty((*x_c.shape[:-1], d), dtype=torch.float8_e4m3fn, device=x_c.device),
            torch.empty(scale_shape, dtype=torch.float32, device=x_c.device),
        )
    x_2d = x_c.view(-1, x_c.shape[-1])
    out_q = torch.empty((x_2d.shape[0], d), dtype=torch.float8_e4m3fn, device=x_c.device)
    out_s = torch.empty((x_2d.shape[0], 1), dtype=torch.float32, device=x_c.device)
    fn(x_2d, output=out_q, scales=out_s, dtype=torch.float8_e4m3fn)
    return out_q.view(*x_c.shape[:-1], d), out_s.view(scale_shape)


def _silu_mul_fp8_quant_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    d = x.shape[-1] // 2
    return (
        torch.empty((*x.shape[:-1], d), dtype=torch.float8_e4m3fn, device=x.device),
        torch.empty((*x.shape[:-1], 1), dtype=torch.float32, device=x.device),
    )


def _silu_and_mul_impl(x: torch.Tensor) -> torch.Tensor:
    import torch

    fn = _resolve_lightop("lightop.activation", "fuse_silu_and_mul")
    if fn is None:
        raise RuntimeError("lightop.activation.fuse_silu_and_mul unavailable")
    x_c = x if x.is_contiguous() else x.contiguous()
    d = x_c.shape[-1] // 2
    out = torch.empty((*x_c.shape[:-1], d), dtype=x_c.dtype, device=x_c.device)
    if x_c.numel() == 0:
        return out
    fn(x_c.view(-1, x_c.shape[-1]), out.view(-1, d))
    return out


def _silu_and_mul_fake(x: torch.Tensor) -> torch.Tensor:
    import torch

    return torch.empty(
        (*x.shape[:-1], x.shape[-1] // 2), dtype=x.dtype, device=x.device
    )


def _fused_add_rmsnorm_int8_quant_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    fn = _resolve_lightop("lightop.norm", "rms_norm_dynamic_per_token_quant_sglang")
    if fn is None:
        raise RuntimeError(
            "lightop.norm.rms_norm_dynamic_per_token_quant_sglang unavailable"
        )
    x_c = x if x.is_contiguous() else x.contiguous()
    r_c = residual if residual.is_contiguous() else residual.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    scale_shape = (*x_c.shape[:-1], 1)
    if x_c.numel() == 0:
        return (
            torch.empty_like(x_c, dtype=torch.int8),
            torch.empty(scale_shape, dtype=torch.float32, device=x_c.device),
            torch.empty_like(r_c),
        )
    h = x_c.shape[-1]
    x_2d = x_c.view(-1, h)
    r_2d = r_c.view(-1, h)
    r_out_2d = torch.empty_like(r_2d)
    q, s = fn(
        x_2d,
        w_c,
        float(epsilon),
        torch.int8,
        residual=r_2d,
        update_input=False,
        residual_output=r_out_2d,
    )
    return q.view_as(x_c), s.view(scale_shape), r_out_2d.view_as(r_c)


def _fused_add_rmsnorm_int8_quant_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    del weight, epsilon
    return (
        torch.empty(
            x.shape,
            dtype=torch.int8,
            device=x.device,
            memory_format=torch.contiguous_format,
        ),
        torch.empty(
            (*x.shape[:-1], 1),
            dtype=torch.float32,
            device=x.device,
            memory_format=torch.contiguous_format,
        ),
        torch.empty(
            residual.shape,
            dtype=residual.dtype,
            device=residual.device,
            memory_format=torch.contiguous_format,
        ),
    )


def _rms_norm_fp8_quant_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    fn = _resolve_lightop("lightop.norm", "rms_norm_per_token_fp8_quant")
    if fn is None:
        raise RuntimeError("lightop.norm.rms_norm_per_token_fp8_quant unavailable")
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    scale_shape = (*x_c.shape[:-1], 1)
    if x_c.numel() == 0:
        return (
            torch.empty_like(x_c, dtype=torch.float8_e4m3fn),
            torch.empty(scale_shape, dtype=torch.float32, device=x_c.device),
        )
    q, s = fn(x_c.view(-1, x_c.shape[-1]), w_c, float(epsilon), fp8type=0, residual=None, update_input=False)
    return q.view_as(x_c), s.view(scale_shape)


def _rms_norm_fp8_quant_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    del weight, epsilon
    return (
        torch.empty(
            x.shape,
            dtype=torch.float8_e4m3fn,
            device=x.device,
            memory_format=torch.contiguous_format,
        ),
        torch.empty(
            (*x.shape[:-1], 1),
            dtype=torch.float32,
            device=x.device,
            memory_format=torch.contiguous_format,
        ),
    )


def _add_rms_norm_fp8_quant_impl(
    result: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    residual: torch.Tensor,
) -> None:
    import torch

    op_fn = _resolve_lightop("lightop.op", "rms_norm_fp8_quant")
    if op_fn is None:
        raise RuntimeError("lightop.op.rms_norm_fp8_quant unavailable")
    if x.numel() == 0:
        return
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    op_fn(
        result.view(torch.uint8),
        x_c,
        w_c,
        scale,
        float(epsilon),
        residual,
        False,
        0,
    )


def _add_rms_norm_fp8_quant_fake(
    result: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    residual: torch.Tensor,
) -> None:
    del result, x, weight, scale, epsilon, residual


def _gemma_rms_norm_fp8_quant_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    fn = _resolve_lightop("lightop.norm", "gemma_rms_norm_per_token_fp8_quant")
    if fn is None:
        raise RuntimeError("lightop.norm.gemma_rms_norm_per_token_fp8_quant unavailable")
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    scale_shape = (*x_c.shape[:-1], 1)
    if x_c.numel() == 0:
        return (
            torch.empty_like(x_c, dtype=torch.float8_e4m3fn),
            torch.empty(scale_shape, dtype=torch.float32, device=x_c.device),
        )
    q, s = fn(x_c.view(-1, x_c.shape[-1]), w_c, float(epsilon), fp8type=0, residual=None, update_input=False)
    return q.view_as(x_c), s.view(scale_shape)


def _gemma_rms_norm_fp8_quant_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    del weight, epsilon
    return (
        torch.empty(
            x.shape,
            dtype=torch.float8_e4m3fn,
            device=x.device,
            memory_format=torch.contiguous_format,
        ),
        torch.empty(
            (*x.shape[:-1], 1),
            dtype=torch.float32,
            device=x.device,
            memory_format=torch.contiguous_format,
        ),
    )


def _gemma_add_rms_norm_fp8_quant_impl(
    result: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    residual: torch.Tensor,
) -> None:
    import torch

    op_fn = _resolve_lightop("lightop.op", "gemma_rms_norm_fp8_quant")
    if op_fn is None:
        raise RuntimeError("lightop.op.gemma_rms_norm_fp8_quant unavailable")
    if x.numel() == 0:
        return
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    op_fn(
        result.view(torch.uint8),
        x_c,
        w_c,
        scale,
        float(epsilon),
        residual,
        False,
        0,
    )


def _gemma_add_rms_norm_fp8_quant_fake(
    result: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    residual: torch.Tensor,
) -> None:
    del result, x, weight, scale, epsilon, residual


def _gemma_rms_norm_int8_quant_impl(
    x: torch.Tensor,
    weight_f32: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    fn = _resolve_lightop("lightop.norm", "gemma_rms_norm_per_token_int8_quant")
    if fn is None:
        raise RuntimeError(
            "lightop.norm.gemma_rms_norm_per_token_int8_quant unavailable"
        )
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight_f32 if weight_f32.is_contiguous() else weight_f32.contiguous()
    scale_shape = (*x_c.shape[:-1], 1)
    if x_c.numel() == 0:
        return (
            torch.empty_like(x_c, dtype=torch.int8),
            torch.empty(scale_shape, dtype=torch.float32, device=x_c.device),
        )
    x_2d = x_c.view(-1, x_c.shape[-1])
    _, q, s, _ = fn(x_2d, w_c, float(epsilon), residual=None)
    return q.view_as(x_c), s.view(scale_shape)


def _gemma_rms_norm_int8_quant_fake(
    x: torch.Tensor,
    weight_f32: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    del weight_f32, epsilon
    return (
        torch.empty(
            x.shape,
            dtype=torch.int8,
            device=x.device,
            memory_format=torch.contiguous_format,
        ),
        torch.empty(
            (*x.shape[:-1], 1),
            dtype=torch.float32,
            device=x.device,
            memory_format=torch.contiguous_format,
        ),
    )


def ensure_custom_ops_registered() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    with _LOCK:
        if _OPS_REGISTERED:
            return
        import torch
        from vllm.utils.torch_utils import direct_register_custom_op

        globals()["torch"] = torch
        specs = (
            ("hcu_silu_mul_int8_quant_lightop", _silu_mul_int8_quant_impl, [], _silu_mul_int8_quant_fake),
            ("hcu_silu_mul_fp8_quant_lightop", _silu_mul_fp8_quant_impl, [], _silu_mul_fp8_quant_fake),
            ("hcu_silu_and_mul_lightop", _silu_and_mul_impl, [], _silu_and_mul_fake),
            ("hcu_fused_add_rmsnorm_int8_quant_lightop", _fused_add_rmsnorm_int8_quant_impl, [], _fused_add_rmsnorm_int8_quant_fake),
            ("hcu_rms_norm_fp8_quant_lightop", _rms_norm_fp8_quant_impl, [], _rms_norm_fp8_quant_fake),
            ("hcu_add_rms_norm_fp8_quant_lightop", _add_rms_norm_fp8_quant_impl, ["result", "scale", "residual"], _add_rms_norm_fp8_quant_fake),
            ("hcu_gemma_rms_norm_fp8_quant_lightop", _gemma_rms_norm_fp8_quant_impl, [], _gemma_rms_norm_fp8_quant_fake),
            ("hcu_gemma_add_rms_norm_fp8_quant_lightop", _gemma_add_rms_norm_fp8_quant_impl, ["result", "scale", "residual"], _gemma_add_rms_norm_fp8_quant_fake),
            ("hcu_gemma_rms_norm_int8_quant_lightop", _gemma_rms_norm_int8_quant_impl, [], _gemma_rms_norm_int8_quant_fake),
        )
        for name, fn, mutates, fake in specs:
            if not hasattr(torch.ops.vllm, name):
                direct_register_custom_op(
                    op_name=name,
                    op_func=fn,
                    mutates_args=mutates,
                    fake_impl=fake,
                )
        _OPS_REGISTERED = True


# ---------------------------------------------------------------------------
# FX Graph pattern matching helpers (supports auto_functionalized & v2)
# ---------------------------------------------------------------------------


def _get_af_ops():
    from torch._higher_order_ops.auto_functionalize import auto_functionalized

    ops_tuple = [auto_functionalized]
    try:
        from torch._higher_order_ops.auto_functionalize import auto_functionalized_v2

        ops_tuple.append(auto_functionalized_v2)
    except ImportError:
        pass
    return tuple(ops_tuple)


def _node_val(node: Any) -> torch.Tensor | None:
    import torch
    from torch import fx

    if not isinstance(node, fx.Node):
        return None
    val = node.meta.get("val")
    return val if isinstance(val, torch.Tensor) else None


def _dims_statically_equal(d1: Any, d2: Any) -> bool:
    """Compare two tensor dims without evaluating SymInt hints or injecting guards."""
    if d1 is d2:
        return True
    c1, c2 = _const_int(d1), _const_int(d2)
    if c1 is not None or c2 is not None:
        return c1 is not None and c2 is not None and c1 == c2
    node1 = getattr(d1, "node", None)
    node2 = getattr(d2, "node", None)
    if node1 is not None and node2 is not None:
        if node1 is node2:
            return True
        expr1 = getattr(node1, "expr", None)
        expr2 = getattr(node2, "expr", None)
        if expr1 is not None and expr2 is not None:
            return expr1 == expr2
        return False
    if node1 is not None or node2 is not None:
        return False
    return type(d1) is type(d2) and str(d1) == str(d2)


def _quant_buf_shapes_match(
    res_val: torch.Tensor,
    scale_val: torch.Tensor,
    rows: Any,
    cols: Any,
) -> bool:
    """Reject padded/mismatched quantization buffers without SymInt hint specialization."""
    try:
        return (
            res_val.ndim == 2
            and scale_val.ndim == 2
            and _dims_statically_equal(res_val.shape[0], rows)
            and _dims_statically_equal(res_val.shape[1], cols)
            and _dims_statically_equal(scale_val.shape[0], rows)
            and _dims_statically_equal(scale_val.shape[1], 1)
        )
    except Exception:
        return False


def _is_contiguous_meta(val: Any) -> bool:
    if val is None:
        return False
    try:
        return bool(val.is_contiguous())
    except Exception:
        return False


def _is_cuda_low_prec(node: Any) -> bool:
    import torch

    val = _node_val(node)
    return (
        val is not None
        and val.device.type == "cuda"
        and val.dtype in (torch.bfloat16, torch.float16)
        and val.ndim >= 2
    )


def _exact_same_shape(v_in: Any, v_out: Any) -> bool:
    """True only when every dimension matches identically (never strip non-identity reshapes)."""
    if v_in is None or v_out is None:
        return False
    s_in = tuple(v_in.shape)
    s_out = tuple(v_out.shape)
    if len(s_in) != len(s_out):
        return False
    for d1, d2 in zip(s_in, s_out):
        if not _dims_statically_equal(d1, d2):
            return False
    return True


def _unwrap_single_use_contiguous(node: fx.Node) -> fx.Node:
    import torch
    from torch import fx

    cur = node
    for _ in range(2):
        if (
            not isinstance(cur, fx.Node)
            or cur.op != "call_function"
            or len(cur.users) != 1
            or not cur.args
            or not isinstance(cur.args[0], fx.Node)
        ):
            break
        if (
            cur.target == torch.ops.aten.clone.default
            and len(cur.args) == 1
            and cur.kwargs.get("memory_format") in (None, torch.contiguous_format)
        ):
            cur = cur.args[0]
            continue
        if cur.target in (
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
        ):
            v_in = _node_val(cur.args[0])
            v_out = _node_val(cur)
            if _exact_same_shape(v_in, v_out):
                cur = cur.args[0]
                continue
        break
    return cur


# Exact fixed zero-row scale floor used by LightOp FP8 per-token quant kernels
# (1.0 / (448.0 * 512.0) == 4.359654017857143e-6, matching Core QuantFP8 default).
_LIGHTOP_FP8_SCALE_FLOOR = 1.0 / (448.0 * 512.0)


def _variance_size_override(ir_node: Any, pos_idx: int) -> Any:
    """Read variance_size_override from either positional args or kwargs."""
    if len(ir_node.args) > pos_idx and ir_node.args[pos_idx] is not None:
        return ir_node.args[pos_idx]
    return ir_node.kwargs.get("variance_size_override")


def _all_users_after(
    target_node: Any,
    anchor_node: Any,
    graph: Any,
    *,
    ignore: set | frozenset = frozenset(),
) -> bool:
    """True only if every non-ignored consumer of ``target_node`` appears after ``anchor_node``."""
    order = {n: idx for idx, n in enumerate(graph.nodes)}
    anchor_pos = order.get(anchor_node)
    if anchor_pos is None:
        return False
    for user in target_node.users:
        if user in ignore:
            continue
        u_pos = order.get(user)
        if u_pos is None or u_pos <= anchor_pos:
            return False
    return True


def _const_int(dim: Any) -> int | None:
    if isinstance(dim, int) and not isinstance(dim, bool):
        return dim
    node = getattr(dim, "node", None)
    if node is not None and getattr(node, "is_constant", lambda: False)():
        return int(node.constant)
    return None


def _is_approx(val: Any, target: float, tol: float = 1e-3) -> bool:
    return isinstance(val, (int, float)) and abs(float(val) - target) <= tol


def _match_aten_dyn_fp8_quant(
    q_node: fx.Node,
) -> tuple[fx.Node, fx.Node, fx.Node, set[fx.Node]] | None:
    """Match ``QuantFP8.forward_native`` dynamic per-token E4M3FN quant.

    Returns ``(src_node, raw_y, scale_node, dead_scale_users)`` where
    ``src_node`` is the unwrapped producer feeding the quant pattern, ``raw_y``
    is the tensor consumed by ``abs`` and ``to(f32)``, ``scale_node`` is the
    clamped FP32 per-token scale tensor, and ``dead_scale_users`` are internal
    quant nodes that must not be rewired when replacing ``scale_node``.
    """
    import torch
    from torch import fx

    if (
        not isinstance(q_node, fx.Node)
        or q_node.op != "call_function"
        or q_node.target != torch.ops.prims.convert_element_type.default
        or len(q_node.args) != 2
        or q_node.args[1] != torch.float8_e4m3fn
        or not isinstance(q_node.args[0], fx.Node)
    ):
        return None

    clamp_node = q_node.args[0]
    if clamp_node.op != "call_function":
        return None
    if (
        clamp_node.target == torch.ops.aten.clamp.default
        and len(clamp_node.args) >= 3
        and _is_approx(clamp_node.args[1], -448.0)
        and _is_approx(clamp_node.args[2], 448.0)
        and isinstance(clamp_node.args[0], fx.Node)
    ):
        mul_node = clamp_node.args[0]
    elif (
        clamp_node.target == torch.ops.aten.clamp_max.default
        and len(clamp_node.args) == 2
        and _is_approx(clamp_node.args[1], 448.0)
        and isinstance(clamp_node.args[0], fx.Node)
    ):
        clamp_lo = clamp_node.args[0]
        if (
            clamp_lo.op != "call_function"
            or clamp_lo.target != torch.ops.aten.clamp_min.default
            or len(clamp_lo.args) != 2
            or not _is_approx(clamp_lo.args[1], -448.0)
            or not isinstance(clamp_lo.args[0], fx.Node)
        ):
            return None
        mul_node = clamp_lo.args[0]
    else:
        return None

    if (
        mul_node.op != "call_function"
        or mul_node.target != torch.ops.aten.mul.Tensor
        or len(mul_node.args) != 2
    ):
        return None
    a, b = mul_node.args
    if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
        return None

    rec_node = None
    to_f32_x = None
    for cand_x, cand_r in ((a, b), (b, a)):
        if (
            cand_r.op == "call_function"
            and cand_r.target == torch.ops.aten.reciprocal.default
            and len(cand_r.args) == 1
            and isinstance(cand_r.args[0], fx.Node)
            and cand_x.op == "call_function"
            and cand_x.target == torch.ops.prims.convert_element_type.default
            and len(cand_x.args) == 2
            and cand_x.args[1] == torch.float32
            and isinstance(cand_x.args[0], fx.Node)
        ):
            to_f32_x = cand_x
            rec_node = cand_r
            break
    if rec_node is None or to_f32_x is None:
        return None

    raw_y = to_f32_x.args[0]
    y_val = _node_val(raw_y)
    if y_val is None or not _is_cuda_low_prec(raw_y):
        return None

    dead_scale_users: set[fx.Node] = {rec_node}
    scale_node = rec_node.args[0]
    if (
        scale_node.op == "call_function"
        and scale_node.target == torch.ops.prims.convert_element_type.default
        and len(scale_node.args) == 2
        and scale_node.args[1] == torch.float32
        and isinstance(scale_node.args[0], fx.Node)
        and len(scale_node.users) == 1
    ):
        dead_scale_users.add(scale_node)
        scale_node = scale_node.args[0]

    if (
        scale_node.op != "call_function"
        or scale_node.target != torch.ops.aten.clamp_min.default
        or len(scale_node.args) != 2
        or not isinstance(scale_node.args[0], fx.Node)
        or not isinstance(scale_node.args[1], (int, float))
        or not math.isclose(
            float(scale_node.args[1]),
            _LIGHTOP_FP8_SCALE_FLOOR,
            rel_tol=1e-4,
            abs_tol=1e-9,
        )
    ):
        return None

    div_node = scale_node.args[0]
    if (
        div_node.op != "call_function"
        or div_node.target != torch.ops.aten.div.Tensor
        or len(div_node.args) != 2
        or not _is_approx(div_node.args[1], 448.0)
        or not isinstance(div_node.args[0], fx.Node)
    ):
        return None

    # Reject scale_ub clamping (would insert clamp_max before div).
    to_f32_s = div_node.args[0]
    if (
        to_f32_s.op != "call_function"
        or to_f32_s.target != torch.ops.prims.convert_element_type.default
        or len(to_f32_s.args) != 2
        or to_f32_s.args[1] != torch.float32
        or not isinstance(to_f32_s.args[0], fx.Node)
    ):
        return None

    amax_or_unsq = to_f32_s.args[0]
    if (
        amax_or_unsq.op == "call_function"
        and amax_or_unsq.target == torch.ops.aten.unsqueeze.default
        and len(amax_or_unsq.args) == 2
        and amax_or_unsq.args[1] in (-1, y_val.ndim - 1)
        and isinstance(amax_or_unsq.args[0], fx.Node)
    ):
        amax_node = amax_or_unsq.args[0]
        expect_keepdim = False
    else:
        amax_node = amax_or_unsq
        expect_keepdim = True

    if (
        amax_node.op != "call_function"
        or amax_node.target != torch.ops.aten.amax.default
        or len(amax_node.args) < 1
        or not isinstance(amax_node.args[0], fx.Node)
    ):
        return None
    dims = (
        amax_node.args[1]
        if len(amax_node.args) > 1
        else amax_node.kwargs.get("dim")
    )
    keepdim = (
        amax_node.args[2]
        if len(amax_node.args) > 2
        else amax_node.kwargs.get("keepdim", False)
    )
    if dims not in ([-1], (-1,), [y_val.ndim - 1], (y_val.ndim - 1,)):
        return None
    if bool(keepdim) != expect_keepdim:
        return None

    abs_node = amax_node.args[0]
    if (
        abs_node.op != "call_function"
        or abs_node.target != torch.ops.aten.abs.default
        or len(abs_node.args) != 1
        or abs_node.args[0] is not raw_y
    ):
        return None

    # Ensure raw_y is consumed ONLY by this quantization pattern.
    if set(raw_y.users.keys()) != {abs_node, to_f32_x}:
        return None

    # Restrict ATen FP8 quant fusion to verified 2D [M, D] tensors so scale [M, 1]
    # and quantized output [M, D] shapes never diverge from broadcasted graphs.
    if y_val.ndim != 2:
        return None
    q_val = _node_val(q_node)
    if q_val is not None and not _exact_same_shape(q_val, y_val):
        return None
    scale_val = _node_val(scale_node)
    if scale_val is not None and not _quant_buf_shapes_match(
        y_val, scale_val, y_val.shape[0], y_val.shape[1]
    ):
        return None

    # Unwrap an optional exact-identity view/contiguous between producer and quant.
    src_node = raw_y
    if (
        src_node.op == "call_function"
        and src_node.target in (
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
            torch.ops.aten.clone.default,
        )
        and src_node.args
        and isinstance(src_node.args[0], fx.Node)
        and len(src_node.args[0].users) == 1
    ):
        v_in = _node_val(src_node.args[0])
        if (
            _exact_same_shape(v_in, y_val)
            and (
                src_node.target != torch.ops.aten.clone.default
                or src_node.kwargs.get("memory_format") in (None, torch.contiguous_format)
            )
        ):
            src_node = src_node.args[0]

    return src_node, raw_y, scale_node, dead_scale_users


def _af_getitem_users(af_node: fx.Node) -> dict[int, fx.Node] | None:
    users: dict[int, fx.Node] = {}
    for u in af_node.users:
        if u.op != "call_function" or u.target is not operator.getitem:
            return None
        if len(u.args) != 2 or not isinstance(u.args[1], int):
            return None
        idx = u.args[1]
        if idx in users:
            return None
        users[idx] = u
    return users


def _parse_af_call(node: fx.Node, af_ops: tuple) -> tuple[Any, dict[str, Any], dict[str, int]] | None:
    """Parse auto_functionalized or auto_functionalized_v2 node.

    Returns ``(op_overload, named_args, output_indices)`` where ``output_indices``
    maps mutated argument name -> getitem output index on ``node``.
    """
    if node.op != "call_function" or node.target not in af_ops or not node.args:
        return None
    op = node.args[0]
    from torch._higher_order_ops.auto_functionalize import auto_functionalized

    if node.target is auto_functionalized:
        kwargs = dict(node.kwargs)
        mutated_order = [
            arg.name
            for arg in op._schema.arguments
            if arg.alias_info is not None and arg.alias_info.is_write
        ]
        out_idx: dict[str, int] = {}
        pos = 1
        for mname in mutated_order:
            if kwargs.get(mname) is not None:
                out_idx[mname] = pos
                pos += 1
        return op, kwargs, out_idx

    bases = node.kwargs.get("_all_bases")
    if not isinstance(bases, (list, tuple)):
        return None
    named: dict[str, Any] = {}
    out_idx = {}
    for k, v in node.kwargs.items():
        if k == "_all_bases":
            continue
        if k.startswith("_") and k.endswith("_base_index"):
            arg_name = k[1 : -len("_base_index")]
            if v is None:
                named[arg_name] = None
            elif isinstance(v, int) and 0 <= v < len(bases):
                if any(
                    ok.startswith(f"_{arg_name}_") and ok != k
                    for ok in node.kwargs
                ):
                    return None
                named[arg_name] = bases[v]
                out_idx[arg_name] = 1 + v
            else:
                return None
        elif not k.startswith("_"):
            named[k] = v
    return op, named, out_idx


def _is_half_dim_expr(val_expr: Any, x_node: fx.Node, x_val: torch.Tensor) -> bool:
    import torch
    from torch import fx

    last_dim = x_val.shape[-1]
    if isinstance(last_dim, int):
        return last_dim > 0 and last_dim % 2 == 0 and val_expr == last_dim // 2
    if (
        isinstance(val_expr, fx.Node)
        and val_expr.op == "call_function"
        and val_expr.target is operator.floordiv
        and len(val_expr.args) == 2
        and not isinstance(val_expr.args[1], bool)
        and val_expr.args[1] == 2
    ):
        num = val_expr.args[0]
        if isinstance(num, fx.Node):
            if (
                num.op == "call_function"
                and num.target == torch.ops.aten.sym_size.int
                and len(num.args) == 2
                and num.args[0] is x_node
                and not isinstance(num.args[1], bool)
                and num.args[1] in (-1, x_val.ndim - 1)
            ):
                return True
            num_val = num.meta.get("val")
            if num_val is not None and not isinstance(num_val, (bool, torch.Tensor)):
                try:
                    if str(num_val) == str(last_dim) and bool(num_val == last_dim):
                        return True
                except Exception:
                    pass
    return False


def _match_silu_input(node: fx.Node) -> fx.Node | None:
    """If ``node`` computes ``silu(s)``, return ``s``; else None."""
    import torch
    from torch import fx

    if node.op != "call_function":
        return None
    if node.target == torch.ops.aten.silu.default and len(node.args) == 1:
        return node.args[0] if isinstance(node.args[0], fx.Node) else None

    inner = node
    outer_dtype = None
    if (
        inner.target == torch.ops.prims.convert_element_type.default
        and len(inner.args) == 2
        and isinstance(inner.args[0], fx.Node)
    ):
        outer_dtype = inner.args[1]
        inner = inner.args[0]

    if inner.op != "call_function":
        return None

    src_fp32 = None
    if inner.target == torch.ops.aten.div.Tensor and len(inner.args) == 2:
        num, den = inner.args
        if (
            isinstance(num, fx.Node)
            and isinstance(den, fx.Node)
            and den.op == "call_function"
            and den.target == torch.ops.aten.add.Tensor
            and len(den.args) == 2
            and set(den.kwargs).issubset({"alpha"})
            and not isinstance(den.kwargs.get("alpha", 1), bool)
            and den.kwargs.get("alpha", 1) in (1, 1.0)
        ):
            a, b = den.args
            if isinstance(a, bool) or isinstance(b, bool):
                exp_node = None
            else:
                exp_node = (
                    a
                    if (b == 1 or b == 1.0)
                    else (b if (a == 1 or a == 1.0) else None)
                )
            if (
                isinstance(exp_node, fx.Node)
                and exp_node.op == "call_function"
                and exp_node.target == torch.ops.aten.exp.default
                and len(exp_node.args) == 1
                and isinstance(exp_node.args[0], fx.Node)
            ):
                neg_node = exp_node.args[0]
                if (
                    neg_node.op == "call_function"
                    and neg_node.target == torch.ops.aten.neg.default
                    and len(neg_node.args) == 1
                    and neg_node.args[0] is num
                ):
                    src_fp32 = num

    elif inner.target == torch.ops.aten.mul.Tensor and len(inner.args) == 2:
        a, b = inner.args
        for cand_x, cand_sig in ((a, b), (b, a)):
            if (
                isinstance(cand_x, fx.Node)
                and isinstance(cand_sig, fx.Node)
                and cand_sig.op == "call_function"
                and cand_sig.target == torch.ops.aten.sigmoid.default
                and len(cand_sig.args) == 1
                and cand_sig.args[0] is cand_x
            ):
                src_fp32 = cand_x
                break

    if src_fp32 is None:
        return None
    if outer_dtype is not None:
        if (
            src_fp32.op == "call_function"
            and src_fp32.target == torch.ops.prims.convert_element_type.default
            and len(src_fp32.args) == 2
            and src_fp32.args[1] == torch.float32
            and isinstance(src_fp32.args[0], fx.Node)
        ):
            orig = src_fp32.args[0]
            orig_val = _node_val(orig)
            # Only strip a float32 upcast + downcast round-trip when the outer
            # cast actually returns to the original slice dtype.
            if orig_val is not None and outer_dtype == orig_val.dtype:
                return orig
        return None
    return src_fp32


def _match_silu_and_mul(node: fx.Node, af_ops: tuple) -> fx.Node | None:
    """If ``node`` computes ``SiluAndMul(x)``, return ``x``; else None."""
    import torch
    from torch import fx

    if not isinstance(node, fx.Node) or node.op != "call_function":
        return None

    if (
        node.target is operator.getitem
        and len(node.args) == 2
        and isinstance(node.args[0], fx.Node)
    ):
        parsed = _parse_af_call(node.args[0], af_ops)
        if parsed is not None:
            op, named, out_idx = parsed
            silu_op = getattr(torch.ops._C, "silu_and_mul", None)
            if (
                silu_op is not None
                and op == silu_op.default
                and node.args[1] == out_idx.get("result")
            ):
                x = named.get("input")
                if isinstance(x, fx.Node) and _is_cuda_low_prec(x):
                    return x
        return None

    if node.target != torch.ops.aten.mul.Tensor or len(node.args) != 2:
        return None
    lhs, rhs = node.args
    if not (isinstance(lhs, fx.Node) and isinstance(rhs, fx.Node)):
        return None
    for cand_silu, cand_up in ((lhs, rhs), (rhs, lhs)):
        gate_slice = _match_silu_input(cand_silu)
        if gate_slice is None:
            continue
        if (
            gate_slice.op != "call_function"
            or gate_slice.target != torch.ops.aten.slice.Tensor
            or cand_up.op != "call_function"
            or cand_up.target != torch.ops.aten.slice.Tensor
        ):
            continue
        if len(gate_slice.args) < 4 or len(cand_up.args) < 4:
            continue
        x1, dim1, start1, end1 = gate_slice.args[:4]
        x2, dim2, start2, end2 = cand_up.args[:4]
        step1 = gate_slice.args[4] if len(gate_slice.args) > 4 else 1
        step2 = cand_up.args[4] if len(cand_up.args) > 4 else 1
        if (
            x1 is not x2
            or not isinstance(x1, fx.Node)
            or dim1 != dim2
            or step1 not in (1, None)
            or step2 not in (1, None)
            or start1 not in (0, None)
            or start2 != end1
        ):
            continue
        x_val = _node_val(x1)
        out_val = _node_val(node)
        silu_val = _node_val(cand_silu)
        up_val = _node_val(cand_up)
        if (
            x_val is None
            or out_val is None
            or not _is_cuda_low_prec(x1)
            or out_val.dtype != x_val.dtype
            or (silu_val is not None and silu_val.dtype != x_val.dtype)
            or (up_val is not None and up_val.dtype != x_val.dtype)
        ):
            continue
        if dim1 not in (-1, x_val.ndim - 1):
            continue
        if not _is_half_dim_expr(end1, x1, x_val):
            continue
        gate_val = _node_val(gate_slice)
        last_dim = x_val.shape[-1]
        if isinstance(last_dim, int):
            if (
                out_val.ndim != x_val.ndim
                or out_val.shape[-1] * 2 != last_dim
                or (gate_val is not None and tuple(gate_val.shape) != tuple(out_val.shape))
                or (up_val is not None and tuple(up_val.shape) != tuple(out_val.shape))
            ):
                continue
        else:
            if gate_val is None or up_val is None:
                continue
            try:
                if (
                    gate_val.ndim != x_val.ndim
                    or up_val.ndim != x_val.ndim
                    or out_val.ndim != x_val.ndim
                    or tuple(gate_val.shape) != tuple(up_val.shape)
                    or tuple(gate_val.shape) != tuple(out_val.shape)
                    or gate_val.shape[-1] * 2 != last_dim
                ):
                    continue
            except Exception:
                continue
        if not (
            (isinstance(end2, int) and (end2 >= (1 << 62) or end2 == x_val.shape[-1]))
            or end2 is None
        ):
            continue
        return x1
    return None


def _match_gemma_weight(weight_node: Any, expected_dtype: torch.dtype) -> tuple[fx.Node, fx.Node] | None:
    """Match ``w.float() + 1.0`` and return ``(raw_weight, weight_f32)``."""
    import torch
    from torch import fx

    if (
        not isinstance(weight_node, fx.Node)
        or weight_node.op != "call_function"
        or weight_node.target != torch.ops.aten.add.Tensor
        or len(weight_node.args) != 2
    ):
        return None
    if not set(weight_node.kwargs).issubset({"alpha"}):
        return None
    alpha = weight_node.kwargs.get("alpha", 1)
    if isinstance(alpha, bool) or alpha not in (1, 1.0):
        return None
    a, b = weight_node.args
    if isinstance(a, bool) or isinstance(b, bool):
        return None
    w_f32 = a if (b == 1.0 or b == 1) else (b if (a == 1.0 or a == 1) else None)
    if (
        not isinstance(w_f32, fx.Node)
        or w_f32.op != "call_function"
        or w_f32.target != torch.ops.prims.convert_element_type.default
        or len(w_f32.args) != 2
        or w_f32.args[1] != torch.float32
        or not isinstance(w_f32.args[0], fx.Node)
    ):
        return None
    raw_w = w_f32.args[0]
    w_val = _node_val(raw_w)
    if (
        w_val is None
        or w_val.ndim != 1
        or w_val.device.type != "cuda"
        or w_val.dtype != expected_dtype
        or not _is_contiguous_meta(w_val)
    ):
        return None
    return raw_w, w_f32


def _gemma_int8_hidden_ok(x_val: torch.Tensor) -> bool:
    h = x_val.shape[-1]
    if not isinstance(h, int):
        node = getattr(h, "node", None)
        if node is not None and getattr(node, "is_constant", lambda: False)():
            h = int(node.constant)
        else:
            return False
    if h <= 0:
        return False
    if h <= 8192:
        return h % 8 == 0
    if h <= 16384:
        return h % 16 == 0
    return False


_SAFE_META_KEYS = ("val", "tensor_meta", "stack_trace", "nn_module_stack")


def _copy_output_meta(dst: fx.Node, src: fx.Node) -> None:
    """Copy shape/trace metadata to a replacement node without stale op schema tags.

    Never copy ``eager_input_vals`` onto a newly created custom op node:
    Inductor validates ``eager_input_vals`` against the target op's schema.
    """
    for key in _SAFE_META_KEYS:
        if key in src.meta:
            dst.meta[key] = src.meta[key]


def _replace_af_two_outputs(
    graph: fx.Graph,
    af_node: fx.Node,
    users: dict[int, fx.Node],
    res_idx: int,
    scale_idx: int,
    op_overload: Any,
    args: tuple[Any, ...],
) -> fx.Node:
    with graph.inserting_before(af_node):
        new_node = graph.call_function(op_overload, args=args)
        new_q = graph.call_function(operator.getitem, args=(new_node, 0))
        new_s = graph.call_function(operator.getitem, args=(new_node, 1))
    if res_idx in users:
        _copy_output_meta(new_q, users[res_idx])
        users[res_idx].replace_all_uses_with(new_q)
    if scale_idx in users:
        _copy_output_meta(new_s, users[scale_idx])
        users[scale_idx].replace_all_uses_with(new_s)
    return new_node


# ---------------------------------------------------------------------------
# Safe Defunctionalization for our in-place LightOp residual ops
# ---------------------------------------------------------------------------


def _fresh_alloc_targets() -> frozenset:
    """Strictly allowlisted functional ops that always allocate brand-new unaliased storage."""
    import torch

    targets = {
        torch.ops.aten.empty.memory_format,
        torch.ops.aten.empty_like.default,
        torch.ops.aten.zeros.default,
        torch.ops.aten.zeros_like.default,
        torch.ops.aten.ones.default,
        torch.ops.aten.ones_like.default,
        torch.ops.aten.full.default,
        torch.ops.aten.clone.default,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.add.Scalar,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.sub.Scalar,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.mul.Scalar,
        torch.ops.aten.div.Tensor,
        torch.ops.aten.div.Scalar,
        torch.ops.aten.mm.default,
        torch.ops.aten.addmm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.cat.default,
        torch.ops.aten.silu.default,
        torch.ops.aten.gelu.default,
    }
    for op_name in (
        "hcu_silu_and_mul_lightop",
        "hcu_gemma_rmsnorm_forward_lightop",
        "hcu_layer_norm_lightop",
    ):
        op = getattr(torch.ops.vllm, op_name, None)
        if op is not None:
            targets.add(op.default)
    return frozenset(targets)


def _is_safe_inplace_buffer(node: Any) -> bool:
    """True only for freshly allocated single-use intermediates (never placeholders, params, or views)."""
    import torch
    from torch import fx

    if not isinstance(node, fx.Node):
        return False
    if node.op != "call_function":
        return False
    if len(node.users) != 1:
        return False
    if node.target in _fresh_alloc_targets():
        return True
    # Inductor lowers same-dtype prims.convert_element_type(x, x.dtype) as a
    # zero-copy alias (copy=False). Only allow when src and dst dtypes differ.
    if (
        node.target == torch.ops.prims.convert_element_type.default
        and len(node.args) >= 2
    ):
        src_val = _node_val(node.args[0])
        dst_val = _node_val(node)
        dst_dtype = (
            node.args[1]
            if isinstance(node.args[1], torch.dtype)
            else (dst_val.dtype if dst_val is not None else None)
        )
        if (
            src_val is not None
            and dst_dtype is not None
            and src_val.dtype != dst_dtype
        ):
            return True
    return False


def _defunctionalize_safe_hcu_ops(graph: fx.Graph) -> int:
    import torch
    from torch import fx
    from torch._higher_order_ops.auto_functionalize import auto_functionalized

    targets = {}
    for name, mutated_map, arg_order in (
        (
            "hcu_add_rms_norm_fp8_quant_lightop",
            {1: "result", 2: "scale", 3: "residual"},
            ("result", "x", "weight", "scale", "epsilon", "residual"),
        ),
        (
            "hcu_gemma_add_rms_norm_fp8_quant_lightop",
            {1: "result", 2: "scale", 3: "residual"},
            ("result", "x", "weight", "scale", "epsilon", "residual"),
        ),
        (
            "hcu_gemma_fused_add_rms_norm_lightop",
            {1: "x", 2: "residual"},
            ("x", "residual", "weight", "variance_epsilon"),
        ),
    ):
        op = getattr(torch.ops.vllm, name, None)
        if op is not None:
            targets[op.default] = (mutated_map, arg_order)

    if not targets:
        return 0

    removed: list[fx.Node] = []
    count = 0
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target is not auto_functionalized or not node.args:
            continue
        spec = targets.get(node.args[0])
        if spec is None:
            continue
        mutated_map, arg_order = spec
        kwargs = node.kwargs
        mutated_nodes = [kwargs.get(mname) for mname in mutated_map.values()]
        # Require EVERY mutated input to be a pairwise-distinct, freshly allocated,
        # single-use intermediate (never a placeholder, get_attr, view/slice alias,
        # or same-node alias such as x is residual).
        if len(set(mutated_nodes)) != len(mutated_nodes):
            continue
        if not all(_is_safe_inplace_buffer(mnode) for mnode in mutated_nodes):
            continue
        # Also ensure no mutated buffer aliases another read-only tensor input of this call.
        read_nodes = [
            kwargs.get(aname)
            for aname in arg_order
            if aname not in mutated_map.values() and isinstance(kwargs.get(aname), fx.Node)
        ]
        if any(mnode in read_nodes for mnode in mutated_nodes):
            continue
        users = _af_getitem_users(node)
        if users is None or not set(users.keys()).issubset(mutated_map.keys()):
            continue
        for idx, mname in mutated_map.items():
            if idx in users:
                users[idx].replace_all_uses_with(kwargs[mname])
                removed.append(users[idx])
        with graph.inserting_before(node):
            graph.call_function(
                node.args[0],
                args=tuple(kwargs[a] for a in arg_order),
            )
        removed.append(node)
        count += 1

    for n in removed:
        if not n.users:
            graph.erase_node(n)
    return count


# ---------------------------------------------------------------------------
# Main Inductor Pass
# ---------------------------------------------------------------------------


def _build_pass_class():
    from vllm.compilation.passes.vllm_inductor_pass import VllmInductorPass

    class HcuLightopFusionPass(VllmInductorPass):
        """Post-grad fusion & lowering pass for vetted LightOp operators."""

        def __init__(self, config) -> None:
            super().__init__(config)
            self._config = config
            self._pass_config = config.compilation_config.pass_config
            self._custom_ops = tuple(config.compilation_config.custom_ops)
            self._arch = _device_arch(_current_device_index())
            self.last_counts: dict[str, int] = {}
            ensure_custom_ops_registered()

        def _op_allowed(self, name: str) -> bool:
            return f"-{name}" not in self._custom_ops

        def __call__(self, graph: fx.Graph) -> None:
            import torch
            from torch import fx
            from vllm import envs

            if not optional_custom_ops_allowed() or envs.VLLM_BATCH_INVARIANT:
                return

            af_ops = _get_af_ops()
            counts: dict[str, int] = {}

            def bump(k: str) -> None:
                counts[k] = counts.get(k, 0) + 1

            # Resolve Core and HCU Adapter op overloads safely
            dyn_int8_op = getattr(torch.ops._C, "dynamic_scaled_int8_quant", None)
            dyn_int8_default = dyn_int8_op.default if dyn_int8_op is not None else None
            hcu_ns = getattr(torch.ops, "hcu_adapter", None)
            hcu_int8_op = (
                getattr(hcu_ns, "vllm_lightop_compiled_int8_quant", None)
                if hcu_ns is not None
                else None
            )
            hcu_int8_default = hcu_int8_op.default if hcu_int8_op is not None else None
            dyn_fp8_op = getattr(torch.ops._C, "dynamic_per_token_scaled_fp8_quant", None)
            dyn_fp8_default = dyn_fp8_op.default if dyn_fp8_op is not None else None
            rms_fp8_op = getattr(torch.ops._C, "rms_norm_dynamic_per_token_quant", None)
            rms_fp8_default = rms_fp8_op.default if rms_fp8_op is not None else None
            vllm_ir_rms = getattr(torch.ops.vllm_ir, "rms_norm", None)
            vllm_ir_rms_default = vllm_ir_rms.default if vllm_ir_rms is not None else None
            vllm_ir_add_rms = getattr(torch.ops.vllm_ir, "fused_add_rms_norm", None)
            vllm_ir_add_rms_default = (
                vllm_ir_add_rms.default if vllm_ir_add_rms is not None else None
            )

            # In VLLM_COMPILE (O1/O2/O3), Core resolves pass_config.fuse_{norm,act}_quant
            # to False whenever custom_ops=['none'], assuming Inductor will fuse
            # pure-Torch ops. On HCU, dynamic INT8/FP8 quant ops are opaque custom
            # ops that Inductor never fuses, so enable LightOp fusions by default
            # whenever optimization_level != 0 (and not explicitly opted out via
            # VLLM_HCU_USE_CUSTOM_OPS=0, VLLM_BATCH_INVARIANT=1, or -op).
            opt_level = getattr(self._config, "optimization_level", None)
            core_none_default = "none" in self._custom_ops and (
                opt_level is None or int(opt_level) != 0
            )
            fuse_act = (
                bool(self._pass_config.fuse_act_quant) or core_none_default
            ) and self._op_allowed("silu_and_mul")
            fuse_norm = bool(self._pass_config.fuse_norm_quant) or core_none_default
            allow_silu = self._op_allowed("silu_and_mul")
            allow_gemma = gemma_rms_norm_enabled() and self._op_allowed(
                "gemma_rms_norm"
            )
            allow_rms = self._op_allowed("rms_norm")
            allow_quant_fp8 = self._op_allowed("quant_fp8")

            has_silu_quant = _has_lightop(
                "lightop.activation", "fuse_silu_mul_per_token_quant"
            )
            has_silu = _has_lightop("lightop.activation", "fuse_silu_and_mul")
            has_add_rms_i8 = _has_lightop(
                "lightop.norm", "rms_norm_dynamic_per_token_quant_sglang"
            )
            has_rms_fp8 = _has_lightop(
                "lightop.norm", "rms_norm_per_token_fp8_quant"
            ) and _has_lightop("lightop.op", "rms_norm_fp8_quant")
            has_gemma_fp8 = _has_lightop(
                "lightop.norm", "gemma_rms_norm_per_token_fp8_quant"
            ) and _has_lightop("lightop.op", "gemma_rms_norm_fp8_quant")
            has_gemma_i8 = _has_lightop(
                "lightop.norm", "gemma_rms_norm_per_token_int8_quant"
            )
            has_gemma_norm = _has_lightop("lightop.norm", "gemma_rmsnorm") and _has_lightop(
                "lightop.norm", "gemma_fused_add_rmsnorm"
            )

            # ---------------------------------------------------------------
            # Stage 1 & 2: Quantization fusions (Silu+Quant, Norm+Quant)
            # ---------------------------------------------------------------
            for node in list(graph.nodes):
                parsed = _parse_af_call(node, af_ops)
                if parsed is None:
                    continue
                op, named, out_idx = parsed
                users = _af_getitem_users(node)
                if users is None:
                    continue

                # 2a. Core-fused RMS/AddRMS + FP8 -> LightOp FP8 (gfx938)
                if (
                    fuse_norm
                    and allow_rms
                    and allow_quant_fp8
                    and has_rms_fp8
                    and rms_fp8_default is not None
                    and op == rms_fp8_default
                    and named.get("scale_ub") is None
                ):
                    res_idx = out_idx.get("result")
                    scale_idx = out_idx.get("scale")
                    res_buf = named.get("result")
                    scale_buf = named.get("scale")
                    x_node = named.get("input")
                    w_node = named.get("weight")
                    eps = named.get("epsilon")
                    residual_node = named.get("residual")
                    res_val = _node_val(res_buf)
                    scale_val = _node_val(scale_buf)
                    x_val = _node_val(x_node)
                    w_val = _node_val(w_node)
                    if (
                        res_idx is not None
                        and scale_idx is not None
                        and _is_fp8_device_supported(
                            x_node, res_buf, scale_buf, w_node, residual_node
                        )
                        and res_val is not None
                        and res_val.dtype == torch.float8_e4m3fn
                        and res_val.ndim == 2
                        and _is_contiguous_meta(res_val)
                        and scale_val is not None
                        and scale_val.dtype == torch.float32
                        and scale_val.ndim == 2
                        and _is_contiguous_meta(scale_val)
                        and _is_cuda_low_prec(x_node)
                        and x_val is not None
                        and x_val.ndim == 2
                        and _quant_buf_shapes_match(
                            res_val, scale_val, x_val.shape[0], x_val.shape[1]
                        )
                        and w_val is not None
                        and w_val.ndim == 1
                        and w_val.dtype == x_val.dtype
                        and _is_contiguous_meta(w_val)
                        and isinstance(eps, (int, float))
                        and math.isfinite(eps)
                    ):
                        if residual_node is None:
                            _replace_af_two_outputs(
                                graph,
                                node,
                                users,
                                res_idx,
                                scale_idx,
                                torch.ops.vllm.hcu_rms_norm_fp8_quant_lightop.default,
                                (x_node, w_node, float(eps)),
                            )
                            bump("rms_fp8_quant")
                            continue
                        r_val = _node_val(residual_node)
                        r_out_idx = out_idx.get("residual")
                        if (
                            r_val is not None
                            and r_val.ndim == 2
                            and r_val.dtype == x_val.dtype
                            and _is_contiguous_meta(r_val)
                            and r_out_idx is not None
                        ):
                            from torch._higher_order_ops.auto_functionalize import (
                                auto_functionalized,
                            )

                            with graph.inserting_before(node):
                                new_af = graph.call_function(
                                    auto_functionalized,
                                    args=(
                                        torch.ops.vllm.hcu_add_rms_norm_fp8_quant_lightop.default,
                                    ),
                                    kwargs={
                                        "result": res_buf,
                                        "x": x_node,
                                        "weight": w_node,
                                        "scale": scale_buf,
                                        "epsilon": float(eps),
                                        "residual": residual_node,
                                    },
                                )
                                new_q = graph.call_function(operator.getitem, args=(new_af, 1))
                                new_s = graph.call_function(operator.getitem, args=(new_af, 2))
                                new_r = graph.call_function(operator.getitem, args=(new_af, 3))
                            if res_idx in users:
                                _copy_output_meta(new_q, users[res_idx])
                                users[res_idx].replace_all_uses_with(new_q)
                            if scale_idx in users:
                                _copy_output_meta(new_s, users[scale_idx])
                                users[scale_idx].replace_all_uses_with(new_s)
                            if r_out_idx in users:
                                _copy_output_meta(new_r, users[r_out_idx])
                                users[r_out_idx].replace_all_uses_with(new_r)
                            bump("add_rms_fp8_quant")
                            continue

                # Dynamic per-token INT8 quant patterns:
                # supports both Core's `_C.dynamic_scaled_int8_quant` (azp=None)
                # and HCU Adapter's `hcu_adapter.vllm_lightop_compiled_int8_quant`.
                is_core_dyn_int8 = (
                    dyn_int8_default is not None
                    and op == dyn_int8_default
                    and named.get("azp") is None
                )
                is_hcu_dyn_int8 = (
                    hcu_int8_default is not None
                    and op == hcu_int8_default
                )
                if is_core_dyn_int8 or is_hcu_dyn_int8:
                    res_key, scale_key = (
                        ("result", "scale") if is_core_dyn_int8 else ("output", "scales")
                    )
                    res_idx = out_idx.get(res_key)
                    scale_idx = out_idx.get(scale_key)
                    res_val = _node_val(named.get(res_key))
                    scale_val = _node_val(named.get(scale_key))
                    raw_inp = named.get("input")
                    if (
                        res_idx is None
                        or scale_idx is None
                        or res_val is None
                        or res_val.dtype != torch.int8
                        or res_val.ndim != 2
                        or scale_val is None
                        or scale_val.dtype != torch.float32
                        or scale_val.ndim != 2
                        or not isinstance(raw_inp, fx.Node)
                    ):
                        continue
                    inp = _unwrap_single_use_contiguous(raw_inp)
                    if len(inp.users) != 1:
                        continue

                    # 1a. SiluAndMul + dynamic INT8 quant
                    if fuse_act and has_silu_quant:
                        silu_x = _match_silu_and_mul(inp, af_ops)
                        sx_v = _node_val(silu_x) if silu_x is not None else None
                        if (
                            silu_x is not None
                            and sx_v is not None
                            and sx_v.ndim == 2
                            and _quant_buf_shapes_match(
                                res_val, scale_val, sx_v.shape[0], sx_v.shape[1] // 2
                            )
                        ):
                            _replace_af_two_outputs(
                                graph,
                                node,
                                users,
                                res_idx,
                                scale_idx,
                                torch.ops.vllm.hcu_silu_mul_int8_quant_lightop.default,
                                (silu_x,),
                            )
                            bump("silu_mul_int8_quant")
                            continue

                    # 2b. FusedAddRMSNorm + dynamic INT8 quant
                    if (
                        fuse_norm
                        and allow_rms
                        and has_add_rms_i8
                        and vllm_ir_add_rms_default is not None
                        and inp.op == "call_function"
                        and inp.target is operator.getitem
                        and len(inp.args) == 2
                        and inp.args[1] == 0
                        and isinstance(inp.args[0], fx.Node)
                        and inp.args[0].op == "call_function"
                        and inp.args[0].target == vllm_ir_add_rms_default
                    ):
                        ir_node = inp.args[0]
                        var_size = _variance_size_override(ir_node, 4)
                        if var_size is None and len(ir_node.args) >= 4:
                            x_n, r_n, w_n, eps = ir_node.args[:4]
                            x_v, r_v, w_v = _node_val(x_n), _node_val(r_n), _node_val(w_n)
                            if (
                                _is_cuda_low_prec(x_n)
                                and x_v is not None
                                and x_v.ndim == 2
                                and _quant_buf_shapes_match(
                                    res_val, scale_val, x_v.shape[0], x_v.shape[1]
                                )
                                and r_v is not None
                                and r_v.ndim == 2
                                and w_v is not None
                                and r_v.dtype == x_v.dtype
                                and w_v.dtype == x_v.dtype
                                and isinstance(eps, (int, float))
                                and math.isfinite(eps)
                            ):
                                ir_users = _af_getitem_users(ir_node)
                                if (
                                    ir_users is not None
                                    and set(ir_users.keys()).issubset({0, 1})
                                    and (
                                        1 not in ir_users
                                        or _all_users_after(ir_users[1], node, graph)
                                    )
                                ):
                                    with graph.inserting_before(node):
                                        fused = graph.call_function(
                                            torch.ops.vllm.hcu_fused_add_rmsnorm_int8_quant_lightop.default,
                                            args=(x_n, r_n, w_n, float(eps)),
                                        )
                                        new_q = graph.call_function(operator.getitem, args=(fused, 0))
                                        new_s = graph.call_function(operator.getitem, args=(fused, 1))
                                        new_r = graph.call_function(operator.getitem, args=(fused, 2))
                                    if res_idx in users:
                                        _copy_output_meta(new_q, users[res_idx])
                                        users[res_idx].replace_all_uses_with(new_q)
                                    if scale_idx in users:
                                        _copy_output_meta(new_s, users[scale_idx])
                                        users[scale_idx].replace_all_uses_with(new_s)
                                    if 1 in ir_users:
                                        _copy_output_meta(new_r, ir_users[1])
                                        ir_users[1].replace_all_uses_with(new_r)
                                    bump("add_rms_int8_quant")
                                    continue

                    # 2c. GemmaRMSNorm + dynamic INT8 quant
                    if (
                        fuse_norm
                        and allow_gemma
                        and has_gemma_i8
                        and vllm_ir_rms_default is not None
                        and inp.op == "call_function"
                        and inp.target == vllm_ir_rms_default
                    ):
                        var_size = _variance_size_override(inp, 3)
                        if var_size is None and len(inp.args) >= 3:
                            x_n, w_add, eps = inp.args[:3]
                            x_v = _node_val(x_n)
                            if (
                                x_v is not None
                                and x_v.device.type == "cuda"
                                and x_v.dtype == torch.bfloat16
                                and x_v.ndim == 2
                                and _quant_buf_shapes_match(
                                    res_val, scale_val, x_v.shape[0], x_v.shape[1]
                                )
                                and _gemma_int8_hidden_ok(x_v)
                                and isinstance(eps, (int, float))
                                and math.isfinite(eps)
                            ):
                                matched_w = _match_gemma_weight(w_add, torch.bfloat16)
                                if matched_w is not None:
                                    _, w_f32 = matched_w
                                    _replace_af_two_outputs(
                                        graph,
                                        node,
                                        users,
                                        res_idx,
                                        scale_idx,
                                        torch.ops.vllm.hcu_gemma_rms_norm_int8_quant_lightop.default,
                                        (x_n, w_f32, float(eps)),
                                    )
                                    bump("gemma_rms_int8_quant")
                                    continue

                # Dynamic per-token FP8 quant patterns (gfx938, checked per graph device)
                if (
                    allow_quant_fp8
                    and dyn_fp8_default is not None
                    and op == dyn_fp8_default
                    and named.get("scale_ub") is None
                ):
                    res_idx = out_idx.get("result")
                    scale_idx = out_idx.get("scale")
                    res_buf = named.get("result")
                    scale_buf = named.get("scale")
                    res_val = _node_val(res_buf)
                    scale_val = _node_val(scale_buf)
                    raw_inp = named.get("input")
                    if (
                        res_idx is None
                        or scale_idx is None
                        or res_val is None
                        or res_val.dtype != torch.float8_e4m3fn
                        or res_val.ndim != 2
                        or not _is_contiguous_meta(res_val)
                        or scale_val is None
                        or scale_val.dtype != torch.float32
                        or scale_val.ndim != 2
                        or not _is_contiguous_meta(scale_val)
                        or not isinstance(raw_inp, fx.Node)
                        or not _is_fp8_device_supported(raw_inp, res_buf, scale_buf)
                    ):
                        continue
                    inp = _unwrap_single_use_contiguous(raw_inp)
                    if len(inp.users) != 1:
                        continue

                    # 1b. SiluAndMul + dynamic FP8 quant
                    if fuse_act and has_silu_quant:
                        silu_x = _match_silu_and_mul(inp, af_ops)
                        sx_v = _node_val(silu_x) if silu_x is not None else None
                        if (
                            silu_x is not None
                            and sx_v is not None
                            and sx_v.ndim == 2
                            and _is_fp8_device_supported(silu_x, res_buf, scale_buf)
                            and _quant_buf_shapes_match(
                                res_val, scale_val, sx_v.shape[0], sx_v.shape[1] // 2
                            )
                        ):
                            _replace_af_two_outputs(
                                graph,
                                node,
                                users,
                                res_idx,
                                scale_idx,
                                torch.ops.vllm.hcu_silu_mul_fp8_quant_lightop.default,
                                (silu_x,),
                            )
                            bump("silu_mul_fp8_quant")
                            continue

                    # 2d-i. RMSNorm / GemmaRMSNorm + dynamic FP8 quant
                    if (
                        fuse_norm
                        and vllm_ir_rms_default is not None
                        and inp.op == "call_function"
                        and inp.target == vllm_ir_rms_default
                    ):
                        var_size = _variance_size_override(inp, 3)
                        if var_size is None and len(inp.args) >= 3:
                            x_n, w_arg, eps = inp.args[:3]
                            x_v = _node_val(x_n)
                            if (
                                _is_cuda_low_prec(x_n)
                                and _is_fp8_device_supported(x_n, res_buf, scale_buf)
                                and x_v is not None
                                and x_v.ndim == 2
                                and _quant_buf_shapes_match(
                                    res_val, scale_val, x_v.shape[0], x_v.shape[1]
                                )
                                and isinstance(eps, (int, float))
                                and math.isfinite(eps)
                            ):
                                matched_w = (
                                    _match_gemma_weight(w_arg, x_v.dtype)
                                    if (allow_gemma and has_gemma_fp8)
                                    else None
                                )
                                if matched_w is not None:
                                    raw_w, _ = matched_w
                                    _replace_af_two_outputs(
                                        graph,
                                        node,
                                        users,
                                        res_idx,
                                        scale_idx,
                                        torch.ops.vllm.hcu_gemma_rms_norm_fp8_quant_lightop.default,
                                        (x_n, raw_w, float(eps)),
                                    )
                                    bump("gemma_rms_fp8_quant")
                                    continue
                                w_v = _node_val(w_arg)
                                if (
                                    allow_rms
                                    and has_rms_fp8
                                    and w_v is not None
                                    and w_v.ndim == 1
                                    and w_v.dtype == x_v.dtype
                                ):
                                    _replace_af_two_outputs(
                                        graph,
                                        node,
                                        users,
                                        res_idx,
                                        scale_idx,
                                        torch.ops.vllm.hcu_rms_norm_fp8_quant_lightop.default,
                                        (x_n, w_arg, float(eps)),
                                    )
                                    bump("rms_fp8_quant")
                                    continue

                    # 2d-ii. FusedAddRMSNorm / GemmaFusedAddRMSNorm + dynamic FP8 quant
                    if (
                        fuse_norm
                        and vllm_ir_add_rms_default is not None
                        and inp.op == "call_function"
                        and inp.target is operator.getitem
                        and len(inp.args) == 2
                        and inp.args[1] == 0
                        and isinstance(inp.args[0], fx.Node)
                        and inp.args[0].op == "call_function"
                        and inp.args[0].target == vllm_ir_add_rms_default
                    ):
                        ir_node = inp.args[0]
                        var_size = _variance_size_override(ir_node, 4)
                        if var_size is None and len(ir_node.args) >= 4:
                            x_n, r_n, w_arg, eps = ir_node.args[:4]
                            x_v, r_v = _node_val(x_n), _node_val(r_n)
                            if (
                                _is_cuda_low_prec(x_n)
                                and _is_fp8_device_supported(x_n, r_n, res_buf, scale_buf)
                                and x_v is not None
                                and x_v.ndim == 2
                                and _quant_buf_shapes_match(
                                    res_val, scale_val, x_v.shape[0], x_v.shape[1]
                                )
                                and r_v is not None
                                and r_v.ndim == 2
                                and _is_contiguous_meta(r_v)
                                and r_v.dtype == x_v.dtype
                                and isinstance(eps, (int, float))
                                and math.isfinite(eps)
                            ):
                                ir_users = _af_getitem_users(ir_node)
                                if (
                                    ir_users is not None
                                    and set(ir_users.keys()).issubset({0, 1})
                                    and (
                                        1 not in ir_users
                                        or _all_users_after(ir_users[1], node, graph)
                                    )
                                ):
                                    matched_w = (
                                        _match_gemma_weight(w_arg, x_v.dtype)
                                        if (allow_gemma and has_gemma_fp8)
                                        else None
                                    )
                                    w_v = _node_val(w_arg)
                                    target_op = None
                                    raw_w = None
                                    bump_key = None
                                    if matched_w is not None:
                                        raw_w, _ = matched_w
                                        target_op = torch.ops.vllm.hcu_gemma_add_rms_norm_fp8_quant_lightop.default
                                        bump_key = "gemma_add_rms_fp8_quant"
                                    elif (
                                        allow_rms
                                        and has_rms_fp8
                                        and w_v is not None
                                        and w_v.ndim == 1
                                        and w_v.dtype == x_v.dtype
                                    ):
                                        raw_w = w_arg
                                        target_op = torch.ops.vllm.hcu_add_rms_norm_fp8_quant_lightop.default
                                        bump_key = "add_rms_fp8_quant"
                                    if target_op is not None:
                                        from torch._higher_order_ops.auto_functionalize import (
                                            auto_functionalized,
                                        )

                                        res_buf = named.get("result")
                                        scale_buf = named.get("scale")
                                        with graph.inserting_before(node):
                                            new_af = graph.call_function(
                                                auto_functionalized,
                                                args=(target_op,),
                                                kwargs={
                                                    "result": res_buf,
                                                    "x": x_n,
                                                    "weight": raw_w,
                                                    "scale": scale_buf,
                                                    "epsilon": float(eps),
                                                    "residual": r_n,
                                                },
                                            )
                                            new_q = graph.call_function(operator.getitem, args=(new_af, 1))
                                            new_s = graph.call_function(operator.getitem, args=(new_af, 2))
                                            new_r = graph.call_function(operator.getitem, args=(new_af, 3))
                                        if res_idx in users:
                                            _copy_output_meta(new_q, users[res_idx])
                                            users[res_idx].replace_all_uses_with(new_q)
                                        if scale_idx in users:
                                            _copy_output_meta(new_s, users[scale_idx])
                                            users[scale_idx].replace_all_uses_with(new_s)
                                        if 1 in ir_users:
                                            _copy_output_meta(new_r, ir_users[1])
                                            ir_users[1].replace_all_uses_with(new_r)
                                        bump(bump_key)
                                        continue

            # ---------------------------------------------------------------
            # Stage 2e: ATen dynamic per-token FP8 quant (QuantFP8.forward_native)
            # on gfx938 (default VLLM_COMPILE custom_ops=['none'] path).
            # Only fuse patterns benchmarked faster than Core Inductor Triton:
            #   - SiluAndMul + ATen FP8 (1.20x-1.90x across M=1..1024)
            #   - FusedAddRMSNorm / GemmaFusedAddRMSNorm + ATen FP8 (1.50x-2.36x
            #     at M=16..1024; standalone RMSNorm without residual stays with
            #     Core Inductor where single-kernel Triton wins at M<=64).
            # ---------------------------------------------------------------
            if allow_quant_fp8 and (
                (fuse_act and has_silu_quant)
                or (fuse_norm and (has_rms_fp8 or has_gemma_fp8))
            ):
                for node in list(graph.nodes):
                    if not node.users:
                        continue
                    matched_aten = _match_aten_dyn_fp8_quant(node)
                    if matched_aten is None:
                        continue
                    src_node, _raw_y, scale_node, dead_scale_users = matched_aten
                    if not _is_fp8_device_supported(src_node, node, scale_node):
                        continue

                    # 2e-i. SiluAndMul + ATen dynamic FP8 quant
                    if fuse_act and has_silu_quant:
                        silu_x = _match_silu_and_mul(src_node, af_ops)
                        sx_v = _node_val(silu_x) if silu_x is not None else None
                        if (
                            silu_x is not None
                            and sx_v is not None
                            and sx_v.ndim == 2
                            and _is_fp8_device_supported(silu_x, node, scale_node)
                            and _all_users_after(
                                scale_node, node, graph, ignore=dead_scale_users
                            )
                        ):
                            with graph.inserting_before(node):
                                new_op = graph.call_function(
                                    torch.ops.vllm.hcu_silu_mul_fp8_quant_lightop.default,
                                    args=(silu_x,),
                                )
                                new_q = graph.call_function(operator.getitem, args=(new_op, 0))
                                new_s = graph.call_function(operator.getitem, args=(new_op, 1))
                            _copy_output_meta(new_q, node)
                            _copy_output_meta(new_s, scale_node)
                            node.replace_all_uses_with(new_q)
                            scale_node.replace_all_uses_with(
                                new_s,
                                delete_user_cb=lambda u, _dead=dead_scale_users: u not in _dead,
                            )
                            bump("silu_mul_fp8_quant")
                            continue

                    # 2e-ii. FusedAddRMSNorm / GemmaFusedAddRMSNorm + ATen dynamic FP8 quant
                    if (
                        fuse_norm
                        and vllm_ir_add_rms_default is not None
                        and src_node.op == "call_function"
                        and src_node.target is operator.getitem
                        and len(src_node.args) == 2
                        and src_node.args[1] == 0
                        and isinstance(src_node.args[0], fx.Node)
                        and src_node.args[0].op == "call_function"
                        and src_node.args[0].target == vllm_ir_add_rms_default
                    ):
                        ir_node = src_node.args[0]
                        var_size = _variance_size_override(ir_node, 4)
                        if var_size is None and len(ir_node.args) >= 4:
                            x_n, r_n, w_arg, eps = ir_node.args[:4]
                            x_v, r_v = _node_val(x_n), _node_val(r_n)
                            h_dim = _const_int(x_v.shape[-1]) if x_v is not None else None
                            if (
                                _is_cuda_low_prec(x_n)
                                and _is_fp8_device_supported(x_n, r_n, node, scale_node)
                                and x_v is not None
                                and x_v.ndim == 2
                                and h_dim is not None
                                and h_dim > 0
                                and r_v is not None
                                and r_v.ndim == 2
                                and _is_contiguous_meta(r_v)
                                and r_v.dtype == x_v.dtype
                                and isinstance(eps, (int, float))
                                and math.isfinite(eps)
                            ):
                                ir_users = _af_getitem_users(ir_node)
                                if (
                                    ir_users is not None
                                    and set(ir_users.keys()).issubset({0, 1})
                                    and _all_users_after(
                                        scale_node, node, graph, ignore=dead_scale_users
                                    )
                                    and (
                                        1 not in ir_users
                                        or _all_users_after(ir_users[1], node, graph)
                                    )
                                ):
                                    matched_w = (
                                        _match_gemma_weight(w_arg, x_v.dtype)
                                        if (allow_gemma and has_gemma_fp8)
                                        else None
                                    )
                                    w_v = _node_val(w_arg)
                                    target_op = None
                                    raw_w = None
                                    bump_key = None
                                    if matched_w is not None:
                                        raw_w, _ = matched_w
                                        target_op = torch.ops.vllm.hcu_gemma_add_rms_norm_fp8_quant_lightop.default
                                        bump_key = "gemma_add_rms_fp8_quant"
                                    elif (
                                        allow_rms
                                        and has_rms_fp8
                                        and w_v is not None
                                        and w_v.ndim == 1
                                        and w_v.dtype == x_v.dtype
                                    ):
                                        raw_w = w_arg
                                        target_op = torch.ops.vllm.hcu_add_rms_norm_fp8_quant_lightop.default
                                        bump_key = "add_rms_fp8_quant"
                                    if target_op is not None:
                                        from torch._higher_order_ops.auto_functionalize import (
                                            auto_functionalized,
                                        )

                                        d0_val = x_v.shape[0]
                                        with graph.inserting_before(node):
                                            if isinstance(d0_val, int):
                                                d0_arg: Any = d0_val
                                            else:
                                                d0_arg = graph.call_function(
                                                    torch.ops.aten.sym_size.int,
                                                    args=(x_n, 0),
                                                )
                                                d0_arg.meta["val"] = d0_val
                                            res_buf = graph.call_function(
                                                torch.ops.aten.empty.memory_format,
                                                args=([d0_arg, h_dim],),
                                                kwargs={
                                                    "dtype": torch.float8_e4m3fn,
                                                    "device": x_v.device,
                                                    "pin_memory": False,
                                                },
                                            )
                                            _copy_output_meta(res_buf, node)
                                            scale_buf = graph.call_function(
                                                torch.ops.aten.empty.memory_format,
                                                args=([d0_arg, 1],),
                                                kwargs={
                                                    "dtype": torch.float32,
                                                    "device": x_v.device,
                                                    "pin_memory": False,
                                                },
                                            )
                                            _copy_output_meta(scale_buf, scale_node)
                                            new_af = graph.call_function(
                                                auto_functionalized,
                                                args=(target_op,),
                                                kwargs={
                                                    "result": res_buf,
                                                    "x": x_n,
                                                    "weight": raw_w,
                                                    "scale": scale_buf,
                                                    "epsilon": float(eps),
                                                    "residual": r_n,
                                                },
                                            )
                                            new_q = graph.call_function(operator.getitem, args=(new_af, 1))
                                            new_s = graph.call_function(operator.getitem, args=(new_af, 2))
                                            new_r = graph.call_function(operator.getitem, args=(new_af, 3))
                                        _copy_output_meta(new_q, node)
                                        _copy_output_meta(new_s, scale_node)
                                        node.replace_all_uses_with(new_q)
                                        scale_node.replace_all_uses_with(
                                            new_s,
                                            delete_user_cb=lambda u, _dead=dead_scale_users: u not in _dead,
                                        )
                                        if 1 in ir_users:
                                            _copy_output_meta(new_r, ir_users[1])
                                            ir_users[1].replace_all_uses_with(new_r)
                                        bump(bump_key)
                                        continue

            if counts:
                graph.eliminate_dead_code()

            # ---------------------------------------------------------------
            # Stage 3: Remaining standalone SiluAndMul -> LightOp
            # ---------------------------------------------------------------
            if allow_silu and has_silu:
                for node in list(graph.nodes):
                    if not node.users:
                        continue
                    silu_x = _match_silu_and_mul(node, af_ops)
                    if silu_x is None:
                        continue
                    with graph.inserting_before(node):
                        new_out = graph.call_function(
                            torch.ops.vllm.hcu_silu_and_mul_lightop.default,
                            args=(silu_x,),
                        )
                    _copy_output_meta(new_out, node)
                    node.replace_all_uses_with(new_out)
                    bump("silu_and_mul")

            # ---------------------------------------------------------------
            # Stage 4: Remaining standalone compiled GemmaRMSNorm -> LightOp
            # ---------------------------------------------------------------
            if allow_gemma and has_gemma_norm:
                gemma_fwd = getattr(
                    torch.ops.vllm, "hcu_gemma_rmsnorm_forward_lightop", None
                )
                gemma_add = getattr(
                    torch.ops.vllm, "hcu_gemma_fused_add_rms_norm_lightop", None
                )
                if gemma_fwd is not None and vllm_ir_rms_default is not None:
                    for node in list(graph.nodes):
                        if (
                            not node.users
                            or node.op != "call_function"
                            or node.target != vllm_ir_rms_default
                        ):
                            continue
                        var_size = _variance_size_override(node, 3)
                        if var_size is not None or len(node.args) < 3:
                            continue
                        x_n, w_add, eps = node.args[:3]
                        x_v = _node_val(x_n)
                        if (
                            not _is_cuda_low_prec(x_n)
                            or x_v is None
                            or not _is_contiguous_meta(x_v)
                            or not isinstance(eps, (int, float))
                            or not math.isfinite(eps)
                        ):
                            continue
                        matched_w = _match_gemma_weight(w_add, x_v.dtype)
                        if matched_w is None:
                            continue
                        raw_w, _ = matched_w
                        with graph.inserting_before(node):
                            new_out = graph.call_function(
                                gemma_fwd.default,
                                args=(x_n, raw_w, float(eps), False),
                            )
                        _copy_output_meta(new_out, node)
                        node.replace_all_uses_with(new_out)
                        bump("gemma_rms_norm")

                if gemma_add is not None and vllm_ir_add_rms_default is not None:
                    from torch._higher_order_ops.auto_functionalize import (
                        auto_functionalized,
                    )

                    for node in list(graph.nodes):
                        if (
                            not node.users
                            or node.op != "call_function"
                            or node.target != vllm_ir_add_rms_default
                        ):
                            continue
                        var_size = _variance_size_override(node, 4)
                        if var_size is not None or len(node.args) < 4:
                            continue
                        x_n, r_n, w_add, eps = node.args[:4]
                        x_v, r_v = _node_val(x_n), _node_val(r_n)
                        if (
                            not _is_cuda_low_prec(x_n)
                            or x_v is None
                            or r_v is None
                            or not _is_contiguous_meta(x_v)
                            or not _is_contiguous_meta(r_v)
                            or r_v.dtype != x_v.dtype
                            or not isinstance(eps, (int, float))
                            or not math.isfinite(eps)
                        ):
                            continue
                        matched_w = _match_gemma_weight(w_add, x_v.dtype)
                        if matched_w is None:
                            continue
                        ir_users = _af_getitem_users(node)
                        if ir_users is None or not set(ir_users.keys()).issubset({0, 1}):
                            continue
                        # Only lower GemmaAddRMS when inputs are distinct, freshly allocated,
                        # single-use intermediates so FixFunctionalization avoids clones
                        # (cloned GemmaAddRMS regresses at large M).
                        if x_n is r_n or not (
                            _is_safe_inplace_buffer(x_n) and _is_safe_inplace_buffer(r_n)
                        ):
                            continue
                        raw_w, _ = matched_w
                        with graph.inserting_before(node):
                            new_af = graph.call_function(
                                auto_functionalized,
                                args=(gemma_add.default,),
                                kwargs={
                                    "x": x_n,
                                    "residual": r_n,
                                    "weight": raw_w,
                                    "variance_epsilon": float(eps),
                                },
                            )
                            new_y = graph.call_function(operator.getitem, args=(new_af, 1))
                            new_r = graph.call_function(operator.getitem, args=(new_af, 2))
                        if 0 in ir_users:
                            _copy_output_meta(new_y, ir_users[0])
                            ir_users[0].replace_all_uses_with(new_y)
                        if 1 in ir_users:
                            _copy_output_meta(new_r, ir_users[1])
                            ir_users[1].replace_all_uses_with(new_r)
                        bump("gemma_add_rms_norm")

            self.last_counts = dict(counts)
            if counts:
                graph.eliminate_dead_code()
                summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
                _logger().info_once(
                    "HCU LightOp post-grad fusion pass active (%s): %s",
                    self._arch or "hcu",
                    summary,
                )

        def uuid(self) -> str:
            import hashlib
            from pathlib import Path
            from vllm import envs

            try:
                module_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
            except Exception:
                module_sha = self.hash_source(self)
            opt_level = getattr(self._config, "optimization_level", None)
            core_none_default = "none" in self._custom_ops and (
                opt_level is None or int(opt_level) != 0
            )
            return self.hash_dict(
                {
                    "pass": "hcu_lightop_fusion_v4",
                    "module_sha": module_sha,
                    "enabled": optional_custom_ops_allowed(),
                    "batch_invariant": bool(envs.VLLM_BATCH_INVARIANT),
                    "gemma_enabled": gemma_rms_norm_enabled(),
                    "current_arch": _device_arch(_current_device_index()),
                    "device_arches": _visible_device_arches(),
                    "custom_ops": self._custom_ops,
                    "fuse_act_quant": bool(self._pass_config.fuse_act_quant) or core_none_default,
                    "fuse_norm_quant": bool(self._pass_config.fuse_norm_quant) or core_none_default,
                }
            )

    return HcuLightopFusionPass


def _bind_pass_manager(module) -> None:
    global _PASS_MANAGER_HOOKED
    cls = getattr(module, "PostGradPassManager", None)
    if cls is None:
        return
    orig_configure = getattr(cls, "configure", None)
    if orig_configure is None or getattr(orig_configure, "_hcu_lightop_fusion", False):
        _PASS_MANAGER_HOOKED = True
        return

    @wraps(orig_configure)
    def configure(self, config) -> None:
        orig_configure(self, config)
        import torch
        from vllm import envs

        if not optional_custom_ops_allowed() or envs.VLLM_BATCH_INVARIANT:
            return
        if not torch.cuda.is_available():
            return
        pass_cls = _build_pass_class()
        self.passes.append(pass_cls(config))
        orig_fix = getattr(self, "fix_functionalization", None)
        if orig_fix is not None and not getattr(orig_fix, "_hcu_fix_wrapped", False):
            def wrapped_fix(graph: fx.Graph) -> None:
                orig_fix(graph)
                _defunctionalize_safe_hcu_ops(graph)

            wrapped_fix.uuid = orig_fix.uuid
            wrapped_fix._hcu_fix_wrapped = True
            self.fix_functionalization = wrapped_fix

    configure._hcu_lightop_fusion = True
    configure._hcu_original = orig_configure
    cls.configure = configure
    _PASS_MANAGER_HOOKED = True


def _bind_eager_silu_and_mul(module) -> None:
    """Use LightOp fuse_silu_and_mul for eager / CompilationMode.NONE paths.

    Preserves the ``SiluAndMul`` class identity (no OOT subclass) so callers
    checking ``type(act_fn) is SiluAndMul`` and package-boundary guards stay
    intact. Under ``torch.compile``, delegates to Core so ``HcuLightopFusionPass``
    can fuse ``SiluAndMul + INT8/FP8`` or lower standalone ``SiluAndMul``.
    """
    cls = getattr(module, "SiluAndMul", None)
    if cls is None:
        return
    orig = getattr(cls, "forward_cuda", None)
    if orig is None or getattr(orig, "_hcu_lightop_silu", False):
        return

    @wraps(orig)
    def hcu_forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        import torch
        from vllm import envs

        if (
            not torch.compiler.is_compiling()
            and optional_custom_ops_allowed()
            and not envs.VLLM_BATCH_INVARIANT
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and x.ndim >= 2
            and x.shape[-1] > 0
            and x.shape[-1] % 2 == 0
        ):
            try:
                from vllm.model_executor.custom_op import (
                    get_cached_compilation_config,
                )

                if "-silu_and_mul" in get_cached_compilation_config().custom_ops:
                    return orig(self, x)
            except Exception:
                pass
            fn = _resolve_lightop("lightop.activation", "fuse_silu_and_mul")
            if fn is not None:
                x_c = x if x.is_contiguous() else x.contiguous()
                d = x_c.shape[-1] // 2
                out = torch.empty((*x_c.shape[:-1], d), dtype=x_c.dtype, device=x_c.device)
                if x_c.numel() > 0:
                    fn(x_c.view(-1, x_c.shape[-1]), out.view(-1, d))
                _logger().info_once(
                    "HCU LightOp fuse_silu_and_mul active for eager SiluAndMul (dtype=%s)",
                    x_c.dtype,
                )
                return out
        return orig(self, x)

    hcu_forward_cuda._hcu_lightop_silu = True
    hcu_forward_cuda._hcu_original = orig
    cls.forward_cuda = hcu_forward_cuda


def install() -> bool:
    """Hook vLLM's PostGradPassManager and eager SiluAndMul.

    Register custom ops eagerly so fresh workers that reload an AOT-compiled
    artifact directly from disk (bypassing ``PostGradPassManager.configure``)
    still resolve ``torch.ops.vllm.hcu_*_lightop``.
    """
    from hcu_adapter.infra import post_import

    ensure_custom_ops_registered()
    post_import.on_module_loaded(
        "vllm.compilation.passes.pass_manager",
        _bind_pass_manager,
    )
    post_import.on_module_loaded(
        "vllm.model_executor.layers.activation",
        _bind_eager_silu_and_mul,
    )
    return True


def compile_identity() -> str:
    """Pure-Python compile-cache identity (safe when torch/vllm are absent)."""
    import hashlib
    from pathlib import Path

    try:
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    except Exception:
        sha = "unknown"
    return (
        f"lightop-fusion-v3:enabled={int(optional_custom_ops_allowed())}"
        f":gemma={int(gemma_rms_norm_enabled())}:sha={sha}"
    )


def check_health() -> None:
    return None


__all__ = [
    "check_health",
    "compile_identity",
    "ensure_custom_ops_registered",
    "install",
]
