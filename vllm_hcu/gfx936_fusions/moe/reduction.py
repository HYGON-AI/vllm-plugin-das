"""Binary gfx936 routed reduction and shared expert addition."""

import ast
import contextvars
import functools
import importlib

import torch
import triton
from triton.language import constexpr

from vllm_hcu.platforms import envs as henvs

from . import _warn_incompatible, verified_policy
from ..aot import BinaryUnavailable, binary_kernel
from ..model import Policy, _can_rewrite, _compile, _name, _source, eager


_ROUTED = contextvars.ContextVar("gfx936_moe_routed", default=None)


@binary_kernel("26422b335edd4a7a4a12ab4f5fca9e6f2a71fd3affc4dbac49754f4f52e624fb")
def _moe_sum_shared(A, S, Y, M, SCALE, R: constexpr, C: constexpr,
                    FULL: constexpr):
    ...


def moe_sum_add(partial, shared, scaling, cfg):
    m = shared.size(0)
    r, c = cfg["rows"], cfg["block"]
    result = torch.empty_like(shared)
    _moe_sum_shared[(triton.cdiv(m, r), 2048 // c)](
        partial, shared, result, m, scaling, r, c, m % r == 0,
        num_warps=cfg["warps"], num_stages=1, enable_fp_fusion=False)
    return result


class Reduction:
    def __init__(self, policy):
        self.policy = policy

    def install_moe(self, runner, aiter_module):
        native = runner.forward
        reducer = aiter_module.triton_moe_sum
        marlin = getattr(aiter_module, "fused_experts_impl_marlin", None)
        # Deferring the sum is safe only when the runner and AITER agree on
        # when its output becomes valid. Check both before publishing any hook.
        if (not _can_rewrite(native, "forward", runner.__module__)
                or not _can_rewrite(reducer, "triton_moe_sum", "aiter.ops.triton.fused_moe")
                or (marlin is not None and not _can_rewrite(
                    marlin, "fused_experts_impl_marlin", aiter_module.__name__))):
            return
        tree, lineno = _source(native)
        hooks = self

        class MoEAdd(ast.NodeTransformer):
            count = 0

            def visit_BinOp(self, node):
                if (isinstance(node.op, ast.Add) and _name(node.left, "shared_output")
                        and _name(node.right, "fused_output")):
                    self.count += 1
                    return ast.Call(func=ast.Name(id="_gfx936_moe_final_sum", ctx=ast.Load()),
                                    args=[node.left, node.right], keywords=[])
                return self.generic_visit(node)

        edit = MoEAdd()
        code = edit.visit(tree)
        if edit.count != 1:
            raise RuntimeError("The shared-expert add call site changed")

        def merge(shared, routed):
            scope = _ROUTED.get()
            if scope is not None and scope["deferred"]:
                source, output, scaling = scope["input"]
                if (henvs.optional_custom_op_enabled()
                        and output.data_ptr() == routed.data_ptr() and shared.shape == routed.shape
                        and shared.dtype == torch.bfloat16 and shared.is_contiguous()):
                    try:
                        result = moe_sum_add(source, shared, scaling, scope["config"])
                    except BinaryUnavailable:
                        pass
                    else:
                        scope["deferred"] = False
                        hooks.policy.observe("moe_sum_add", source.shape[0])
                        return result
                reducer(source, output, scaling)
                scope["deferred"] = False
            return shared + routed

        replacement = _compile(native, code, lineno, {"_gfx936_moe_final_sum": merge})

        @functools.wraps(reducer)
        def maybe_reduce(input_tensor, output_tensor, routed_scaling_factor=1.0, **kwargs):
            scope = _ROUTED.get()
            source, output = input_tensor, output_tensor
            if (scope is not None and henvs.optional_custom_op_enabled()
                    and not kwargs and output.shape == (scope["rows"], 2048)
                    and output.dtype == torch.bfloat16 and output.is_contiguous()
                    and source.shape == (scope["rows"], 8, 2048) and source.device == output.device
                    and source.dtype == torch.bfloat16 and source.is_contiguous()
                    and routed_scaling_factor is not None
                    and output.data_ptr() != scope["hidden_ptr"]
                    and scope["input"] is None):
                scope["input"] = (source, output, routed_scaling_factor)
                scope["deferred"] = True
                return output
            return reducer(source, output, routed_scaling_factor, **kwargs)

        @functools.wraps(native)
        def forward(layer, hidden_states, *args, **kwargs):
            # The eager policy uses concrete row bins and a Python scope.
            # During fullgraph tracing retain the original MoE custom-op path.
            if (torch.compiler.is_compiling() or not henvs.optional_custom_op_enabled()
                    or aiter_module.triton_moe_sum is not maybe_reduce
                    or getattr(aiter_module, "fused_experts_impl_marlin", None) is not marlin):
                return native(layer, hidden_states, *args, **kwargs)
            rows = hidden_states.size(0)
            cfg = hooks.policy.config("moe_sum_add", rows)
            m = layer.moe_config
            if (not cfg or not 512 <= rows <= 32768 or not eager(hidden_states)
                    or hidden_states.shape != (rows, 2048) or m.tp_size != 1 or m.dp_size != 1
                    or m.ep_size != 1 or m.pcp_size != 1 or m.is_sequence_parallel
                    or layer.routed_scaling_factor != 1.0 or layer.routed_input_transform is not None
                    or layer.routed_output_transform is not None or layer._ep_fused_combine
                    or layer.shared_experts is None):
                return native(layer, hidden_states, *args, **kwargs)
            scope = {"rows": rows, "hidden_ptr": hidden_states.data_ptr(),
                     "config": cfg, "input": None, "deferred": False}
            token = _ROUTED.set(scope)
            try:
                result = replacement(layer, hidden_states, *args, **kwargs)
                if scope["deferred"]:
                    reducer(*scope["input"])
                return result
            finally:
                _ROUTED.reset(token)

        runner.forward = forward
        aiter_module.triton_moe_sum = maybe_reduce


def install(module, model, audit):
    try:
        aiter = importlib.import_module("aiter.fused_moe_c")
    except ModuleNotFoundError as error:
        # Do not hide a broken dependency inside an installed AITER module.
        if error.name not in ("aiter", "aiter.fused_moe_c"):
            raise
        _warn_incompatible()
        return
    bridge = verified_policy(aiter)
    if bridge is None:
        return
    moe = importlib.import_module("vllm_hcu.model_executor.layers.fused_moe.moe_runner")
    policy = Policy("moe_reduction", audit)
    policy.verify((module, moe))
    audit.source_sha256[aiter.__name__] = bridge["aiter_sha256"]
    Reduction(policy).install_moe(moe.MoERunner, aiter)
