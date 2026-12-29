"""Binary gfx936 routed reduction and shared expert addition."""

import ast
import functools
import hashlib
import importlib
from pathlib import Path
import sys

import torch
import triton
from triton.language import constexpr

from vllm_hcu.model_executor.layers.fused_moe.aiter_moe_dispatch import (
    _MOE_REDUCTION_SCOPE as _ROUTED,
)
from vllm_hcu.platforms import envs as henvs

from . import _warn_incompatible, verified_policy
from ..aot import BinaryUnavailable, binary_kernel
from ..model import Policy, _can_rewrite, _compile, _name, _source, eager


def _public_aiter_entry(expected_digest):
    """Qualify the public dispatcher separately from the Marlin kernel module."""
    try:
        public = importlib.import_module("aiter.moe")
    except ModuleNotFoundError as error:
        if error.name not in ("aiter", "aiter.moe"):
            raise
        return None
    entry = getattr(public, "aiter_moe", None)
    path = getattr(public, "__file__", None)
    if (not isinstance(path, str) or not _can_rewrite(entry, "aiter_moe", "aiter.moe")
            or entry.__globals__ is not vars(public)):
        return None
    try:
        source = Path(path).read_bytes()
    except OSError:
        return None
    if hashlib.sha256(source).hexdigest() != expected_digest:
        return None
    # A runtime rewrite can reuse the same filename and globals. Compile once
    # without executing the module, then compare against its top-level code.
    code = entry.__code__
    if code not in compile(source, path, "exec", dont_inherit=True).co_consts:
        return None
    return public, entry, code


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
        shared_entry = getattr(torch.ops.vllm, "moe_forward_shared", None)
        # A wrapper anywhere between the reduction and the shared add can
        # consume the unwritten output. Recomputing at the add is then too late.
        consumers = {name: getattr(runner, name) for name in (
            "_apply_quant_method", "_maybe_combine", "_forward_impl",
            "_can_fuse_kimi_k3_latent_all_reduce", "_maybe_apply_routed_scale_to_output",
            "apply_routed_output_transform",
        ) if hasattr(runner, name)}
        if (shared_entry is None or not _can_rewrite(native, "forward", runner.__module__)
                or any(not _can_rewrite(fn, name, runner.__module__)
                       for name, fn in consumers.items())
                or not _can_rewrite(reducer, "triton_moe_sum", "aiter.ops.triton.fused_moe")
                or (marlin is not None and not _can_rewrite(
                    marlin, "fused_experts_impl_marlin", aiter_module.__name__))):
            return
        binding = _public_aiter_entry(self.policy.data["aiter_moe_sha256"])
        if binding is None:
            return
        public, entry, entry_code = binding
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
                        and output.data_ptr() == routed.data_ptr()
                        and output.shape == routed.shape == shared.shape
                        and output.device == routed.device == shared.device
                        and output.dtype == routed.dtype == shared.dtype
                        and routed.is_contiguous() and shared.is_contiguous()):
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

        def can_defer(layer):
            method = getattr(layer, "_quant_method", None)
            expected = getattr(type(method), "_vllm_hcu_slimquant_moe_apply", None)
            # execute_aiter_moe resolves this binding on each call. Even an
            # in-place postprocessor needs the completed output before merge.
            return (sys.modules.get("aiter.moe") is public
                    and getattr(public, "aiter_moe", None) is entry
                    and entry.__code__ is entry_code
                    and aiter_module.triton_moe_sum is maybe_reduce
                    and getattr(aiter_module, "fused_experts_impl_marlin", None) is marlin
                    and getattr(layer, "_forward_entry", None) is shared_entry
                    and expected is not None and "apply" not in vars(method)
                    and type(method).apply is expected
                    and all(name not in vars(layer) and getattr(type(layer), name, None) is fn
                            for name, fn in consumers.items()))

        @functools.wraps(reducer)
        def maybe_reduce(input_tensor, output_tensor, routed_scaling_factor=1.0, **kwargs):
            scope = _ROUTED.get()
            source, output = input_tensor, output_tensor
            if (scope is not None and henvs.optional_custom_op_enabled()
                    and scope.get("public_code") is entry_code
                    and can_defer(scope["layer"])  # Callbacks can install wrappers mid-forward.
                    and not kwargs and output.shape == (scope["rows"], 2048)
                    and output.dtype == torch.bfloat16 and output.is_contiguous()
                    and source.shape == (scope["rows"], 8, 2048)
                    and source.device == output.device == scope["device"]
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
            if torch.compiler.is_compiling():
                return native(layer, hidden_states, *args, **kwargs)
            if _ROUTED.get() is not None:
                # A nested native runner must not defer into its caller's scope.
                token = _ROUTED.set(None)
                try:
                    return native(layer, hidden_states, *args, **kwargs)
                finally:
                    _ROUTED.reset(token)
            if not henvs.optional_custom_op_enabled():
                return native(layer, hidden_states, *args, **kwargs)
            rows = hidden_states.size(0)
            cfg = hooks.policy.config("moe_sum_add", rows)
            m = layer.moe_config
            if (not cfg or not 512 <= rows <= 32768 or not eager(hidden_states)
                    or hidden_states.shape != (rows, 2048) or m.tp_size != 1 or m.dp_size != 1
                    or m.ep_size != 1 or m.pcp_size != 1 or m.is_sequence_parallel
                    or layer.routed_scaling_factor != 1.0
                    or layer.routed_input_transform is not None
                    or layer.routed_output_transform is not None or layer._ep_fused_combine
                    or layer.shared_experts is None or not can_defer(layer)):
                return native(layer, hidden_states, *args, **kwargs)
            scope = {"layer": layer, "rows": rows, "device": hidden_states.device,
                     "public_entry": entry,
                     "hidden_ptr": hidden_states.data_ptr(),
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
