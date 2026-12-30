"""Binary gfx936 routed reduction and shared expert addition."""

import ast
import functools
import hashlib
import importlib
import inspect
from pathlib import Path
import sys

import torch
from torch.utils._python_dispatch import is_in_torch_dispatch_mode
import triton
from triton.language import constexpr

from vllm_hcu.model_executor.layers.fused_moe import aiter_moe_dispatch as dispatch
from vllm_hcu.platforms import envs as henvs

from . import _matches_source, _native_packet, _warn_incompatible, verified_policy
from ..aot import BinaryUnavailable, binary_kernel
from ..model import Policy, _can_rewrite, _compile, _name, _source, eager

_ROUTED = dispatch._MOE_REDUCTION_SCOPE


def _reduction_consumers(native, aiter, methods, other_consumers):
    """Capture the actual lookup sites between SlimQuant and the shared add."""
    from vllm_hcu.model_executor.layers import quantization
    from vllm_hcu.model_executor.layers.quantization import (
        compressed_tensors_moe_runtime as runtime,
    )

    unpack = native.__globals__.get("_unpack")
    shared = native.__globals__.get("_moe_forward_shared")
    routed = native.__globals__.get("RoutedExperts")
    modular = getattr(routed, "forward_modular", None)
    apply = getattr(runtime, "apply_aiter_w4a8_moe", None)
    execute = getattr(runtime, "execute_aiter_moe", None)
    outplace = getattr(aiter, "outplace_fused_experts", None)
    expert = getattr(aiter, "moe_c_fused_experts", None)
    # AITER itself decorates this entry. Only its own compiler guard is
    # transparent; unwrapping an arbitrary decorator would lose postprocessing.
    guard = getattr(aiter, "torch_compile_guard", None)
    # The compiler guard itself calls this public torch.ops binding.
    expert_op = getattr(torch.ops.aiter, "moe_c_fused_experts", None)
    if (not _can_rewrite(unpack, "_unpack", native.__module__)
            or not _can_rewrite(shared, "_moe_forward_shared", native.__module__)
            or not _native_packet(expert_op, "aiter", "moe_c_fused_experts")
            or not isinstance(routed, type)
            or not _can_rewrite(modular, "forward_modular", routed.__module__)
            or not _can_rewrite(apply, "apply_aiter_w4a8_moe", runtime.__name__)
            or execute is not dispatch.execute_aiter_moe
            or not _can_rewrite(execute, "execute_aiter_moe", dispatch.__name__)
            or not _can_rewrite(outplace, "outplace_fused_experts", aiter.__name__)
            or not _can_rewrite(guard, "torch_compile_guard", "aiter.jit.utils.torch_guard")
            or not inspect.isfunction(expert) or hasattr(expert, "__wrapped__")
            or getattr(expert, "__globals__", None) is not guard.__globals__
            or expert.__qualname__ != "torch_compile_guard.<locals>.decorator.<locals>.wrapper_custom"):
        return None

    runner_functions = (native, unpack, shared, *methods)
    if not _matches_source(runner_functions):
        return None
    expert_impl = expert_op.op
    # A plugin can replace __code__ in place, including on a function
    # already registered as a custom op. Keep the code independently.
    functions = (*runner_functions, modular, apply, execute, expert, outplace,
                 expert_impl, *other_consumers)
    codes = [(fn, fn.__code__) for fn in functions if inspect.isfunction(fn)]
    if any(getattr(code, "co_qualname", fn.__qualname__) != fn.__qualname__
           for fn, code in codes):
        return None

    def unchanged(layer):
        experts = getattr(layer, "routed_experts", None)
        return (native.__globals__.get("_unpack") is unpack
                and native.__globals__.get("_moe_forward_shared") is shared
                and getattr(type(experts), "forward_modular", None) is modular
                and "forward_modular" not in vars(experts)
                and getattr(quantization, "compressed_tensors_moe_runtime", None) is runtime
                and getattr(runtime, "apply_aiter_w4a8_moe", None) is apply
                and getattr(runtime, "execute_aiter_moe", None) is execute
                and sys.modules.get("aiter.fused_moe_c") is aiter
                and getattr(aiter, "moe_c_fused_experts", None) is expert
                and getattr(torch.ops.aiter, "moe_c_fused_experts", None) is expert_op
                and expert_op.op is expert_impl
                and getattr(aiter, "outplace_fused_experts", None) is outplace
                and all(fn.__code__ is code for fn, code in codes))

    return unchanged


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
        if (not _native_packet(shared_entry, "vllm", "moe_forward_shared")
                or not _can_rewrite(native, "forward", runner.__module__)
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
        shared_impl = shared_entry.op
        direct = _reduction_consumers(
            native, aiter_module, consumers.values(), (reducer, marlin, shared_impl)
        )
        if direct is None:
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

        def can_defer(layer, tensor):
            method = getattr(layer, "_quant_method", None)
            expected = getattr(type(method), "_vllm_hcu_slimquant_moe_apply", None)
            expected_code = getattr(type(method), "_vllm_hcu_slimquant_moe_apply_code", None)
            # execute_aiter_moe resolves this binding on each call. Even an
            # in-place postprocessor needs the completed output before merge.
            # Dispatch modes may postprocess the packet result without
            # replacing the packet or any of the Python entry points.
            return (not is_in_torch_dispatch_mode()
                    and not torch.overrides.has_torch_function_unary(tensor)
                    and sys.modules.get("aiter.moe") is public
                    and getattr(public, "aiter_moe", None) is entry
                    and entry.__code__ is entry_code
                    and aiter_module.triton_moe_sum is maybe_reduce
                    and getattr(aiter_module, "fused_experts_impl_marlin", None) is marlin
                    and getattr(layer, "_forward_entry", None) is shared_entry
                    and shared_entry.op is shared_impl
                    and inspect.isfunction(expected) and "apply" not in vars(method)
                    and getattr(type(method), "apply", None) is expected
                    and expected.__code__ is expected_code
                    and direct(layer)
                    and all(name not in vars(layer) and getattr(type(layer), name, None) is fn
                            for name, fn in consumers.items()))

        @functools.wraps(reducer)
        def maybe_reduce(input_tensor, output_tensor, routed_scaling_factor=1.0, **kwargs):
            scope = _ROUTED.get()
            source, output = input_tensor, output_tensor
            if (scope is not None and henvs.optional_custom_op_enabled()
                    and scope.get("public_code") is entry_code
                    and can_defer(scope["layer"], source)  # Recheck after callbacks.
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
                    or layer.shared_experts is None or not can_defer(layer, hidden_states)):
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
