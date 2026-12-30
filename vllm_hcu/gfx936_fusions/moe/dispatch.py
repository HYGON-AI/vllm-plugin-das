"""Install a process-local replacement for the channel-wise Marlin MoE bridge."""

import ast
from contextlib import suppress
from functools import lru_cache
import inspect
import json
import logging
import os
from pathlib import Path
from textwrap import indent

import torch
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from vllm_hcu.patch.import_coordinator import OptionalPatchUnavailable
from vllm_hcu.platforms import envs as henvs

from . import _matches_source, _native_packet, verified_policy
from ..aot import BinaryUnavailable
from ..model import _can_rewrite
from .epilogue import Schedule, TOP_K, fuse, native_quant_backend


_DISPATCH_NAME = "_gfx936_moe_swiglu_quant"
_ACTIVATION = '        if (activation == "silu" and is_gated\n'
_AFTER_ACTIVATION = "\n        if use_w16a16:\n"
_DOWN = "invoke_fused_moe_kernel_marlin(intermediate_cache2,"
_SCALE = "                                curr_a2_scale,"


@lru_cache(maxsize=None)
def is_gfx936(device):
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx936"


def _guarded_packet(fn, name):
    # AITER's compiler guard closes over the operator name. It can be
    # imported under a second module name, so check the actual binding.
    packet = getattr(torch.ops.aiter, name, None)
    if (not inspect.isfunction(fn) or hasattr(fn, "__wrapped__")
            or fn.__qualname__ != "torch_compile_guard.<locals>.decorator.<locals>.wrapper_custom"
            or fn.__code__.co_name != "wrapper_custom"
            or inspect.getclosurevars(fn).nonlocals.get("loadName") != name
            or not _native_packet(packet, "aiter", name)):
        raise OptionalPatchUnavailable(f"Keeping the customized AITER {name} entry")
    return packet


def _bridge_guard(module):
    # Prequantized down-projection skips the activation and input quantizer.
    # Keep the original block if any of those live call sites change.
    plain = ("invoke_fused_moe_kernel_marlin", "moe_kernel_prepare_input", "per_token_quant_int8")
    ops = ("moe_c_silu_and_mul", "dynamic_per_token_scaled_quant")
    bindings = {name: getattr(module, name, None) for name in (*plain, *ops)}
    triton_quant = getattr(module, "_per_token_quant_int8", None)
    kernel = getattr(triton_quant, "fn", None)
    if (not _can_rewrite(kernel, "_per_token_quant_int8", module.__name__)
            or not all(_can_rewrite(bindings[name], name, module.__name__) for name in plain)
            or not _matches_source((kernel, *(bindings[name] for name in plain)))):
        raise OptionalPatchUnavailable("Keeping the customized Marlin quantizer")
    packets = {name: _guarded_packet(bindings[name], name) for name in ops}
    if not _matches_source(tuple(bindings[name] for name in ops)):
        raise OptionalPatchUnavailable("Keeping the customized AITER compiler guard")
    codes = [(name, fn, fn.__code__) for name, fn in bindings.items()]
    payloads = [(name, packet, packet.op) for name, packet in packets.items()]
    kernel_code = kernel.__code__

    def unchanged():
        return (getattr(module, "_per_token_quant_int8", None) is triton_quant
                and getattr(triton_quant, "fn", None) is kernel and kernel.__code__ is kernel_code
                and all(getattr(module, name, None) is fn and fn.__code__ is code
                        for name, fn, code in codes)
                and all(getattr(torch.ops.aiter, name, None) is packet and packet.op is op
                        for name, packet, op in payloads))

    return unchanged


class Dispatch:
    def __init__(self, policy, module, audit=None, after=None):
        self.unchanged = _bridge_guard(module)
        self.cells = [
            (cell["min_tokens"], cell["max_tokens"], cell["backend"],
             Schedule(**cell["schedule"]))
            for cell in policy["cells"]
        ]
        if not self.cells or any(lo < 512 or hi > 32768 or hi < lo or not cfg.legal()
                                 for lo, hi, _, cfg in self.cells):
            raise ValueError("Invalid measured MoE bridge policy")
        self.audit = Path(audit) if audit else None
        self.after = Path(after) if after else None
        self.stream = None
        self.pid = None
        self.marker = json.dumps({"aiter_sha256": policy["aiter_sha256"], "cells": len(self.cells)}) + "\n"

    def _disable_audit(self, error):
        logging.getLogger(__name__).warning("Disabling gfx936 MoE audit: %s", error)
        self.audit = None
        if self.stream is not None:
            with suppress(OSError):
                self.stream.close()
        self.stream = None

    def prepare_audit(self):
        if self.audit is None:
            return
        try:
            self.audit.mkdir(parents=True, exist_ok=True)
            pid = os.getpid()
            (self.audit / f"moe-installed-{pid}.json").write_text(self.marker)
            self.pid = pid
        except OSError as error:
            self._disable_audit(error)

    def record(self, tokens, backend, schedule, mode):
        if self.audit is None:
            return
        try:
            if self.after is not None and not self.after.exists():
                return
            self.after = None
            if self.pid != os.getpid():
                self.stream = None
                self.prepare_audit()
                if self.audit is None:
                    return
            if self.stream is None:
                self.stream = (self.audit / f"moe-routes-{self.pid}.tsv").open("a", buffering=1)
            self.stream.write(f"{tokens}\t{backend}\t{schedule.rows}\t{schedule.warps}"
                              f"\t{schedule.lanes}\t{schedule.vector}\t{mode}\n")
        except OSError as error:
            self._disable_audit(error)

    def __call__(self, gemm1, w1, w2, expert_map, block_shape, scale2,
                 up_mode, activation, is_gated, alpha, limit, quant_flags):
        if torch.compiler.is_compiling() or not henvs.optional_custom_op_enabled():
            return None
        tokens = gemm1.shape[0]
        if (quant_flags != (True, False, False, False, False, False, False, False, False)
                or activation != "silu" or not is_gated or alpha is not None
                or limit is not None or expert_map is not None or block_shape is not None
                or scale2 is not None or gemm1.shape != (tokens, TOP_K, 1024)
                or w1.shape != (256, 1024, 1024) or w2.shape != (256, 2048, 256)
                or gemm1.dtype != torch.bfloat16 or not gemm1.is_cuda
                or not gemm1.is_contiguous() or tokens < 512):
            return None
        backend = native_quant_backend(tokens * TOP_K)
        for first, last, native, schedule in self.cells:
            if native == backend and first <= tokens <= last:
                if (not is_gfx936(gemm1.device) or torch.cuda.is_current_stream_capturing()
                        or is_in_torch_dispatch_mode() or torch.overrides.has_torch_function_unary(gemm1)
                        or not self.unchanged()):
                    return None
                try:
                    result = fuse(gemm1, schedule, backend)
                except BinaryUnavailable:
                    return None
                self.record(tokens, backend, schedule, up_mode)
                return result
        return None


def rewrite(original, namespace):
    """Replace the observed activation call and the two down-projection inputs."""
    if not _can_rewrite(original, "fused_experts_impl_marlin", namespace["__name__"]):
        raise OptionalPatchUnavailable("Keeping the customized AITER Marlin entry")
    lines, first_line = inspect.getsourcelines(original.__code__)
    source = "".join(lines)
    if (source.count(_ACTIVATION) != 1 or source.count(_DOWN) != 1
            or not source.startswith("def fused_experts_impl_marlin(")):
        raise ValueError("AITER Marlin activation call site changed")
    start = source.index(_ACTIVATION)
    stop = source.index(_AFTER_ACTIVATION, start)
    native = source[start:stop].rstrip()
    if "moe_c_silu_and_mul(" not in native or "_apply_activation(" not in native:
        raise ValueError("AITER Marlin activation block changed")
    before = source[:start]
    after = source[stop:]
    if after.count(_SCALE) != 1 or "is_bottom = True" not in after:
        raise ValueError("AITER Marlin down-projection inputs changed")
    before += f"""        _gfx936_moe_bridge = {_DISPATCH_NAME}(
            intermediate_cache1, w1, w2, expert_map, block_shape, curr_a2_scale,
            config["MODE"], activation, is_gated, gemm1_alpha, gemm1_limit,
            (use_int8_w4a8, use_fp8_w8a8, use_int8_w8a8, use_fp4_w4a8,
             use_int8_w8a16, use_int4_w4a16, use_fp4_w4a16,
             use_int4_w4a16_base, use_w16a16))
        if _gfx936_moe_bridge is None:
"""
    after = after.replace(
        _DOWN, "invoke_fused_moe_kernel_marlin(\n"
        "                                intermediate_cache2 if _gfx936_moe_bridge is None else _gfx936_moe_bridge[0],")
    after = after.replace(
        _SCALE, "                                curr_a2_scale if _gfx936_moe_bridge is None else _gfx936_moe_bridge[1],")
    code = before + indent(native, "    ") + "\n" + after
    # Release both tensors after their last use, before the next chunk can
    # allocate a new pair. Locate the complete call, including keyword args.
    calls = [
        node for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "invoke_fused_moe_kernel_marlin"
        and any(kw.arg == "is_bottom" and isinstance(kw.value, ast.Constant)
                and kw.value.value is True for kw in node.value.keywords)
    ]
    if len(calls) != 1:
        raise ValueError("AITER Marlin down-projection call site changed")
    lines = code.splitlines()
    lines.insert(calls[0].end_lineno, " " * calls[0].col_offset + "del _gfx936_moe_bridge")
    code = "\n" * (first_line - 1) + "\n".join(lines)
    replacement = {}
    exec(compile(code, original.__code__.co_filename, "exec"), namespace, replacement)
    return replacement[original.__name__]


def install(module):
    if hasattr(module, _DISPATCH_NAME):
        current = getattr(module, _DISPATCH_NAME)
        if (isinstance(current, Dispatch)
                and getattr(module.fused_experts_impl_marlin, _DISPATCH_NAME, None) is current):
            return
        raise RuntimeError("MoE bridge has already been installed in this process")
    policy = verified_policy(module)
    if policy is None:
        raise OptionalPatchUnavailable("Unrecognized AITER Marlin source")
    dispatch = Dispatch(policy, module, os.environ.get("VLLM_HCU_GFX936_MOE_AUDIT"),
                        os.environ.get("VLLM_HCU_GFX936_AUDIT_AFTER"))
    replacement = rewrite(module.fused_experts_impl_marlin, vars(module))
    dispatch.prepare_audit()
    setattr(replacement, _DISPATCH_NAME, dispatch)
    setattr(module, _DISPATCH_NAME, dispatch)
    module.fused_experts_impl_marlin = replacement
