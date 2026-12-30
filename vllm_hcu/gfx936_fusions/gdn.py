"""Binary gfx936 GDN mixed-output assembly."""

import ast
import importlib

import torch
import triton
from triton.language import constexpr

from vllm_hcu.platforms import envs as henvs

from .aot import BinaryUnavailable, binary_kernel
from .model import Policy, _can_rewrite, _compile, _name, _source, eager


@binary_kernel("5c2b55381ff5f50f2d032983414c45f16e1dd62ebaac0391a2bacff23b4e6bca")
def _join_gdn(D, P, Y, NDECODE, NPREFILL, TILE: constexpr, BRANCH: constexpr):
    ...


def gdn_join(decode, prefill, out, cfg):
    if cfg.get("native_cat"):
        torch.cat((decode, prefill), dim=1, out=out.unsqueeze(0))
        return out
    block = cfg["block"]
    d, p = decode.numel(), prefill.numel()
    groups = triton.cdiv(d, block) + triton.cdiv(p, block) if cfg["branch"] else triton.cdiv(d + p, block)
    _join_gdn[(groups,)](decode, prefill, out, d, p, block, cfg["branch"],
                        num_warps=cfg["warps"], num_stages=1)
    return out


class Gdn:
    def __init__(self, policy):
        self.policy = policy

    def join(self, decode, prefill, output, count, spec):
        if (not torch.compiler.is_compiling() and henvs.optional_custom_op_enabled()
                and spec is None and decode is not None and decode.ndim == prefill.ndim == 4
                and decode.shape[0] == prefill.shape[0] == 1
                and decode.shape[2:] == prefill.shape[2:] == output.shape[1:]
                and decode.device == prefill.device == output.device
                and decode.dtype == prefill.dtype == output.dtype
                and decode.is_contiguous() and prefill.is_contiguous()
                and count > 0 and count <= output.shape[0]
                and count == decode.shape[1] + prefill.shape[1]):
            target = output[:count]
            cfg = self.policy.config("gdn_join", count)
            if cfg and eager(target) and target.is_contiguous():
                try:
                    gdn_join(decode, prefill, target, cfg)
                except BinaryUnavailable:
                    pass
                else:
                    self.policy.observe("gdn_join", count)
                    return target.unsqueeze(0), True
        return torch.cat([decode, prefill], dim=1), False

    def install_gdn(self, owner):
        native = owner._forward_core
        if not _can_rewrite(native, "_forward_core", owner.__module__):
            return
        tree, lineno = _source(native)
        cats = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and len(n.targets) == 1 and _name(n.targets[0], "core_attn_out_non_spec")
                and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "cat"
                and n.value.args and isinstance(n.value.args[0], ast.List)
                and len(n.value.args[0].elts) == 2
                and _name(n.value.args[0].elts[0], "core_attn_out_decode")
                and _name(n.value.args[0].elts[1], "core_attn_out_non_spec")]
        stores = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                  and isinstance(n.value, ast.Call)
                  and isinstance(n.value.func, ast.Attribute)
                  and n.value.func.attr == "squeeze"
                  and _name(n.value.func.value, "core_attn_out_non_spec")
                  and isinstance(n.targets[0], ast.Subscript)
                  and _name(n.targets[0].value, "core_attn_out")]
        if len(cats) != 1 or len(stores) != 1:
            raise RuntimeError("The GDN mixed-output call sites changed")
        assignment = cats[0]
        assignment.targets = [ast.parse(
            "core_attn_out_non_spec, _gfx936_gdn_joined = None").body[0].targets[0]]
        assignment.value = ast.parse(
            "_gfx936_gdn_join(core_attn_out_decode, core_attn_out_non_spec, "
            "core_attn_out, num_actual_tokens, spec_sequence_masks)", mode="eval").body
        body = tree.body[0].body
        body.insert(int(ast.get_docstring(tree.body[0]) is not None),
                    ast.parse("_gfx936_gdn_joined = False").body[0])
        # A joined output is already in the caller's buffer.
        class SkipJoined(ast.NodeTransformer):
            def visit_Assign(self, node):
                if node is stores[0]:
                    condition = ast.parse("not _gfx936_gdn_joined", mode="eval").body
                    return ast.If(test=condition, body=[node], orelse=[])
                return node

        owner._forward_core = _compile(native, SkipJoined().visit(tree), lineno,
                                       {"_gfx936_gdn_join": self.join})


def install(module, model, audit):
    gdn = importlib.import_module("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn")
    policy = Policy("gdn", audit)
    policy.verify((module, gdn))
    Gdn(policy).install_gdn(gdn.QwenGatedDeltaNetAttention)
