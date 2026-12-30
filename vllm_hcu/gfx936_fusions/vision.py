"""Process-local hooks for the three binary vision fusions."""

import ast
import contextvars
import functools
import importlib

import torch

from vllm_hcu.patch.worker.op_opt._common import (
    declared_forward,
    has_vision_call_override,
    has_vision_quant_override,
    passthrough_forward,
)
from vllm_hcu.patch.worker.op_opt._vision_rotary import (
    record_rotary_dispatch,
    supports_rotary_dispatch,
)
from vllm_hcu.platforms import envs as henvs

from .aot import BinaryUnavailable
from .model import Policy, _can_rewrite, _compile, _name, _source, eager


_PREQUANT = contextvars.ContextVar("gfx936_vision_prequant", default=None)


class UnusedPrequant(RuntimeError):
    pass


def _use_prequant(input, packed):
    # A ROI scope is created only for an explicit packed operand. Normal
    # text projections must not read Python ContextVars during fullgraph tracing.
    if packed is None or torch.compiler.is_compiling() or not henvs.optional_custom_op_enabled():
        return False
    context = _PREQUANT.get()
    if context is None or packed is not context[1]:
        return False
    carrier = context[0]
    if (input.shape != carrier.shape or input.device != carrier.device
            or input.data_ptr() != carrier.data_ptr()):
        return False
    context[2] = True
    return True


def _patch_int8_runtime(module):
    native = module.apply_int8_linear
    if not _can_rewrite(native, "apply_int8_linear", module.__name__):
        return False
    if getattr(native, "_gfx936_prequant_installed", False):
        return True
    tree, lineno = _source(native)
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
               and any(_name(t, "use_fused_input") for t in n.targets)]
    if len(matches) != 1:
        raise RuntimeError("HCU prequantized linear call site changed")
    guard = ast.parse("_gfx936_vision_use_prequant(input, x_and_scale_quanted)", mode="eval").body
    matches[0].value = ast.BoolOp(op=ast.Or(), values=[guard, matches[0].value])
    replacement = _compile(native, tree, lineno, {"_gfx936_vision_use_prequant": _use_prequant})
    # Schemes can hold an imported alias to the public function.
    native.__code__ = replacement.__code__
    native._gfx936_prequant_installed = True
    return True


def _mlp_types():
    from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear

    return ColumnParallelLinear, torch.nn.GELU, RowParallelLinear


def _supports_packed(layer):
    scheme = getattr(layer, "scheme", None)
    method = getattr(layer, "quant_method", None)
    return (getattr(layer, "tp_size", None) == 1
            and not has_vision_quant_override(layer)
            and callable(getattr(scheme, "supports_quanted_inputs", None))
            and scheme.supports_quanted_inputs()
            # _linear passes the packed keyword directly to method.apply.
            and callable(getattr(method, "apply", None))
            and callable(getattr(method, "supports_quanted_inputs", None))
            and method.supports_quanted_inputs()
            and getattr(layer, "weight", None) is not None
            and layer.weight.dtype == torch.int8)


def _dense_bf16(t, device, shape):
    # Raw pointers don't carry stride or lazy negation metadata.
    return (isinstance(t, torch.Tensor) and t.shape == shape and t.device == device
            and t.dtype == torch.bfloat16 and t.layout == torch.strided
            and t.is_contiguous() and not t.is_neg())


def _norm_add_params(norm, x, attention, rows, cfg):
    # Attention hooks can replace norm2 or mutate its parameters in place.
    if (type(norm) is not torch.nn.LayerNorm or norm.normalized_shape != (1152,)
            or x.shape[-1:] != (1152,) or x.numel() != rows * 1152):
        return None
    weight, bias, eps = norm.weight, norm.bias, norm.eps
    if (type(eps) is not float
            or not all(_dense_bf16(t, x.device, x.shape) for t in (x, attention))
            or not all(_dense_bf16(t, x.device, (1152,)) for t in (weight, bias))
            or ("hip_quant" in cfg and any(t.data_ptr() % 8 for t in (x, attention, weight, bias)))):
        return None
    return weight, bias, eps


def _linear(layer, x, packed, bias=True):
    bias_value = layer.bias if bias and not layer.skip_bias_add else None
    if packed is None:
        return layer.quant_method.apply(layer, x, bias_value)
    marker = [x, packed, False]
    token = _PREQUANT.set(marker)
    try:
        result = layer.quant_method.apply(layer, x, bias_value, x_and_scale_quanted=packed)
    finally:
        _PREQUANT.reset(token)
    if marker[2]:
        return result
    raise UnusedPrequant("The vision linear did not consume its prequantized input")


class Vision:
    def __init__(self, policy, activation_name):
        self.policy = policy
        self.activation_name = activation_name
        self._forwards = {}

    def _requires_module_call(self, mlp, norm=None):
        # Attention hooks may have swapped in a proxy with opaque children.
        if type(mlp) is not self.mlp_cls or (norm is not None and type(norm) is not torch.nn.LayerNorm):
            return True
        children = (getattr(mlp, "linear_fc1", None), getattr(mlp, "act_fn", None),
                    getattr(mlp, "linear_fc2", None))
        if any(type(child) is not cls for child, cls in zip(children, self.mlp_types)):
            return True
        module = torch.nn.modules.module
        return bool(module._global_forward_hooks or module._global_forward_pre_hooks or any(
            getattr(layer, "_forward_hooks", None) or getattr(layer, "_forward_pre_hooks", None)
            or has_vision_call_override(layer)
            or self._forwards.get(type(layer)) is None
            or getattr(type(layer), "forward", None) is not self._forwards[type(layer)]
            for layer in (mlp, *children, norm) if layer is not None
        ))

    def run_mlp(self, mlp, x, packed=None):
        if not henvs.optional_custom_op_enabled() or self._requires_module_call(mlp):
            if packed is not None:
                # The carrier is the residual, not the normalized MLP input.
                raise UnusedPrequant("Vision MLP requires native module calls")
            return self.original_mlp(mlp, x)
        rows = x.numel() // x.shape[-1]
        fc1, activation, fc2 = mlp.linear_fc1, mlp.act_fn, mlp.linear_fc2
        fc1_supported = _supports_packed(fc1)
        if packed is not None and not fc1_supported:
            raise UnusedPrequant("Vision FC1 no longer accepts packed input")
        supported = (fc1_supported and _supports_packed(fc2)
                     and self.activation_name == "gelu_pytorch_tanh"
                     and not fc1.skip_bias_add and _dense_bf16(fc1.bias, x.device, (4304,))
                     and not fc1.return_bias and not fc2.return_bias)
        if not (eager(x) and supported):
            if packed is not None:
                return fc2(activation(_linear(fc1, x, packed)))
            return self.original_mlp(mlp, x)
        cfg = self.policy.config("gelu", rows)
        if cfg:
            from .vision_kernels import gelu_quant

            bias = fc1.bias
            unbiased = _linear(fc1, x, packed, bias=False)
            if not _dense_bf16(unbiased, x.device, (*x.shape[:-1], 4304)):
                return fc2(activation(unbiased + bias))
            try:
                quant = gelu_quant(unbiased, bias, activation, cfg)
                out = _linear(fc2, unbiased, quant)
            except (BinaryUnavailable, UnusedPrequant):
                return fc2(activation(unbiased + bias))
            self.policy.observe("gelu", rows)
            return out
        if packed is not None:
            return fc2(activation(_linear(fc1, x, packed)))
        return self.original_mlp(mlp, x)

    def install_vision(self, block):
        block_cls, mlp_cls = type(block), type(block.mlp)
        if getattr(block_cls.forward, "_gfx936_vision_installed", False):
            return
        self.original_mlp = mlp_cls.forward
        original_block = block_cls.forward
        # Only bypass the native block or our own residual entry directly
        # over it. A decorator on either side must run exactly once.
        native_block = declared_forward(block_cls)
        fuse_block = (
            native_block is not None
            and original_block is getattr(block_cls, "_vllm_hcu_vision_block_entry", native_block)
            and getattr(block_cls, "_vllm_hcu_original_vision_block_forward", native_block) is native_block
        )
        hooks = self

        @functools.wraps(self.original_mlp)
        def mlp_forward(layer, x):
            if torch.compiler.is_compiling():
                return hooks.original_mlp(layer, x)
            return hooks.run_mlp(layer, x)

        @functools.wraps(original_block)
        def block_forward(layer, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                          max_seqlen, sequence_lengths):
            # Installation inspects only the first block. Check each instance
            # before accessing FC1 and keep dynamic shapes out of eager policy.
            if (torch.compiler.is_compiling() or not henvs.optional_custom_op_enabled()
                    or type(layer) is not block_cls or type(layer.mlp) is not mlp_cls):
                return original_block(layer, x, cu_seqlens, rotary_pos_emb_cos,
                                      rotary_pos_emb_sin, max_seqlen, sequence_lengths)
            m = x.numel() // x.shape[-1]
            cfg = hooks.policy.config("norm_add", m)
            if (not cfg or not eager(x) or not x.is_contiguous()
                    or x.shape[-1] != 1152 or not _supports_packed(getattr(layer.mlp, "linear_fc1", None))):
                return original_block(layer, x, cu_seqlens, rotary_pos_emb_cos,
                                      rotary_pos_emb_sin, max_seqlen, sequence_lengths)
            attention = layer.attn(
                layer.norm1(x), cu_seqlens=cu_seqlens,
                rotary_pos_emb_cos=rotary_pos_emb_cos,
                rotary_pos_emb_sin=rotary_pos_emb_sin,
                max_seqlen=max_seqlen, sequence_lengths=sequence_lengths)
            norm = layer.norm2
            params = None
            if henvs.optional_custom_op_enabled() and not hooks._requires_module_call(layer.mlp, norm):
                params = _norm_add_params(norm, x, attention, m, cfg)
            if params is None:
                residual = x + attention
                return residual + layer.mlp(norm(residual))
            from .vision_kernels import norm_add_quant

            try:
                residual, packed = norm_add_quant(x, attention, *params, cfg)
            except BinaryUnavailable:
                residual = x + attention
                return residual + layer.mlp(norm(residual))
            try:
                output = hooks.run_mlp(layer.mlp, residual, packed)
            except UnusedPrequant:
                return residual + layer.mlp(norm(residual))
            hooks.policy.observe("norm_add", m)
            return residual + output

        self._install_attention(block.attn)
        # A subclass on the first block can declare its own forward. Only
        # the known Core layer types are eligible for direct operator calls.
        self.mlp_types = _mlp_types()
        self._forwards = {cls: declared_forward(cls) for cls in (*self.mlp_types, torch.nn.LayerNorm)}
        # A later proxy can copy either function's metadata. Only the exact
        # GELU entry over the original MLP may be bypassed.
        native = declared_forward(mlp_cls)
        entry = getattr(mlp_cls, "_vllm_hcu_vision_gelu_entry", native)
        before_gelu = getattr(mlp_cls, "_vllm_hcu_original_vision_mlp_forward", native)
        if native is not None and self.original_mlp is entry and before_gelu is native:
            self.mlp_cls = mlp_cls
            self._forwards[mlp_cls] = mlp_forward
        else:
            # Preserve hook-supplied arguments without authorizing norm_add
            # to bypass the custom MLP.
            self.mlp_cls = None
            mlp_forward = passthrough_forward(self.original_mlp)
        if not fuse_block:
            block_forward = passthrough_forward(original_block)
        block_forward._gfx936_vision_installed = True
        mlp_cls.forward = mlp_forward
        block_cls.forward = block_forward

    def _install_attention(self, attention):
        attention_cls = type(attention)
        if getattr(attention, "apply_rotary_emb", None) is not None:
            record_rotary_dispatch(attention_cls)
        # Keep the installed entry point and its markers. A strided-RoPE
        # wrapper gets first choice in either order, and calls the native
        # function it captured when its own guard misses.
        native = declared_forward(attention_cls)
        if getattr(native, "_gfx936_rope_installed", False):
            return
        if not _can_rewrite(native, "forward", attention_cls.__module__):
            return
        tree, lineno = _source(native)
        branches = [n for n in ast.walk(tree) if isinstance(n, ast.If)
                    and any(isinstance(child, ast.Name) and child.id == "qk_reshaped"
                            for statement in n.body for child in ast.walk(statement))]
        if len(branches) != 1:
            raise RuntimeError("The vision QKV layout call site changed")
        block = branches[0]
        assign = ast.parse(
            "_roi_result = _gfx936_vision_rope(self, x, rotary_pos_emb_cos, rotary_pos_emb_sin)"
        ).body[0]
        branch = ast.parse("if _roi_result is None:\n    pass\nelse:\n    q, k, v = _roi_result").body[0]
        branch.body = block.body
        block.body = [assign, branch]
        replacement = _compile(native, tree, lineno, {"_gfx936_vision_rope": self.vision_rope})
        native.__code__ = replacement.__code__
        native._gfx936_rope_installed = True

    def vision_rope(self, layer, packed, cosine, sine):
        # The original block still calls the patched attention class.
        if torch.compiler.is_compiling() or not henvs.optional_custom_op_enabled() or packed.ndim != 3:
            return None
        rows = packed.shape[0] * packed.shape[1]
        cfg = self.policy.config("rope", rows)
        if (not cfg or not eager(packed)
                or not _dense_bf16(packed, packed.device, (*packed.shape[:2], 3 * 16 * 72))
                or not all(_dense_bf16(t, packed.device, (packed.shape[0], 36)) for t in (cosine, sine))
                or not supports_rotary_dispatch(layer)):
            return None
        from .vision_kernels import rope_pack

        try:
            result = rope_pack(packed, cosine, sine, cfg)
        except BinaryUnavailable:
            return None
        self.policy.observe("rope", rows)
        return result


def install(module, model, audit):
    int8 = importlib.import_module("vllm_hcu.model_executor.layers.quantization.int8_runtime")
    vision = importlib.import_module("vllm.model_executor.models.qwen3_vl")
    rope = importlib.import_module("vllm.model_executor.models.qwen2_5_vl")
    activation = importlib.import_module("vllm.model_executor.layers.activation")
    policy = Policy("vision", audit)
    policy.verify((module, int8, vision, rope, activation))
    block = model.visual.blocks[0]
    if (type(block) is not vision.Qwen3_VisionBlock or type(block.mlp) is not vision.Qwen3_VisionMLP
            or type(block.attn) is not rope.Qwen2_5_VisionAttention):
        return
    if not _patch_int8_runtime(int8):
        # Do not pass packed inputs to a customized linear implementation.
        return
    Vision(policy, model.config.vision_config.hidden_act).install_vision(block)
