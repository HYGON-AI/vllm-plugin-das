# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind gfx946 kernels to this worker's loaded model, before graph capture.

No import interception, class replacement, or global change to quantization.
Only eager Python dispatch + HIP graphs are supported by this experiment.
"""

import logging
import os
from collections import Counter
from functools import lru_cache

import torch
from vllm import envs as vllm_envs

from vllm_hcu.platforms import envs

from .tiles import DRAFT_ROWS, HEAD, Q4_ROWS

logger = logging.getLogger("vllm.hcu.shaobo_qwen35")


@lru_cache(maxsize=128)
def _hit(key):
    logger.info("shaobo-dispatch %s", key)


def _eligible(config):
    m = getattr(config, "model_config", None)
    text = getattr(m, "hf_text_config", None)
    spec = getattr(config, "speculative_config", None)
    parallel = getattr(config, "parallel_config", None)
    return (
        not vllm_envs.VLLM_BATCH_INVARIANT
        and getattr(text, "model_type", None) == "qwen3_5_text"
        and getattr(text, "hidden_size", None) == 5120
        and getattr(text, "num_hidden_layers", None) == 64
        and getattr(text, "num_attention_heads", None) == 24
        and getattr(text, "vocab_size", None) == 248320
        and m.dtype == torch.bfloat16
        and m.quantization == "compressed-tensors"
        and getattr(config, "lora_config", None) is None
        and all(
            getattr(parallel, k, 1) == 1
            for k in (
                "tensor_parallel_size",
                "data_parallel_size",
                "pipeline_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
        )
        and getattr(spec, "method", None) == "mtp"
        and spec.num_speculative_tokens == 3
        and getattr(getattr(config, "compilation_config", None), "mode", None) == 0
    )


def _head(processor, stock):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    from .head import run

    def apply(lm_head, hidden_states, embedding_bias):
        x = hidden_states
        if (
            x.ndim == 2
            and x.shape[0] in HEAD
            and x.shape[1] == 5120
            and x.is_cuda
            and processor.head_dtype in (None, x.dtype)
            and x.is_contiguous()
            and lm_head.tp_size == 1
            and embedding_bias is None
            and isinstance(
                lm_head.quant_method,
                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
            )
        ):
            w = lm_head.weight
            if (
                w.shape == (248320, 5120)
                and w.is_contiguous()
                and w.device == x.device
                and w.dtype == x.dtype == torch.bfloat16
            ):
                _hit(f"small-head {x.shape[0]}")
                return run(x, w, HEAD[x.shape[0]])
        return stock(lm_head, hidden_states, embedding_bias)

    return apply


def _draft(spec, stock):
    from .head import argmax

    def sample(hidden_states):
        if spec.use_local_argmax_reduction or hidden_states.shape[0] not in DRAFT_ROWS:
            return stock(hidden_states)
        logits = spec.model.compute_logits(hidden_states)
        if (
            logits.ndim == 2
            and logits.size(0) == hidden_states.shape[0]
            and logits.size(1) == 248320
            and logits.is_cuda
            and logits.is_contiguous()
            and logits.dtype == torch.bfloat16
        ):
            _hit(f"draft-argmax {logits.size(0)}")
            return argmax(logits, 4096, 4)
        return logits.argmax(dim=-1)

    return sample


def _quant(stock):
    from .quant import quant_pair

    def forward(x, scale=None, scale_ub=None, *args, **kwargs):
        if (
            scale is None
            and scale_ub is None
            and not args
            and not kwargs
            and x.ndim == 2
            and x.size(0) in Q4_ROWS
        ):
            result = quant_pair(x)
            if result is not None:
                _hit(f"quant {x.size(0)}x{x.size(1)}")
                return result
        return stock(x, scale, scale_ub, *args, **kwargs)

    return forward


def _channel(layer):
    scheme = getattr(layer, "scheme", None)
    kernel = getattr(scheme, "fp8_linear", None)
    if type(kernel).__name__ != "ChannelWiseTorchFP8ScaledMMLinearKernel":
        return None
    from compressed_tensors.quantization import QuantizationStrategy

    quant = kernel.quant_fp8
    weight = getattr(layer, "weight", None)
    scale = getattr(layer, "weight_scale", None)
    if not (
        getattr(scheme, "strategy", None) == QuantizationStrategy.CHANNEL
        and quant.use_per_token_if_dynamic
        and not quant.static
        and not quant.num_token_padding
        and kernel.fp8_dtype == torch.float8_e4m3fn
        and isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.dtype == torch.float8_e4m3fn
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and scale.shape == (weight.shape[1], 1)
        and getattr(layer, "input_scale", None) is None
        and getattr(kernel.apply_scaled_mm, "_hcu_fp8_target_triton_wrapper", False)
    ):
        return None
    return kernel


def _channel_target(model, num_layers):
    """Validate the text decoder before considering any draft or shared modules."""
    text = getattr(model, "language_model", model)
    layers = getattr(getattr(text, "model", None), "layers", None)
    if layers is None or len(layers) != num_layers:
        return False

    def matches(block, *names):
        return all(_channel(getattr(block, name, None)) is not None for name in names)

    for layer in layers:
        if not matches(getattr(layer, "mlp", None), "gate_up_proj", "down_proj"):
            return False
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            if not matches(attn, "qkv_proj", "o_proj"):
                return False
        elif not matches(
            getattr(layer, "linear_attn", None), "in_proj_qkvz", "out_proj"
        ):
            return False
    return True


def _attention(layer, stock):
    from .quant import gate

    # Capture the validated object before its per-instance GEMM is installed.
    kernel = _channel(layer.o_proj)

    def forward(positions, hidden_states):
        # Use the stock attention and projection for all unmeasured buckets.
        if hidden_states.shape[0] not in Q4_ROWS:
            return stock(positions, hidden_states)
        qkv, _ = layer.qkv_proj(hidden_states)
        q, k, v, g = layer._project_qkv_gate(qkv, positions)
        x = layer.attn(q, k, v)
        out = layer.o_proj
        if (
            kernel is not None
            and kernel is out.scheme.fp8_linear
            and g is not None
            and out.bias is None
            and out.tp_size == 1
        ):
            w, sw, s, ub = kernel._get_layer_params(out)
            if (
                s is None
                and ub is None
                and kernel.config.out_dtype in (None, torch.bfloat16)
                and w.shape == (6144, 5120)
                and sw.shape == (5120, 1)
                and w.dtype == torch.float8_e4m3fn
                and sw.dtype == torch.float32
            ):
                packed = gate(x, qkv, True)
                if packed is not None:
                    _hit(f"gate-quant {x.size(0)}")
                    fp, scale = packed
                    return kernel.apply_scaled_mm(
                        A=fp,
                        B=w,
                        As=scale,
                        Bs=sw,
                        out_dtype=x.dtype,
                        bias=None,
                        output_shape=[x.size(0), 5120],
                    )
        if g is not None:
            x = x * torch.sigmoid(g)
        return out(x)[0]

    return forward


def bind_runner(runner):
    """Only the plugin's V2 worker opts in. Class methods remain untouched."""
    if (
        not envs.optional_custom_op_enabled()
        or getattr(runner, "_shaobo_bound", False)
        or type(runner).__name__ != "HcuGPUModelRunnerV2"
        or not _eligible(runner.vllm_config)
        or not torch.cuda.get_device_properties(runner.device).gcnArchName.startswith(
            "gfx946"
        )
    ):
        return
    text = runner.vllm_config.model_config.hf_text_config
    if not _channel_target(runner.model, text.num_hidden_layers):
        logger.info("Skipping Shaobo bindings: target projections require channel FP8")
        return

    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

    from .gdn import packed_forward, q4_impl

    bind_gemm = envs.custom_quantization_gemm_enabled()
    # The fused gate also bypasses the worker's LightOp quantization dispatch.
    compilation = runner.vllm_config.compilation_config
    bind_quant = (
        bind_gemm
        and compilation.is_custom_op_enabled("quant_fp8")
        and not envs.VLLM_HCU_USE_LIGHTOP_PER_TOKEN_QUANT_FP8
    )
    if bind_gemm:
        from .gemm import scaled_mm_impl

    models = (runner.model, runner.get_draft_model())
    modules = list(
        dict.fromkeys(layer for m in models if m is not None for layer in m.modules())
    )
    # Build the plan first. Shared main/draft layers must be bound only once.
    # An explicit backend owns both packed input handling and state updates.
    bind_gdn = "VLLM_HCU_GDN_DECODE_BACKEND" not in os.environ
    plan = []
    seen = set()
    for layer in modules:
        kernel = _channel(layer) if bind_gemm else None
        if kernel is not None and id(kernel) not in seen:
            seen.add(id(kernel))
            plan.append(
                (
                    kernel,
                    "apply_scaled_mm",
                    scaled_mm_impl(kernel.apply_scaled_mm, _hit),
                )
            )
            if bind_quant and id(kernel.quant_fp8) not in seen:
                seen.add(id(kernel.quant_fp8))
                plan.append(
                    (kernel.quant_fp8, "forward", _quant(kernel.quant_fp8.forward))
                )
        if isinstance(layer, LogitsProcessor):
            plan.append((layer, "_apply_head", _head(layer, layer._apply_head)))
        elif (
            bind_gdn
            and isinstance(layer, QwenGatedDeltaNetAttention)
            and not layer.gqa_interleaved_layout
        ):
            plan.append(
                (layer, "_forward_core", q4_impl(layer, layer._forward_core, _hit))
            )
            plan.append(
                (layer, "_forward_method", packed_forward(layer, layer._forward_method))
            )
        elif (
            bind_quant
            and isinstance(layer, Qwen3NextAttention)
            and layer.attn_output_gate
            and layer.num_heads == 24
            and layer.head_dim == 256
            and _channel(layer.o_proj) is not None
        ):
            plan.append((layer, "forward", _attention(layer, layer.forward)))
    draft = runner.speculator
    if hasattr(draft, "_greedy_sample_draft") and not draft.use_local_argmax_reduction:
        plan.append(
            (draft, "_greedy_sample_draft", _draft(draft, draft._greedy_sample_draft))
        )
    for obj, name, impl in plan:
        setattr(obj, name, impl)
    runner._shaobo_bound = True
    logger.info(
        "Shaobo Qwen3.5 plugin bindings %s", dict(Counter(name for _, name, _ in plan))
    )
