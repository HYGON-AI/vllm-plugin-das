# SPDX-License-Identifier: Apache-2.0
"""K3 SlimQuant mixed projections, preserving checkpoint branch precision."""
from __future__ import annotations

import torch
from torch import nn

from vllm_hcu.platforms.envs import k3_kda_fused_inproj_enabled


def is_mixed_slimquant(config) -> bool:
    return (config is not None
            and config.get_name() == "slimquant_w4a8"
            and getattr(config, "w8a8_include", None) is not None)


class KimiK3MixedKDAProjection(nn.Module):
    """INT8 Q/K/V plus the native replicated-Fa floating gate projection.

    The caller's packed output order and padding are unchanged. Keeping the
    branches separate avoids casting integer checkpoint values into BF16 or
    quantizing the full-rank gate with Q/K/V's scales.
    """

    _hcu_mixed_kda = True

    def __init__(self, input_size, output_sizes, replicated_shard_id, tp_size,
                 *, column_linear, merged_linear, quant_config, prefix, **kwargs):
        super().__init__()
        if replicated_shard_id != 4 or len(output_sizes) not in (6, 7):
            raise ValueError("Mixed K3 KDA requires full-rank Q/K/V/G/Fa/B layout")
        parent = prefix.removesuffix(".in_proj_qkvgfab")
        for name, size in zip(("q_proj", "k_proj", "v_proj"), output_sizes[:3]):
            layer = column_linear(input_size, size, quant_config=quant_config,
                                  prefix=f"{parent}.{name}", **kwargs)
            if layer.weight.dtype != torch.int8 or not hasattr(layer, "weight_scale"):
                raise ValueError(f"Mixed K3 KDA {parent}.{name} must select W8A8")
            self.add_module(name, layer)
        self.fp_gate = merged_linear(
            input_size, output_sizes[3:], replicated_shard_id=1, tp_size=tp_size,
            quant_config=None, prefix=f"{prefix}.fp_gate", **kwargs)
        # Lazily-built merged Q/K/V GEMM operands for
        # VLLM_HCU_K3_KDA_FUSED_INPROJ (None = stock composition).
        self._hcu_fused_qkv = None

    @property
    def weight(self):
        # Upstream zeros only the final padding rows through this property.
        return self.fp_gate.weight

    def forward(self, x):
        if (
            k3_kda_fused_inproj_enabled()
            and all(getattr(getattr(self, name), "bias", None) is None
                    for name in ("q_proj", "k_proj", "v_proj"))
        ):
            packed = self._forward_fused_inproj(x)
            if packed is not None:
                return packed, None
        values = [getattr(self, name)(x)[0]
                  for name in ("q_proj", "k_proj", "v_proj", "fp_gate")]
        return torch.cat(values, dim=-1), None

    def _merge_qkv_weights(self):
        """Concatenate the rank-local Q/K/V int8 operands (pure tensor op)."""

        q, k, v = (getattr(self, name) for name in ("q_proj", "k_proj", "v_proj"))
        weight = torch.cat((q.weight, k.weight, v.weight), dim=0).contiguous()
        scale = torch.cat(
            (q.weight_scale, k.weight_scale, v.weight_scale), dim=0
        ).contiguous()
        self._hcu_fused_qkv = (weight, scale)

    @staticmethod
    def _fused_operands_ready(q, k, v) -> bool:
        """True when the three W8A8 operands share one CUDA device.

        The merged GEMM consumes one rank-local operand trio; a weight
        placement that moves any branch off the compute device (e.g. an
        offload path) makes the concatenation either fail or silently
        produce a non-device result, so those layouts fall back to the
        stock per-branch composition instead of crashing the forward.
        """

        devices = []
        for layer in (q, k, v):
            for tensor in (layer.weight, layer.weight_scale):
                devices.append(tensor.device)
        return all(
            device.type == "cuda" and device == devices[0]
            for device in devices
        )

    def _forward_fused_inproj(self, x):
        """One activation quant + one QKV GEMM instead of three of each.

        Stock forward quantizes the identical ``x`` once per int8 branch
        and issues three hipBLASLt W8A8 GEMMs on the same input; here the
        rank-local Q/K/V operands are concatenated once (weights move at
        first eager forward, never per step) and the merged GEMM consumes
        a single shared activation quantization. Output packing order is
        unchanged: ``[Q | K | V | G | Fa | B(, pad)]``.

        Returns None (caller falls back to the stock composition) when the
        merged operands were not built yet during a graph capture: the
        cache is a durable Python-side tensor pair, and building it inside
        a capture would place that long-lived storage in the capture's
        private memory pool, where it is not meant to survive across
        replays. Allocation itself is legal during capture; it is the
        lifetime/placement that disqualifies this cache. The stock path
        bakes into that fallback capture; replays never re-enter
        ``forward``, so no path switch can happen mid-graph.

        Quantize-once coupling: ``apply_int8_linear`` only consumes the
        supplied ``x_and_scale_quanted`` tuple when its fused-input gate
        is on (``VLLM_HCU_USE_CUSTOM_OPS`` plus one of
        ``VLLM_HCU_USE_FUSED_SILU_MUL_QUANT`` /
        ``VLLM_HCU_USE_FUSED_RMS_QUANT``, all default on). Under that
        gate the explicit ``per_token_quant_int8`` above is the only
        activation quantization (the duplicate branch quant kernels are
        gone); if an operator turns the gate off, the helper quantizes
        internally again -- results stay correct, this path just loses
        the quant-launch saving.
        """
        q, k, v = (getattr(self, name) for name in ("q_proj", "k_proj", "v_proj"))
        fused = self._hcu_fused_qkv
        if fused is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            if not self._fused_operands_ready(q, k, v):
                return None
            self._merge_qkv_weights()
            fused = self._hcu_fused_qkv
        from vllm_hcu.model_executor.layers.quantization.int8_runtime import (
            apply_int8_linear,
        )
        from lightop.quant import per_token_quant_int8

        weight, scale = fused
        x_q, x_s = per_token_quant_int8(x)
        qkv = apply_int8_linear(
            x,
            weight,
            scale,
            getattr(getattr(self, "q_proj", None), "params_dtype", torch.bfloat16),
            x_and_scale_quanted=(x_q, x_s),
        )
        gate = self.fp_gate(x)[0]
        return torch.cat((qkv, gate), dim=-1)

    def load_branch(self, branch, suffix, tensor):
        # Operands moved: rebuild lazily on the next eager forward. This
        # invalidation covers loads that happen BEFORE a graph bakes the
        # fused path; replays never re-enter forward, so a post-capture
        # weight reload is only observed after a graph recapture. The
        # deployment loads base weights once, before capture.
        self._hcu_fused_qkv = None
        if branch in ("q_proj", "k_proj", "v_proj"):
            if suffix not in ("weight", "weight_scale"):
                raise ValueError(f"Unsupported K3 W8A8 parameter {branch}.{suffix}")
            if suffix == "weight" and tensor.dtype != torch.int8:
                raise TypeError(f"{branch}.weight must be INT8")
            if suffix == "weight_scale" and tensor.dtype != torch.float32:
                raise TypeError(f"{branch}.weight_scale must be FP32")
            param = getattr(getattr(self, branch), suffix)
            param.weight_loader(param, tensor)
            return f"{branch}.{suffix}"
        if suffix != "weight" or not tensor.is_floating_point():
            raise ValueError(f"K3 floating gate requires {branch}.weight")
        shard = {"g_proj": 0, "f_a_proj": 1, "b_proj": 2}[branch]
        param = self.fp_gate.weight
        param.weight_loader(param, tensor, shard)
        return "fp_gate.weight"
