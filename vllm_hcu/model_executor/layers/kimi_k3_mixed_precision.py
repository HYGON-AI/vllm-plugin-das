# SPDX-License-Identifier: Apache-2.0
"""K3 SlimQuant mixed projections, preserving checkpoint branch precision."""
from __future__ import annotations

import logging

import torch
from torch import nn

from vllm_hcu.platforms.envs import (
    k3_kda_fused_inproj_enabled,
    k3_kda_pack_view_enabled,
)

# The "vllm." prefix keeps the engagement lines visible in a serve log:
# vLLM's dictConfig only attaches its handler to the vllm logger, so a plain
# logging.getLogger(__name__) record is silently dropped.
_logger = logging.getLogger("vllm.hcu.k3_inproj")
_ENGAGED_LOGGED: set[str] = set()


def _log_engaged_once(key: str, message: str) -> None:
    """One bounded INFO the first time an optimization really engages.

    Skipped while a compiler traces this forward: ``Logger.info`` is a graph
    break, and the engagement is reported by the eager path instead (the
    merged operands are built once, outside any capture/compile).
    """

    if _is_compiling() or key in _ENGAGED_LOGGED:
        return
    _ENGAGED_LOGGED.add(key)
    _logger.info(message)


def _is_compiling() -> bool:
    """True when a compiler is tracing this forward (keep real tensors)."""

    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    return bool(is_compiling()) if callable(is_compiling) else False


def is_mixed_slimquant(config) -> bool:
    return (config is not None
            and config.get_name() == "slimquant_w4a8"
            and getattr(config, "w8a8_include", None) is not None)


class _PackedQKVGateSplit:
    """View-only stand-in for the packed ``[Q|K|V|G|Fa|B]`` projection output.

    ``KimiK3DeltaAttention.forward`` calls ``.split(split_sizes, dim=-1)`` on
    the projection output and keeps the first four slices, so returning the
    two contiguous producers and building those slices on demand removes the
    full-width cat copy that the capture probe attributed to this module
    (M x 12448 bf16 per KDA layer per step). Any other tensor-like access
    materializes the stock cat through ``__getattr__``/``__torch_function__``,
    so a consumer outside that split pattern still gets identical values.
    """

    __slots__ = ("_qkv", "_gate", "_packed")

    def __init__(self, qkv: torch.Tensor, gate: torch.Tensor) -> None:
        self._qkv = qkv
        self._gate = gate
        self._packed: torch.Tensor | None = None

    def _materialize(self) -> torch.Tensor:
        packed = self._packed
        if packed is None:
            packed = torch.cat((self._qkv, self._gate), dim=-1)
            self._packed = packed
        return packed

    def split(self, split_sizes, dim=-1):
        """Split into the same widths the packed tensor would expose (views)."""

        qkv_width = self._qkv.shape[-1]
        gate_width = self._gate.shape[-1]
        widths = [int(size) for size in split_sizes]
        if dim not in (-1, self._qkv.dim() - 1):
            return self._materialize().split(split_sizes, dim)
        if sum(widths) > qkv_width + gate_width:
            # in_proj padding is the trailing split size; it is zero-filled
            # weight rows and the layer only reads projected[:4].
            widths = widths[:-1]
            if sum(widths) != qkv_width + gate_width:
                return self._materialize().split(split_sizes, dim)
        parts: list[torch.Tensor] = []
        offset = 0
        for size in widths:
            if offset < qkv_width:
                if offset + size > qkv_width:
                    return self._materialize().split(split_sizes, dim)
                parts.append(self._qkv.narrow(-1, offset, size))
                offset += size
                continue
            gate_offset = offset - qkv_width
            if gate_offset + size > gate_width:
                return self._materialize().split(split_sizes, dim)
            parts.append(self._gate.narrow(-1, gate_offset, size))
            offset += size
        return parts

    def __getitem__(self, index):
        return self._materialize()[index]

    def __getattr__(self, name: str):
        return getattr(self._materialize(), name)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        def _materialize(value):
            if isinstance(value, cls):
                return value._materialize()
            if isinstance(value, (tuple, list)):
                return type(value)(_materialize(item) for item in value)
            if isinstance(value, dict):
                return {key: _materialize(item) for key, item in value.items()}
            return value

        return func(*_materialize(args), **_materialize(kwargs or {}))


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

    def forward(self, x, x_and_scale_quanted=None):
        if (
            k3_kda_fused_inproj_enabled()
            and all(getattr(getattr(self, name), "bias", None) is None
                    for name in ("q_proj", "k_proj", "v_proj"))
        ):
            fused = (self._forward_fused_inproj(x) if x_and_scale_quanted is None else
                     self._forward_fused_inproj(x, x_and_scale_quanted))
            if fused is not None:
                qkv, gate = fused
                if k3_kda_pack_view_enabled() and not _is_compiling():
                    _log_engaged_once(
                        "inproj_pack_view",
                        "HCU K3 KDA in_proj pack-view engaged: the packed "
                        "QKV+gate cat is served by views instead of a "
                        "full-width copy",
                    )
                    return _PackedQKVGateSplit(qkv, gate), None
                return torch.cat((qkv, gate), dim=-1), None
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
        # Keep the loader-facing Parameters, including their weight_loader
        # attributes, but let each branch own a view of the merged storage.
        # Keeping the old allocations as well doubles the persistent QKV
        # weights (about 4.25 GiB per GPU for K3.1 TP4's 69 KDA layers).
        # The branch fallback reads exactly the same rows; a pre-capture
        # load_branch still writes through the original Parameter object.
        with torch.no_grad():
            for name, merged in (("weight", weight), ("weight_scale", scale)):
                offset = 0
                for branch in (q, k, v):
                    parameter = getattr(branch, name)
                    rows = parameter.shape[0]
                    parameter.data = merged.narrow(0, offset, rows)
                    offset += rows
        self._hcu_fused_qkv = (weight, scale)
        # Armed == the fused in_proj really engaged for this layer: the merge
        # only runs on the eager first forward, never inside a capture, so
        # this line is also the compile-safe evidence for the fused path.
        _log_engaged_once(
            "fused_inproj",
            "HCU K3 fused KDA in_proj engaged: merged rank-local Q/K/V int8 "
            "operands built once, one shared QKV W8A8 GEMM (single activation "
            "quant) per forward instead of three branch GEMMs",
        )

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

    def _forward_fused_inproj(self, x, x_and_scale_quanted=None):
        """One activation quant + one QKV GEMM instead of three of each.

        Stock forward quantizes the identical ``x`` once per int8 branch
        and issues three hipBLASLt W8A8 GEMMs on the same input; here the
        rank-local Q/K/V operands are concatenated once (weights move at
        first eager forward, never per step) and the merged GEMM consumes
        a single shared activation quantization. Returns the two contiguous
        producers ``(qkv, gate)`` whose concatenation is the caller's
        ``[Q | K | V | G | Fa | B(, pad)]`` packing order; the caller packs
        them with views or with the stock cat.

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
            if not self._fused_operands_ready(q, k, v):
                return None
            if torch.cuda.is_current_stream_capturing():
                return None
            self._merge_qkv_weights()
            fused = self._hcu_fused_qkv
        from vllm_hcu.model_executor.layers.quantization.int8_runtime import (
            apply_int8_linear,
        )
        weight, scale = fused
        if x_and_scale_quanted is None:
            from lightop.quant import per_token_quant_int8
            x_and_scale_quanted = per_token_quant_int8(x)
        qkv = apply_int8_linear(
            x,
            weight,
            scale,
            getattr(getattr(self, "q_proj", None), "params_dtype", torch.bfloat16),
            x_and_scale_quanted=x_and_scale_quanted,
        )
        gate = self.fp_gate(x)[0]
        return qkv, gate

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
