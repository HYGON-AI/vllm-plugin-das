# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Optional Qwen4Exp sparse main-cache execution; Core keeps the indexer."""

from __future__ import annotations

import inspect
import ast
import hashlib
from importlib import import_module
from types import FunctionType
import textwrap

import torch

from .attention.flash_attn import HcuFlashAttentionImpl

# Core's AMD model and QSA modules import one another. Follow the official
# model loader's entry point before importing the model-owned QSA classes.
import_module("vllm.models.qwen4_exp.amd.model")

from vllm.models.qwen4_exp.amd.qsa import (  # noqa: E402 - Core circular import
    Qwen4ExpQSAFlashAttentionBackend,
    Qwen4ExpQSAFlashAttentionImpl,
    canonicalize_singleton_dim_strides,
)

FP8_DTYPES = ("fp8_e5m2",)
_CORE = import_module("vllm.models.qwen4_exp.amd.qsa")
_CORE_ATTENTION = _CORE.Qwen4ExpQSAAttention
_CORE_INIT = _CORE_ATTENTION.__init__
_CORE_INIT_CODE = _CORE_INIT.__code__
_CORE_INIT_SHA = "c75f0b586190ed741c07ec08b1a8de84b2aced794594d733e325787c8c588fac"


def load_fp8_reader():
    """Resolve both vendor exports before loading/capturing a model."""
    from flash_attn import sparse_gqa_paged_attn_fp8_func
    from flash_attn.flash_attn_interface import flash_attn_cuda

    if not callable(getattr(flash_attn_cuda, "sparse_gqa_paged_attention_fp8", None)):
        raise RuntimeError("QSA FP8 native reader is unavailable")
    inspect.signature(sparse_gqa_paged_attn_fp8_func).bind(
        None,
        None,
        None,
        None,
        None,
        None,
        out=None,
        k_scale=None,
        v_scale=None,
    )
    return sparse_gqa_paged_attn_fp8_func


class Qwen38QSAImpl(Qwen4ExpQSAFlashAttentionImpl):
    def __init__(self, *args, **kwargs):
        bound = inspect.signature(HcuFlashAttentionImpl.__init__).bind(
            self,
            *args,
            **kwargs,
        )
        bound.apply_defaults()
        cache_dtype = bound.arguments["kv_cache_dtype"]
        if cache_dtype not in FP8_DTYPES:
            super().__init__(*args, **kwargs)
            return
        # Initialize the actual dtype. The BF16/Octave model initializer owns
        # its own route; its constructor is never run with substituted config.
        HcuFlashAttentionImpl.__init__(self, *args, **kwargs)
        if self.dcp_world_size != 1:
            raise NotImplementedError("QSA FP8 does not support DCP")
        self.sliding_window = (-1, -1)
        self.sinks = None
        self.supports_quant_query_input = False
        self.octave_fmt = None
        self._fp8_reader = load_fp8_reader()

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if self.kv_cache_dtype not in FP8_DTYPES:
            return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
        from .attention.e5m2_cache import reshape_and_cache_e5m2

        n = slot_mapping.numel()
        if n == 0:
            return
        k, v = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        reshape_and_cache_e5m2(
            key[:n],
            value[:n],
            k,
            v,
            slot_mapping,
            layer._k_scale,
            layer._v_scale,
        )

    def forward_qsa(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        token_to_req,
        output_scale=None,
        output_block_scale=None,
    ):
        if self.kv_cache_dtype not in FP8_DTYPES:
            return super().forward_qsa(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                token_to_req,
                output_scale,
                output_block_scale,
            )
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("QSA does not support output quantization")
        if self.alibi_slopes is not None or self.sinks is not None:
            raise NotImplementedError("QSA does not support ALiBi or sinks")
        if self.sliding_window != (-1, -1):
            raise NotImplementedError("QSA does not support sliding windows")
        output.zero_()
        n = attn_metadata.num_actual_tokens
        if n == 0:
            return output
        if query.dtype != torch.bfloat16:
            raise NotImplementedError("QSA FP8 requires BF16 queries")
        indices = getattr(layer, "topk_indices_buffer", None)
        if indices is None:
            raise RuntimeError("Core QSA owner did not supply selected token indices")
        k, v = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        k = canonicalize_singleton_dim_strides(k).view(torch.float8_e5m2)
        v = canonicalize_singleton_dim_strides(v).view(torch.float8_e5m2)
        self._fp8_reader(
            query[:n],
            k,
            v,
            indices[:n],
            attn_metadata.block_table,
            token_to_req[:n],
            out=output[:n],
            k_scale=layer._k_scale,
            v_scale=layer._v_scale,
        )
        return output


class Qwen38QSABackend(Qwen4ExpQSAFlashAttentionBackend):
    supported_kv_cache_dtypes = [
        *Qwen4ExpQSAFlashAttentionBackend.supported_kv_cache_dtypes,
        *FP8_DTYPES,
    ]

    @staticmethod
    def get_name():
        return "QWEN38_QSA_HCU"

    @staticmethod
    def get_impl_cls():
        return Qwen38QSAImpl


def _attention_constructor():
    source = inspect.getsource(_CORE_INIT)
    if hashlib.sha256(source.encode()).hexdigest() != _CORE_INIT_SHA:
        raise RuntimeError("Qwen4Exp QSA constructor source changed")
    # In this audited constructor, this historical set is used only for the
    # non-BF16 storage admission and raw-BF16 fusion predicates. Codec selection
    # belongs to the actual Impl; the provider's E5M2 Impl has octave_fmt=None.
    tree = ast.parse(textwrap.dedent(source))
    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    references = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id == "_OCTAVE_CACHE_DTYPES"
    ]
    if len(references) != 2 or any(
        not isinstance(parents[node], ast.Compare)
        or not all(isinstance(op, ast.NotIn) for op in parents[node].ops)
        for node in references
    ):
        raise RuntimeError("QSA non-BF16 constructor predicates changed")
    namespace = dict(_CORE_INIT.__globals__)
    namespace.update(
        _QSA_CACHE_DTYPES=(*_CORE._QSA_CACHE_DTYPES, *FP8_DTYPES),
        _OCTAVE_CACHE_DTYPES=(*_CORE._OCTAVE_CACHE_DTYPES, *FP8_DTYPES),
        Qwen4ExpQSAFlashAttentionBackend=Qwen38QSABackend,
        Qwen4ExpQSAFlashAttentionImpl=Qwen38QSAImpl,
    )
    result = FunctionType(
        _CORE_INIT_CODE,
        namespace,
        "__init__",
        _CORE_INIT.__defaults__,
        _CORE_INIT.__closure__,
    )
    result.__kwdefaults__ = _CORE_INIT.__kwdefaults__
    result.__annotations__ = _CORE_INIT.__annotations__
    result.__module__ = __name__
    result.__qualname__ = "Qwen38QSAAttention.__init__"
    return result


class Qwen38QSAAttention(_CORE_ATTENTION):
    __init__ = _attention_constructor()


def validate_attention_binding():
    """Read-only checks of the real constructor, dtype and implementation owners."""
    fn = Qwen38QSAAttention.__init__
    namespace = fn.__globals__
    if (
        _CORE.Qwen4ExpQSAAttention is not _CORE_ATTENTION
        or _CORE_ATTENTION.__init__ is not _CORE_INIT
        or _CORE_INIT.__code__ is not _CORE_INIT_CODE
        or fn.__code__ is not _CORE_INIT_CODE
        or namespace["Qwen4ExpQSAFlashAttentionBackend"] is not Qwen38QSABackend
        or namespace["Qwen4ExpQSAFlashAttentionImpl"] is not Qwen38QSAImpl
        or namespace["_QSA_CACHE_DTYPES"] != (*_CORE._QSA_CACHE_DTYPES, *FP8_DTYPES)
        or namespace["_OCTAVE_CACHE_DTYPES"]
        != (*_CORE._OCTAVE_CACHE_DTYPES, *FP8_DTYPES)
    ):
        raise RuntimeError("QSA constructor binding changed")
