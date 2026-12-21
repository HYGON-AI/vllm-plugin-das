# SPDX-License-Identifier: Apache-2.0
"""Publish Qwen4 support through the adapter's existing plugin lifecycle."""

from __future__ import annotations

import os
from threading import RLock

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec
from packaging.version import Version

_lock = RLock()
_active = False
_compose = None


def check_health():
    if not _active:
        raise RuntimeError("Qwen4 plugin has not activated")
    from transformers import CONFIG_MAPPING
    from vllm.parser.parser_manager import ParserManager
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    from .config import Qwen4MoeConfig
    from .ct_w4a8 import NAME, Qwen4CTW4A8Config
    from vllm.model_executor.layers.quantization import get_quantization_config

    if (
        get_quantization_config(NAME) is not Qwen4CTW4A8Config
        or
        CONFIG_MAPPING["qwen4_moe"] is not Qwen4MoeConfig
        or RENDERER_REGISTRY.renderers["qwen4"]
        != ("hcu_vllm_das.qwen4.renderer", "Qwen4Renderer")
        or TokenizerRegistry.tokenizers["qwen4"]
        != ("vllm.tokenizers.hf", "CachedHfTokenizer")
        or ParserManager._compose_parser.__func__ is not _compose
    ):
        raise ExtensionCommitError("Qwen4 plugin registration ownership changed")


def activate(context):
    global _active, _compose
    if Version(context.vllm_version).release[:2] not in ((0, 33), (0, 35)):
        raise RuntimeError("Qwen4 plugin requires the vLLM 0.33 or 0.35 release line")
    # Qwen4 runtime defaults live with the plugin, with explicit user overrides
    # retaining precedence. These process defaults apply when it is activated.
    _ll = os.environ.get("HCU_QWEN4_CT_DEEPEP_LL") == "1"
    # HT is a DP2+EP fast path and must be explicitly requested.  Without
    # this, a single-card IFB (DP1) would inherit DP2-only HT defaults and
    # hit their topology assertions during model init.
    _ht = os.environ.get("HCU_QWEN4_CT_DEEPEP_HT") == "1"
    for name, value in {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_ROCM_MOE_PADDING": "0",
        "VLLM_DISABLE_SHARED_EXPERTS_STREAM": "1",
        "HIP_GRAPH_ACCUMULATE_DISPATCH": "0",
        # Qwen4 W4A8 gfx936 HT prefill best-performance defaults (validated on
        # 2026-12-18 central 4/8/16/32; explicit user env still takes priority).
        "DAS_QWEN4_HT_GDN_WIDE": "1",
        "DAS_QWEN4_HT_STATE_READ": "1",
        "DAS_QWEN4_HT_TAIL_ONCE": "1",
        "DAS_QWEN4_HT_GROUP_GLU": "1",
        "DAS_QWEN4_HT_FRONT_JOIN": "1",
        "DAS_QWEN4_HT_STEP_FILL": "1",
        "DAS_QWEN4_HT_RECV_FUSE": "1",
        "DAS_QWEN4_HT_SUM_EXACT": "1",
        "DAS_QWEN4_HT_TRANSPORT": "1",
        "DAS_QWEN4_HT_WIRE_I8": "1",
        "DAS_QWEN4_HT_LOCAL_ROUTES": "1",
        "DAS_QWEN4_HT_LOCAL_SUBMIT": "1",
        "DAS_QWEN4_HT_SPARSE_RESUME": "1",
        "DAS_QWEN4_HT_PRIVATE_TAIL": "1",
        "HCU_QWEN4_INT8_LM_HEAD": "draft",
        "HCU_QWEN4_GFX936_INT8_DENSE_NATIVE_EPILOGUE": "1",
        "HCU_QWEN4_GFX936_INT8_DENSE": "1",
        "HCU_QWEN4_GFX936_QSA_INDEXER_BUCKET": "512",
        "HCU_QWEN4_QSA_DETERMINISTIC": "1",
        "HCU_QWEN4_GFX936_QSA_PROFILE": "bf16",
        "HCU_QWEN4_GFX936_BF16_HEAD_BUCKETS": "1",
        "HCU_QWEN4_GFX936_DRAFT_INT8_HEAD": "1",
        "HCU_QWEN4_GFX936_QSA_PREFILL_CONST_SPLIT": "1",
        "HCU_QWEN4_GFX936_QSA_PREFILL_SINGLE_SPLIT": "1",
        "HCU_QWEN4_GFX936_QSA_PREFILL_BOUNDS": "1",
        "HCU_QWEN4_033_QSA_METADATA_UPDATE": "1",
        "HCU_QWEN4_GFX936_SHARED_SILU": "1",
        "HCU_QWEN4_QSA_COMPACT_SCAN": "1",
        "HCU_QWEN4_GFX936_QSA_MQA_PREFILL_N128": "1",
        "HCU_QWEN4_GFX936_QSA_FLASH_ATTN": "1",
        "HCU_QWEN4_GFX936_GDN_OUTPUT": "1",
        "HCU_QWEN4_GFX936_SHARED_SILU_EXACT_GRID": "1",
        "HCU_QWEN4_LONG_COMPLETION_IDS": "1",
    }.items():
        if name.startswith("DAS_QWEN4_HT_") and (_ll or not _ht):
            continue
        os.environ.setdefault(name, value)
    if not _ll:
        os.environ.setdefault("HCU_QWEN4_GFX936_HC_PREFILL", "1")
    if Version(context.vllm_version).release[:2] == (0, 33):
        # Keep the established single-request fused decode path. The plugin
        # attention wrapper owns its graph boundary and output-buffer ABI.
        os.environ.setdefault("VLLM_GDN_DECODE_KERNEL", "cuda")
    from .compile_policy import register_compile_policy
    register_compile_policy()
    with _lock:
        if _active:
            check_health()
            return

        from transformers import AutoConfig
        from vllm.model_executor.models import ModelRegistry
        from vllm.parser.parser_manager import ParserManager
        from vllm.reasoning import ReasoningParserManager
        from vllm.renderers.registry import RENDERER_REGISTRY
        from vllm.tokenizers.registry import TokenizerRegistry
        from vllm.tool_parsers import ToolParserManager

        from .config import Qwen4MoeConfig

        original = ParserManager._compose_parser.__func__

        def compose(
            cls, tool_parser_name, reasoning_parser_name, enable_auto_tools,
            model_name, is_harmony, tool_strict_level, tokenizer,
        ):
            composed = original(
                cls, tool_parser_name, reasoning_parser_name, enable_auto_tools,
                model_name, is_harmony, tool_strict_level, tokenizer,
            )
            if (
                not is_harmony and composed is not None
                and reasoning_parser_name == tool_parser_name == "qwen4"
            ):
                from .parser import Qwen4Parser

                return type("Qwen4ServingParser", (Qwen4Parser,), {
                    "reasoning_parser_cls": composed.reasoning_parser_cls,
                    "tool_parser_cls": composed.tool_parser_cls,
                    "tool_strict_level": composed.tool_strict_level,
                })
            return composed

        try:
            AutoConfig.register("qwen4_moe", Qwen4MoeConfig)
            TokenizerRegistry.register("qwen4", "vllm.tokenizers.hf", "CachedHfTokenizer")
            RENDERER_REGISTRY.register(
                "qwen4", "hcu_vllm_das.qwen4.renderer", "Qwen4Renderer",
            )
            ReasoningParserManager.register_lazy_module(
                "qwen4", "hcu_vllm_das.qwen4.reasoning", "Qwen4ReasoningParser",
            )
            ToolParserManager.register_lazy_module(
                "qwen4", "hcu_vllm_das.qwen4.tools", "Qwen4ToolParser",
            )
            # This vLLM version exposes no public unified-parser registry.
            # Limit the composition override to the Qwen4 pair; all other
            # combinations continue through the original implementation.
            _compose = compose
            ParserManager._compose_parser = classmethod(compose)
            for architecture in (
                "Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration", "Qwen4ExpMTP",
            ):
                ModelRegistry.register_model(
                    architecture, f"hcu_vllm_das.qwen4.model:{architecture}",
                )
            from vllm.model_executor.layers.quantization import register_quantization_config
            from .ct_w4a8 import NAME, Qwen4CTW4A8Config

            register_quantization_config(NAME)(Qwen4CTW4A8Config)
            from ..qwen4_dmtp import install_qwen4_dmtp
            install_qwen4_dmtp()
            _active = True
            check_health()
            from .ht_worker_defaults import install_worker_defaults
            install_worker_defaults()
        except Exception as error:
            raise ExtensionCommitError(
                "Qwen4 registration failed; restart with a fresh process"
            ) from error


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-qwen4", api_version=1, priority=70,
        capabilities=frozenset({"qwen4-model-adaptation"}),
        activate=activate, check_health=check_health,
    )
