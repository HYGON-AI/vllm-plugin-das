# SPDX-License-Identifier: Apache-2.0
"""A private INT8 MTP projection with the target's BF16 head preserved."""
import copy
import functools
import os

from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

from .low_latency import DecodeLMHeadMethod, DecodeLinearLMHeadMethod
from .low_latency_int8_head import (
    Int8DecodeLMHeadMethod, Int8DecodeLinearLMHeadMethod, prepare_loaded_head,
)


def draft_head_copy(target):
    methods = {
        UnquantizedEmbeddingMethod: Int8DecodeLMHeadMethod,
        DecodeLMHeadMethod: Int8DecodeLMHeadMethod,
        UnquantizedLinearMethod: Int8DecodeLinearLMHeadMethod,
        DecodeLinearLMHeadMethod: Int8DecodeLinearLMHeadMethod,
    }
    if type(target.quant_method) not in methods:
        raise ValueError("Draft INT8 head requires an unquantized target head")
    head = copy.copy(target)
    # Keep the loaded BF16 Parameter shared, but isolate module registration.
    head._parameters = target._parameters.copy()
    head._buffers = target._buffers.copy()
    head._modules = target._modules.copy()
    head._non_persistent_buffers_set = target._non_persistent_buffers_set.copy()
    head.quant_method = methods[type(target.quant_method)]()
    import torch
    if (os.getenv("HCU_QWEN4_GFX936_DRAFT_INT8_HEAD", "0") == "1"
            and target.weight.is_cuda
            and torch.cuda.get_device_properties(target.weight.device).gcnArchName.split(":", 1)[0] == "gfx936"):
        head._hcu_private_gfx936_draft = True
        head._hcu_head_fallback_buckets = bool(
            getattr(target, "_hcu_gfx936_bf16_head_buckets", False))
        head._hcu_head_fallback_native = type(target.quant_method) in (
            UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
    prepare_loaded_head(head)
    head._hcu_draft_int8_head = True
    if os.getenv('HCU_QWEN4_DRAFT_INT4_HEAD', '0') == '1':
        from .low_latency_draft_int4 import configure_private_head
        configure_private_head(head, target)
    if os.getenv('HCU_QWEN4_DRAFT_VOCAB_LIMIT', '0') != '0':
        from .low_latency_draft_vocab import configure_private_head
        configure_private_head(head, target)
    if os.getenv('HCU_QWEN4_DRAFT_CASCADE', '0') != '0':
        from .low_latency_draft_cascade import configure_private_head
        configure_private_head(head, target)
    return head


def install_draft_int8_head():
    if os.getenv("HCU_QWEN4_INT8_LM_HEAD", "0") != "draft":
        return False
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.worker.gpu.spec_decode.eagle import utils
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    config = get_current_vllm_config_or_none()
    import torch
    if torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] == "gfx936":
        from .ct_w4a8 import Qwen4CTW4A8Config
        if (os.getenv("HCU_QWEN4_GFX936_DRAFT_INT8_HEAD", "0") != "1"
                or config is None or type(config.quant_config) is not Qwen4CTW4A8Config
                or config.lora_config is not None
                or config.parallel_config.enable_expert_parallel
                or config.speculative_config is None
                or config.speculative_config.num_speculative_tokens != 3
                or "Qwen4ExpForConditionalGeneration" not in (
                    getattr(config.model_config.hf_config, "architectures", None) or [])):
            return False
    if not isinstance(
        getattr(config, "quant_config", None),
        (SlimQuantConfig, CompressedTensorsConfig),
    ):
        return False
    if any(getattr(config.parallel_config, k) != 1 for k in (
        "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size"
    )):
        return False
    if not hasattr(utils, "share_target_lm_head"):
        return _install_033_draft_head(utils)
    original = utils.share_target_lm_head
    if getattr(original, "_hcu_draft_int8", False):
        return True

    @functools.wraps(original)
    def share(draft_model, target_lm_head, quantization, can_share=True):
        head = original(draft_model, target_lm_head, quantization, can_share)
        if (
            os.getenv("HCU_QWEN4_INT8_LM_HEAD", "0") != "draft"
            or type(draft_model).__name__ != "Qwen4ExpMTP"
            or head is None
            or head is not target_lm_head
            or quantization is not None
        ):
            return head
        private_head = draft_head_copy(head)
        draft_model.lm_head = private_head
        from vllm.logger import init_logger
        init_logger("vllm.hcu_qwen4").info(
            "Enabled private INT8 MTP draft head; target BF16 head remains unchanged"
        )
        return private_head

    share._hcu_draft_int8 = True
    utils.share_target_lm_head = share
    return True


def _install_033_draft_head(utils):
    """Retain private draft quantization around 0.33's native loading path."""
    import sys

    original = utils.load_eagle_model
    if getattr(original, "_hcu_draft_int8", False):
        return True

    @functools.wraps(original)
    def load(target_model, vllm_config):
        draft = original(target_model, vllm_config)
        if (
            os.getenv("HCU_QWEN4_INT8_LM_HEAD", "0") != "draft"
            or type(draft).__name__ != "Qwen4ExpMTP"
            or vllm_config.speculative_config.draft_lm_head_quantization is not None
        ):
            return draft
        language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model") else target_model
        )
        target_head = utils.get_target_lm_head(target_model, language_model)
        if target_head is None or getattr(draft, "lm_head", None) is not target_head:
            return draft
        private_head = draft_head_copy(target_head)
        draft.lm_head = private_head
        # Preserve the native loader's per-layer shared-head wiring as well.
        layers = getattr(draft.model, "layers", ())
        import torch.nn as nn
        items = layers.values() if isinstance(layers, nn.ModuleDict) else layers
        for layer in items:
            shared = getattr(layer, "shared_head", None)
            if shared is not None and getattr(shared, "head", None) is target_head:
                shared.head = private_head
        from vllm.logger import init_logger
        init_logger("vllm.hcu_qwen4").info(
            "Enabled private INT8 MTP draft head through vLLM0.33 loader"
        )
        return draft

    load._hcu_draft_int8 = True
    utils.load_eagle_model = load
    # Speculators may have imported the function before target construction.
    for name in (
        "vllm.v1.worker.gpu.spec_decode.eagle.speculator",
        "vllm.v1.worker.gpu.spec_decode.mtp.speculator",
        "vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator",
    ):
        module = sys.modules.get(name)
        if module is not None and getattr(module, "load_eagle_model", None) is original:
            module.load_eagle_model = load
    return True
