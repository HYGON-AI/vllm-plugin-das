# SPDX-License-Identifier: Apache-2.0
"""Register Tencent's Qwen4 drafter under vLLM's parallel DFlash protocol."""

import sys
from functools import wraps

ARCH = "Qwen4DSpine2DraftModel"


def is_dspine2(spec):
    draft = getattr(getattr(spec, "draft_model_config", None), "hf_config", None)
    return any(
        a in (ARCH, "DFlash" + ARCH) for a in getattr(draft, "architectures", ()) or ()
    )


def validate(config, *, configuring=False):
    import torch

    from .model import QSA_LAYERS, TAPS

    spec = config.speculative_config
    draft = spec.draft_model_config.hf_config
    params = getattr(draft, "dspine2_config", None) or {}
    if (
        spec.method != "dflash"
        or spec.num_speculative_tokens != 7
        or params.get("version") != 2
        or params.get("k_sel") != 2048
        or params.get("w_loc") != 512
        or params.get("pass1_topk_cand") != 1024
        or params.get("gdn_modes")
        != ["none", "none", "readonly", "inblock_wy", "inblock_wy"]
        or params.get("block_size") != 8
        or params.get("num_proposals") != 7
        or params.get("qsa_target_layers") != list(QSA_LAYERS)
        or params.get("target_layer_ids") != [i - 1 for i in TAPS]
        or params.get("gdn_layer_map") != [None, None, 34, 34, 38]
    ):
        raise ValueError(
            "Qwen4 DSpine2 b8 requires method=dflash and num_speculative_tokens=7"
        )
    parallel = config.parallel_config
    cache = config.cache_config
    text = config.model_config.hf_text_config
    if (
        text.model_type not in ("qwen4_exp_text", "qwen4_moe_text")
        or text.hidden_size != 2048
        or text.vocab_size != 248320
        or text.num_hidden_layers != 40
        or text.indexer_budget != 2048
        or text.num_key_value_heads != 2
        or text.linear_num_value_heads != 32
    ):
        raise ValueError("DSpine2 b8 requires the Qwen4-35B-A3B target")
    if not (
        config.use_v2_model_runner
        and config.model_config.dtype == torch.bfloat16
        and parallel.tensor_parallel_size
        == parallel.pipeline_parallel_size
        == parallel.prefill_context_parallel_size
        == parallel.decode_context_parallel_size
        == 1
        and not parallel.enable_dbo
        and cache.cache_dtype in ("auto", "bfloat16", "fp8_e5m2")
        and (
            not config.kv_transfer_config
            or config.kv_transfer_config.kv_connector
            in ("MooncakeConnector", "DecodeBenchConnector")
        )
        and (
            not getattr(cache, "use_replayssm", False)
            or (configuring and not config.kv_transfer_config)
        )
        and not config.watermark_config
        and not spec.enable_adaptive_verification
        and spec.draft_sample_method == "greedy"
    ):
        raise ValueError(
            "Qwen4 DSpine2 requires V2, BF16 activations, BF16/E5M2 KV, TP=PP=PCP=DCP=1, "
            "greedy drafting, local or Mooncake/DecodeBench, no DBO, watermarking, remote ReplaySSM "
            "or adaptive verification"
        )


def install():
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.v1.worker.gpu import spec_decode

    from . import prefix

    original = spec_decode.init_speculator
    if getattr(original, "_hcu_dspine2", False):
        return
    from ..environment import mamba_prefill_checkpoint_enabled

    if mamba_prefill_checkpoint_enabled():
        from vllm.platforms import current_platform

        from . import checkpoint

        checkpoint.install(type(current_platform))
    prefix.install()
    # ModelConfig inspects both the checkpoint and EAGLEConfig's wrapped name.
    for name in (ARCH, "DFlash" + ARCH):
        ModelRegistry.register_model(name, f"{__name__}.model:{ARCH}")

    @wraps(original)
    def init_speculator(vllm_config, device, req_states):
        if is_dspine2(vllm_config.speculative_config):
            from .speculator import DSpine2Speculator

            validate(vllm_config)
            return DSpine2Speculator(vllm_config, device)
        return original(vllm_config, device, req_states)

    init_speculator._hcu_dspine2 = True
    spec_decode.init_speculator = init_speculator
    runner = sys.modules.get("vllm.v1.worker.gpu.model_runner")
    if getattr(runner, "init_speculator", None) is original:
        runner.init_speculator = init_speculator
