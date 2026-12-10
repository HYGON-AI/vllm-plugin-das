# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exact HY4 static-placement scope, independent of host lifecycle imports."""
import re

from .quantization.hy4_ct_policy import is_hy4

_LAYER = re.compile(r'(?:^|\.)layers\.(\d+)\.(?:mtp_block\.)?mlp(?:\.experts)?$')


def applies(cfg):
    model = getattr(cfg, 'model_config', None)
    return is_hy4(getattr(model, 'hf_config', None))


def text_config(cfg):
    """The same checkpoint metadata under outer VL and inner text construction."""
    hf = cfg.model_config.hf_config
    return hf.text_config if getattr(hf, 'model_type', None) == 'hy_v4_vl' else hf


def is_standard(cfg):
    from .models.hy4_standard.pd_policy import is_standard_vl_target

    return is_standard_vl_target(cfg.model_config.hf_config)


def owns_layer(cfg, prefix):
    if not applies(cfg) or not isinstance(prefix, str):
        return False
    match = _LAYER.search(prefix)
    hf = text_config(cfg)
    depth = hf.num_hidden_layers
    draft = getattr(hf, 'num_nextn_predict_layers', 0)
    if (match is None or type(depth) is not int or depth < 1
            or type(draft) is not int or draft < 0):
        return False
    index = int(match.group(1))
    if is_standard(cfg):
        kinds = getattr(hf, 'mlp_layer_types', ())
        return (not prefix.startswith(('dfly.', 'visual.', 'vit.'))
                and '.mtp_block.' not in prefix and index < depth
                and len(kinds) == depth and kinds[index] == 'sparse')
    return index < depth + draft


def validate_scope(cfg, options, *, routing_simulation=''):
    errors = []
    if not applies(cfg):
        errors.append('native HY4 backbone/MTP configuration required')
    p = cfg.parallel_config
    for name, expected in (('prefill_context_parallel_size', 16),
            ('tensor_parallel_size', 1), ('data_parallel_size', 1),
            ('pipeline_parallel_size', 1), ('decode_context_parallel_size', 1)):
        value = getattr(p, name)
        if type(value) is not int or value != expected:
            errors.append(f'{name} must be {expected}')
    if not cfg.model_config.enforce_eager:
        errors.append('eager execution required for the initial PCP16 scope')
    if cfg.lora_config is not None:
        errors.append('LoRA is outside the static layout contract')
    backend = cfg.attention_config.backend
    if getattr(backend, 'name', backend) != 'FLASHMLA_SPARSE':
        errors.append('FLASHMLA_SPARSE required to retain the HY4 sink')
    standard = is_standard(cfg)
    if standard:
        from .models.hy4_standard.pd_policy import classify_standard_hy4_role

        if options.recording and not getattr(options, 'record_start_file', None):
            errors.append('standard calibration requires an explicit post-start gate file')
        try:
            role = classify_standard_hy4_role(cfg)
        except ValueError as error:
            errors.append('standard static placement requires its producer: ' + str(error))
        else:
            if role != 'producer':
                errors.append('standard static placement requires its producer')
        standalone_no_spec = (cfg.kv_transfer_config is None
                              and cfg.speculative_config is None)
        if (getattr(cfg.speculative_config, 'method', None) != 'dfly'
                and not standalone_no_spec):
            errors.append('standard static producer requires native DFly metadata for PD or speculative execution')
        if cfg.scheduler_config.async_scheduling:
            errors.append('standard static producer requires synchronous scheduling')
        mm = cfg.model_config.multimodal_config
        if mm is None or any(mm.get_limit_per_prompt(kind) != 0
                             for kind in ('image', 'video')):
            errors.append('standard static producer currently requires text-only input')
        standalone_fp8 = (cfg.kv_transfer_config is None
                          and cfg.cache_config.cache_dtype == 'fp8_ds_mla')
        if (str(cfg.model_config.dtype) != 'torch.bfloat16'
                or (cfg.cache_config.cache_dtype not in ('auto', 'bfloat16')
                    and not standalone_fp8)):
            errors.append('standard static producer requires BF16 compute and BF16 MLA cache or standalone FP8 DS-MLA cache')
    if options.recording and not standard:
        errors.append('HY4 calibration is not implemented in this deployment scope')
    if type(options.num_redundant_experts) is not int or options.num_redundant_experts < 0:
        errors.append('redundancy must be a nonnegative integer')
    if p.eplb_config.num_redundant_experts != 0:
        errors.append('redundant slots belong in hcu_static_eplb, not Core eplb_config')
    if routing_simulation:
        errors.append('routing simulation cannot be combined with real static placement')
    if errors:
        raise ValueError('HY4 static scope: ' + '; '.join(errors))
    return True
