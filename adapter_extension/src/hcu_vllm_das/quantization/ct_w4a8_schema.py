# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Shared channel-weight/token-INT8 checkpoint contract."""


def validate_int4_engram(config):
    if (config.get("engram_embed_quant") != "int4"
            or config.get("engram_embed_block_size") != 32
            or config.get("engram_embed_scale_dtype") != "bf16"):
        raise ValueError("Expected INT4 Engram embeddings with BF16 scales per 32 values")


def schema_matches(weight, activation, *, weight_bits=4):
    def value(obj, name, default=None):
        return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)
    return (weight is not None and activation is not None
        and value(weight,'num_bits') == weight_bits and value(weight,'type') == 'int'
        and value(weight,'strategy') == 'channel' and value(weight,'symmetric',True) is True
        and value(weight,'dynamic',False) is False and value(weight,'group_size') in (None,-1)
        and value(weight,'block_structure') is None and value(activation,'block_structure') is None
        and value(activation,'num_bits') == 8 and value(activation,'type') == 'int'
        and value(activation,'strategy') == 'token' and value(activation,'symmetric',True) is True
        and value(activation,'dynamic') is True)


def channel_int8_group(scheme):
    """Checkpoint storage contract, independent of optional kernel selection."""
    return (isinstance(scheme, dict) and scheme.get("format") == "int-quantized"
            and not scheme.get("output_activations")
            and schema_matches(scheme.get("weights"), scheme.get("input_activations"),
                               weight_bits=8))


def packed_channel(scheme, default_format):
    if not scheme or (scheme.get("format") or default_format) != "pack-quantized":
        return False
    w, a = scheme.get("weights"), scheme.get("input_activations")
    return (
        schema_matches(w, a)
        and getattr(a, "group_size", None) in (None, -1)
        and not scheme.get("output_activations")
        and not any(
            getattr(q, key, None) is not None
            for q in (w, a)
            for key in ("actorder", "scale_dtype")
        )
    )


def channel_int4_group(group, default_format=None):
    """An explicit group format takes precedence over the checkpoint default."""
    return (isinstance(group, dict)
            and (group.get("format") if group.get("format") is not None else default_format)
            == "pack-quantized"
            and not group.get("output_activations")
            and schema_matches(group.get("weights"), group.get("input_activations")))


def has_channel_w4a8_group(config):
    """Share CT group admission across quantization selection and weight loading."""
    groups = config.get("config_groups")
    return isinstance(groups, dict) and any(
        channel_int4_group(group, config.get("format")) for group in groups.values()
    )
