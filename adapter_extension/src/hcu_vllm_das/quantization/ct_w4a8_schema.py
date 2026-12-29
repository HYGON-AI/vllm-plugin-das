# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Shared channel-weight/token-INT8 checkpoint contract."""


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


def channel_int4_group(group, default_format=None):
    """An explicit group format takes precedence over the checkpoint default."""
    return (isinstance(group, dict)
            and group.get("format", default_format) == "pack-quantized"
            and not group.get("output_activations")
            and schema_matches(group.get("weights"), group.get("input_activations")))


def has_channel_w4a8_group(config):
    """Share CT group admission across quantization selection and weight loading."""
    groups = config.get("config_groups")
    return isinstance(groups, dict) and any(
        channel_int4_group(group, config.get("format")) for group in groups.values()
    )
