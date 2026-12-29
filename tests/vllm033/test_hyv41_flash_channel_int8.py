# SPDX-License-Identifier: Apache-2.0
"""Regression tests for non-speculative HY4.1 W4A8 and W8A8 serving."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from hcu_vllm_das.models.hy_v4_flash.quantization import validate_flash_quant_config


def recipe():
    common = dict(num_bits=8, type="int", symmetric=True)
    group = dict(
        format="int-quantized",
        targets=["Linear"],
        weights=dict(common, strategy="channel", dynamic=False),
        input_activations=dict(common, strategy="token", dynamic=True),
    )
    return dict(
        quant_method="compressed-tensors",
        format="int-quantized",
        quantization_status="compressed",
        config_groups={"group_int8": group},
    )


def test_channel_int8_does_not_rewrite_ct():
    config = recipe()
    original = deepcopy(config)
    assert validate_flash_quant_config(config) == "channel_int8"
    assert config == original


@pytest.mark.parametrize("where,key,wrong", [
    ("weights", "dynamic", True), ("weights", "num_bits", 4),
    ("weights", "symmetric", False), ("weights", "strategy", "tensor"),
    ("weights", "type", "float"), ("weights", "group_size", 128),
    ("input_activations", "dynamic", False), ("input_activations", "num_bits", 4),
    ("input_activations", "strategy", "channel"), ("input_activations", "symmetric", False),
    ("input_activations", "dynamic", 1),
    ("group", "format", "pack-quantized"), ("group", "output_activations", {}),
    ("root", "kv_cache_scheme", {}), ("root", "quantization_status", "initialized"),
])
def test_reject_mixed_recipes(where, key, wrong):
    config = recipe()
    group = deepcopy(config["config_groups"]["group_int8"])
    config["config_groups"]["other"] = group
    target = {"root": config, "group": group, **group}[where]
    target[key] = wrong
    with pytest.raises(ValueError, match="W8A8"):
        validate_flash_quant_config(config)


def target_loader(enabled=True, count=1):
    from hcu_vllm_das.models.hy_v4_flash.model import HYV4FlashForCausalLM

    cfg = SimpleNamespace(dfly_num_hidden_layers=count, num_nextn_predict_layers=0,
                          dfly_enable_logit_correction=enabled)
    owner = SimpleNamespace(config=cfg, _seen_weights=set())
    return lambda rows: list(HYV4FlashForCausalLM._target_weights(owner, rows))


def test_known_logit_correction_is_draft_only():
    prefix = "model.dfly_layers.logit_correction."
    names = ["down_proj.weight", "embed_norm.weight", "gate_proj.weight",
             "hidden_norm.weight", "out_proj.weight", "slot_scale", "up_proj.weight"]
    target = ("model.norm.weight", object())
    rows = [(prefix + name, object()) for name in names]
    assert target_loader()(rows + [target]) == [target]
    with pytest.raises(ValueError, match="Duplicate"):
        target_loader()(rows + rows[:1])
    with pytest.raises(ValueError, match="Undeclared"):
        target_loader()([(prefix + "unknown.weight", object())])
    for load in (target_loader(False), target_loader(True, 0)):
        with pytest.raises(ValueError, match="Undeclared"):
            load(rows)
