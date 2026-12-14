# SPDX-License-Identifier: Apache-2.0
"""Check the Qwen4 CT selector without initializing any accelerator."""

from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.qwen4.w4a8_policy import packed_channel


def scheme():
    return dict(
        weights=NS(num_bits=4, type="int", strategy="channel", symmetric=True,
                   dynamic=False, group_size=-1),
        input_activations=NS(num_bits=8, type="int", strategy="token", symmetric=True,
                             dynamic=True, group_size=None),
        format="pack-quantized",
    )


def test_channel_int4_token_int8():
    entry = scheme()
    assert packed_channel(entry, None)
    entry["format"] = None
    assert packed_channel(entry, "pack-quantized")
    assert not packed_channel(entry, "int-quantized")
    assert not packed_channel(None, "pack-quantized")


@pytest.mark.parametrize(("key", "name", "value"), [
    ("weights", "num_bits", 8),
    ("weights", "type", "float"),
    ("weights", "strategy", "group"),
    ("weights", "group_size", 128),
    ("weights", "symmetric", False),
    ("weights", "actorder", "group"),
    ("input_activations", "dynamic", False),
    ("input_activations", "symmetric", False),
    ("input_activations", "type", "float"),
    ("input_activations", "group_size", 64),
])
def test_unrelated_schemes_are_not_claimed(key, name, value):
    entry = scheme()
    setattr(entry[key], name, value)
    assert not packed_channel(entry, "pack-quantized")


def test_draft_resolution_is_local_and_idempotent(monkeypatch):
    from vllm.models.qwen4_exp.amd import mtp

    from hcu_vllm_das.qwen4 import w4a8_moe, w4a8_policy

    source = NS(target_scheme_map={"projection": scheme()}, quant_format="pack-quantized")
    draft = NS(quant_config=source, kernel_config=NS(moe_backend="aiter"))
    calls = []

    def resolve(config, index):
        calls.append((config, index))
        return draft

    monkeypatch.setattr(mtp, "_make_draft_vllm_config", resolve, raising=False)
    monkeypatch.setattr(w4a8_moe, "packed_config", lambda c, s: (c, s))
    w4a8_policy.install_draft_config()
    w4a8_policy.install_draft_config()
    assert mtp._make_draft_vllm_config("target", 40) == (draft, source)
    draft.kernel_config.moe_backend = "auto"
    assert mtp._make_draft_vllm_config("target", 40) is draft
    draft.kernel_config.moe_backend = "aiter"
    draft.quant_config = None
    assert mtp._make_draft_vllm_config("target", 40) is draft
    assert calls == [("target", 40)] * 3
