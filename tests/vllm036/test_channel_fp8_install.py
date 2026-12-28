# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the storage vLLM actually installs after Channel-FP8 packing."""

import pytest
import torch

from hcu_vllm_das.moe import channel_fp8_runtime as runtime
from vllm.model_executor import utils as core


NAMES = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def make_pack(monkeypatch, *, reuse=True, layout="contiguous"):
    def provider(weight, layout):
        rank = 6 if layout == "contiguous" else 7
        return weight.clone().view(runtime._physical_shape(*weight.shape, rank))

    monkeypatch.setattr(runtime, "_provider_pack", provider)
    raw = (
        torch.full((2, 128, 64), 17, dtype=torch.uint8).view(torch.float8_e4m3fn),
        torch.full((2, 64, 64), 23, dtype=torch.uint8).view(torch.float8_e4m3fn),
        torch.full((2, 128, 1), 2.0, dtype=torch.float32),
        torch.full((2, 64, 1), 3.0, dtype=torch.float32),
    )
    layer = torch.nn.Module()
    for name, tensor in zip(NAMES, raw):
        # An undersized destination makes Core rebind .data to the packer's storage.
        dst = tensor.new_empty(tensor.shape if reuse else (0,))
        setattr(layer, name, torch.nn.Parameter(dst, requires_grad=False))
    packed = runtime.pack_channel_weights(*raw, layout=layout, max_tokens=32, num_dispatchers=8)
    return layer, packed


@pytest.mark.parametrize("layout", ["contiguous", "masked"])
@pytest.mark.parametrize("reuse", [True, False])
def test_install_tracks_core_destination_and_rejects_later_rebind(monkeypatch, layout, reuse):
    layer, packed = make_pack(monkeypatch, reuse=reuse, layout=layout)
    params = tuple(getattr(layer, name) for name in NAMES)
    addresses = [p.data_ptr() for p in params]
    installed = runtime.install_channel_weights(layer, packed)
    assert isinstance(installed, runtime.ChannelFP8PackedWeights)
    assert installed.logical_shape == (2, 128, 64, 64)
    assert installed.layout == layout
    for i, attr in enumerate(("w1", "w2", "s1", "s2")):
        source = getattr(packed, attr)
        dst = getattr(installed, attr)
        assert dst is params[i] is getattr(layer, NAMES[i])
        assert dst.data_ptr() == (addresses[i] if reuse else source.data_ptr())
        assert dst.dtype == source.dtype and dst.stride() == source.stride()
        assert torch.equal(dst.view(torch.uint8), source.view(torch.uint8))
    assert runtime.pack_channel_weights(*params, layout=layout, prior=installed) is installed
    if reuse:
        with pytest.raises(runtime.ChannelFP8RuntimeError, match="witness"):
            packed.validate(*params)
    for param in params:
        original = param.data
        param.data = original.clone()
        with pytest.raises(runtime.ChannelFP8RuntimeError, match="witness"):
            installed.validate(*params)
        param.data = original
    installed.validate(*params)


@pytest.mark.parametrize("corrupt", [
    pytest.param(lambda t: t.clone(), id="unrelated-storage"),
    pytest.param(lambda t: t.view(-1), id="shape"),
    pytest.param(lambda t: t.transpose(-1, -2), id="stride"),
    pytest.param(lambda t: t.view(torch.uint8), id="dtype"),
])
def test_install_rejects_unexpected_destination(monkeypatch, corrupt):
    layer, packed = make_pack(monkeypatch)
    replace = core.replace_parameter

    def bad_replace(layer, name, tensor):
        replace(layer, name, tensor)
        if name == "w2_weight":
            layer.w2_weight.data = corrupt(layer.w2_weight.data)

    monkeypatch.setattr(core, "replace_parameter", bad_replace)
    with pytest.raises(runtime.ChannelFP8RuntimeError, match="w2_weight"):
        runtime.install_channel_weights(layer, packed)


def test_install_rejects_stale_source_before_any_write(monkeypatch):
    layer, packed = make_pack(monkeypatch)
    packed.s2.data = packed.s2.clone()
    monkeypatch.setattr(core, "replace_parameter", lambda *_: pytest.fail("stale pack installed"))
    with pytest.raises(runtime.ChannelFP8RuntimeError, match="witness"):
        runtime.install_channel_weights(layer, packed)
