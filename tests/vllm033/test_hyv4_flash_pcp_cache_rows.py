# SPDX-License-Identifier: Apache-2.0
"""Compare the packed PCP write with Core's replicated and sharded layouts."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers.attention import MLAAttention
from vllm.v1.attention.ops import pcp
from hcu_vllm_das.models.hy_v4_flash import fp8_ds_mla_cache as writer
from hcu_vllm_das.models.hy_v4_flash.attention import _FlashMLAAttention


def _layer(shard=False):
    obj = _FlashMLAAttention.__new__(_FlashMLAAttention)
    torch.nn.Module.__init__(obj)
    obj.use_pcp = True
    obj.impl = NS(_hcu_fp8_ds_mla_writer=True)
    obj.pcp_shard_decode_requests = shard
    obj.hisparse_cache = None
    return obj


@pytest.mark.parametrize("case", [
    "ordinary", "hisparse", "other_format", "other_writer", "unexpanded",
    "no_metadata", "no_decodes_info", "no_slots", "packed",
])
def test_dispatch(monkeypatch, case):
    original, packed = Mock(), Mock()
    monkeypatch.setattr(MLAAttention, "update_kv_cache", original)
    monkeypatch.setattr(writer, "write_fp8_ds_mla_cache", packed)
    layer = _layer(shard=True)
    x = torch.empty(5, 512)
    y = torch.empty(5, 1, 64)
    slots, meta, dtype = torch.arange(15), NS(num_decode_tokens=1), "fp8_ds_mla"
    if case == "ordinary":
        layer.use_pcp = False
    elif case == "hisparse":
        layer.hisparse_cache = object()
    elif case == "other_format":
        dtype = "auto"
    elif case == "other_writer":
        layer.impl = NS()
    elif case == "unexpanded":
        slots = slots[:5]
    elif case == "no_metadata":
        meta = None
    elif case == "no_decodes_info":
        meta.num_decode_tokens = None
    elif case == "no_slots":
        slots = None
    layer.update_kv_cache(x, y, None, slots, meta, dtype, None)
    if case == "packed":
        packed.assert_called_once_with(
            x, y, None, slots, pcp_num_decode_tokens=1,
            pcp_shard_decode_requests=True,
        )
        original.assert_not_called()
    else:
        original.assert_called_once()
        packed.assert_not_called()


@pytest.mark.hcu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="HCU required")
@pytest.mark.parametrize("size", [2, 3])
@pytest.mark.parametrize("decode,shard", [(0, False), (3, False), (7, False), (3, True)])
def test_same_cache_bytes(monkeypatch, size, decode, shard):
    """Exercise real HCU encoding, padding and page pitch, with synthetic peers."""
    if not getattr(torch.version, "hip", None):
        pytest.skip("requires the HCU FP8 writer")
    from lightop.kvcache import fused_quantize_and_store_mla_kv_cache

    torch.manual_seed(817)
    n = 7
    x = torch.randn(size, n, 512, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(size, n, 1, 96, device="cuda", dtype=torch.bfloat16)[..., :64]
    slots = torch.randperm(size * n, device="cuda")
    slots[::5] = -1
    expected = torch.full((4, 8, 672), 17, device="cuda", dtype=torch.uint8)
    actual = expected.clone()
    old_inputs = iter((x, y.flatten(2)))

    def gather_source(tensor, dim):
        peers = next(old_inputs)
        return peers[:, n-tensor.size(0):].flatten(0, 1).contiguous()

    group = NS(world_size=size, all_gather=gather_source)
    monkeypatch.setattr(pcp, "get_pcp_group", lambda: group)
    a, b, locations = pcp.maybe_gather_mla_latent_cache_inputs(
        x[0], y[0], slots, decode, True, shard,
    )
    writer.write_fp8_ds_mla_cache(a, b, expected[..., :656], locations)
    packed = torch.empty((size, n, 1, 656), dtype=torch.uint8, device="cuda")
    for i in range(size):
        fused_quantize_and_store_mla_kv_cache(
            x[i], y[i].contiguous(), packed[i], torch.arange(n, device="cuda"),
            "fp8_e4m3", 1e-6,
        )

    def gather_rows(tensor, dim):
        assert dim == 0 and tensor.dtype == torch.uint8
        torch.testing.assert_close(tensor, packed[0, n-tensor.size(0):])
        return packed[:, n-tensor.size(0):].flatten(0, 1).contiguous()

    group.all_gather = Mock(side_effect=gather_rows)
    _layer(shard).update_kv_cache(
        x[0], y[0], actual[..., :656], slots, NS(num_decode_tokens=decode),
        "fp8_ds_mla", None,
    )
    assert group.all_gather.call_count == int(shard or decode < n)
    assert torch.equal(expected, actual)
