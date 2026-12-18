# SPDX-License-Identifier: Apache-2.0
"""Run only on a dedicated gfx936 with an isolated Mooncake master."""

import uuid
from types import SimpleNamespace as NS

import torch
from hcu_vllm_das._kvserve_mixhq import MixHQ
from hcu_vllm_das.kvserve_store import _CompressedStore, _Layout
from mooncake.store import MooncakeDistributedStore, ReplicateConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store import worker as core
from vllm.v1.kv_cache_interface import FullAttentionSpec

store = MooncakeDistributedStore()
core.setup_mooncake_store(
    store,
    core.MooncakeStoreConfig.load_from_config(),
    core.rdma_utils.get_requester_local_hostname(core.get_ip()),
)
try:
    torch.manual_seed(1216)
    slab = torch.empty((36, _Layout.stride), dtype=torch.uint8, device="cuda")
    slab.fill_(91)
    caches = {
        str(i): slab[:, _Layout.prefix :]
        .view(36, 11, 1120, 2, 512)[:, i]
        .transpose(1, 2)
        for i in range(11)
    }
    specs = {k: object.__new__(FullAttentionSpec) for k in caches}
    group = NS(layer_names=list(caches), kv_cache_spec=NS(kv_cache_specs=specs))
    proxy = _CompressedStore(
        NS(
            store=store,
            cache_config=NS(num_gpu_blocks=36),
            _kv_cache_groups=[group, NS(layer_names=[], kv_cache_spec=None)],
        ),
        caches,
    )
    assert store.register_buffer(slab.data_ptr(), slab.nbytes) == 0
    slab[:17, : _Layout.prefix].fill_(57)
    slab[:17, _Layout.prefix :].copy_(
        torch.randn((17, _Layout.stride - _Layout.prefix), device="cuda")
        .to(torch.float8_e5m2)
        .view(torch.uint8)
    )
    slab[0, _Layout.prefix : _Layout.prefix + 1024] = 0
    torch.cuda.synchronize()
    keys = [f"test@group:0@{uuid.uuid4().hex}" for _ in range(17)]
    sizes = [[_Layout.stride] for _ in keys]

    def ptrs(i):
        return [[slab[i + j].data_ptr()] for j in range(17)]

    put = proxy.batch_put_from_multi_buffers(keys, ptrs(0), sizes, ReplicateConfig())
    print("put", put, flush=True)
    assert all(x >= 0 for x in put)
    got = proxy.batch_get_into_multi_buffers(keys, ptrs(18), sizes)
    print("get", got, flush=True)
    assert got == [7195408] * 17
    assert torch.equal(slab[:17, : _Layout.prefix], slab[18:35, : _Layout.prefix])
    assert (slab[[17, 35]] == 91).all() and (
        slab[18, _Layout.prefix : _Layout.prefix + 1024] == 0
    ).all()
    for i in range(17):
        a, b = (
            slab[j, _Layout.prefix :].view(torch.float8_e5m2).float()
            for j in [i, 18 + i]
        )
        cosine = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
        print(i, cosine, flush=True)
        assert cosine > 0.98
    # Cross the 192-region HIP launch boundary, including one all-zero row.
    stream = torch.cuda.current_stream()
    codec = MixHQ("cuda", 512)
    source = (
        torch.randn((193, 512), device="cuda").to(torch.float8_e5m2).view(torch.uint8)
    )
    source[0].zero_()
    target = torch.full_like(source, 91)
    payload = torch.empty((193, 16 + 4 * 68), device="cuda", dtype=torch.uint8)

    def transfer(rows, encode):
        codec.bad.zero_()
        codec.run(
            [(tuple(row.data_ptr() for row in rows), payload.data_ptr())],
            encode,
            stream,
        )
        codec.check()

    transfer(source, True)
    transfer(target, False)
    assert not target[0].any()
    similarity = torch.nn.functional.cosine_similarity(
        source[1:].view(torch.float8_e5m2).float(),
        target[1:].view(torch.float8_e5m2).float(),
        dim=1,
    )
    print("dense min cosine", similarity.min().item(), flush=True)
    assert similarity.min() > 0.98
    payload[-1, 0] = 0
    try:
        transfer(target, False)
    except ValueError as exc:
        assert "header" in str(exc)
        print("dense bad header rejected", flush=True)
    else:
        raise AssertionError("Corrupt dense frame accepted")
finally:
    store.close()
