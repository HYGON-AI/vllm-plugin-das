from __future__ import annotations

import math
import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.hcu, pytest.mark.skipif(
    os.getenv("VLLM036_HCU_TEST") != "1",
    reason="set VLLM036_HCU_TEST=1 on a prepared HCU node",
)]


@pytest.mark.parametrize('layout_name',('LBHNC','LBNHC'))
@pytest.mark.parametrize('dtype',(torch.bfloat16,torch.float16))
@torch.inference_mode()
def test_bounded_prefill_gather_ragged_writer_reader_graph(layout_name,dtype):
    import vllm._C_stable_libtorch  # noqa: F401
    from hcu_vllm_das.attention.prefill_gather import GatherOffsets, prepare

    prepare()
    torch.manual_seed(713)
    batch,capacity,page,heads,kvheads,dim=4,192,64,16,4,256
    query=torch.randn(7,heads,dim,device='cuda',dtype=dtype)
    keys=torch.randn(batch*capacity,kvheads,dim,device='cuda',dtype=dtype)
    values=torch.randn_like(keys)
    packed=_make_packed_cache(layout_name=layout_name,num_blocks=15,num_heads=kvheads,
        block_size=page,head_size=dim,device=query.device,dtype=dtype,block_padding=128)
    impl=_make_impl(layout_name,dim)
    impl._prefill_gather_enabled=True
    kc,vc=impl._get_kv_cache_views(packed)
    table=torch.arange(12,device='cuda',dtype=torch.int32).reshape(batch,3)
    initial_table=table.clone()
    cuq=torch.zeros(batch+1,device='cuda',dtype=torch.int32)
    lens=torch.zeros(batch,device='cuda',dtype=torch.int32)
    slots=torch.empty(batch*capacity,device='cuda',dtype=torch.long)
    output_backing=torch.full((9,heads,dim),99,device='cuda',dtype=dtype)
    output=output_backing[1:-1]
    scale=torch.ones((),device='cuda',dtype=torch.float32)
    def produce(wave):
        qlens=([1,2,0,4],[2,1,0,4],[1,0,3,3],[0,2,1,4])[wave]
        lengths=([63,129,0,65],[64,128,0,66],[65,0,127,67],[0,129,64,68])[wave]
        offsets=[0]
        for length in qlens:offsets.append(offsets[-1]+length)
        cuq.copy_(torch.tensor(offsets,device='cuda',dtype=torch.int32))
        lens.copy_(torch.tensor(lengths,device='cuda',dtype=torch.int32))
        table.copy_(initial_table.roll(wave,1))
        positions=torch.arange(capacity,device='cuda')
        slots.copy_((table[:,positions//page].long()*page+positions%page).flatten())
        if wave:
            query.copy_(torch.randn_like(query));keys.copy_(torch.randn_like(keys));values.copy_(torch.randn_like(values))
        expected=[];at=0
        for b,(nq,nk) in enumerate(zip(qlens,lengths,strict=True)):
            if nq:
                expected.append(_reference_attention(query[at:at+nq],keys.reshape(batch,capacity,kvheads,dim)[b,:nk],values.reshape(batch,capacity,kvheads,dim)[b,:nk]))
                at+=nq
        assert at==len(query)
        return torch.cat(expected)
    def run(gather_k_offsets=None):
        impl.do_kv_cache_update(SimpleNamespace(_k_scale=scale,_v_scale=scale),keys,values,packed,slots)
        result=impl._run_flash_attention(q=query,k=kc,v=vc,out=output,cu_seqlens_q=cuq,
            seqused_k=lens,max_seqlen_q=4,max_seqlen_k=capacity,softmax_scale=dim**-.5,
            causal=True,block_table=table,gather_k_offsets=gather_k_offsets)
        assert result.data_ptr()==output.data_ptr()
    expected=produce(0)
    for _ in range(3):run()
    torch.cuda.synchronize()
    torch.testing.assert_close(output,expected,atol=1.6e-2,rtol=1.6e-2)
    graph=torch.cuda.CUDAGraph()
    # Even if given the first batch's offsets, replay must track live lengths.
    initial_offsets = torch.zeros_like(cuq)
    torch.cumsum(lens, dim=0, out=initial_offsets[1:])
    offsets = GatherOffsets(initial_offsets)
    with torch.cuda.graph(graph):run(offsets)
    assert offsets.value is initial_offsets
    addresses=[x.data_ptr() for x in (query,keys,values,packed,cuq,lens,table,slots,output)]
    previous=output.clone()
    for wave in (1,2,3):
        expected=produce(wave)
        graph.replay();torch.cuda.synchronize();observed=output.clone()
        run();torch.cuda.synchronize()
        assert torch.equal(observed,output)
        assert not torch.equal(observed,previous)
        torch.testing.assert_close(output,expected,atol=1.6e-2,rtol=1.6e-2)
        assert bool(torch.all(output_backing[[0,-1]]==99))
        assert addresses==[x.data_ptr() for x in (query,keys,values,packed,cuq,lens,table,slots,output)]
        previous=observed


def _reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    groups = query.shape[1] // key.shape[1]
    expanded_key = key.repeat_interleave(groups, dim=1).float()
    expanded_value = value.repeat_interleave(groups, dim=1).float()
    scores = torch.einsum("qhd,khd->qhk", query.float(), expanded_key)
    scores *= 1.0 / math.sqrt(query.shape[-1])
    query_positions = key.shape[0] - query.shape[0] + torch.arange(
        query.shape[0], device=query.device
    )
    key_positions = torch.arange(key.shape[0], device=query.device)
    scores.masked_fill_(
        key_positions[None, None, :] > query_positions[:, None, None],
        float("-inf"),
    )
    probabilities = torch.softmax(scores, dim=-1)
    return torch.einsum("qhk,khd->qhd", probabilities, expanded_value).to(
        query.dtype
    )


def _make_packed_cache(
    *,
    layout_name: str,
    num_blocks: int,
    num_heads: int,
    block_size: int,
    head_size: int,
    device: torch.device,
    dtype: torch.dtype,
    block_padding: int = 0,
) -> torch.Tensor:
    packed_head_size = 2 * head_size
    block_stride = (
        num_heads * block_size * packed_head_size + block_padding
    )
    if layout_name == "LBHNC":
        strides = (
            block_stride,
            block_size * packed_head_size,
            packed_head_size,
            1,
        )
    elif layout_name == "LBNHC":
        strides = (
            block_stride,
            packed_head_size,
            num_heads * packed_head_size,
            1,
        )
    else:
        raise AssertionError(f"unexpected test layout: {layout_name}")
    return torch.empty_strided(
        (num_blocks, num_heads, block_size, packed_head_size),
        strides,
        device=device,
        dtype=dtype,
    )


def _make_impl(layout_name: str, head_size: int):
    from hcu_vllm_das.attention.flash_attn import HcuFlashAttentionImpl
    from vllm.v1.kv_cache_layout import KVCacheLayout

    impl = object.__new__(HcuFlashAttentionImpl)
    impl.attn_type = "decoder"
    impl.head_size = head_size
    impl.kv_cache_dtype = "auto"
    layout = getattr(KVCacheLayout, layout_name)
    impl.cache_config = SimpleNamespace(
        get_resolved_kv_cache_layout=lambda: layout
    )
    return impl


def _e5m2_round_trip(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to(torch.float8_e5m2).to(tensor.dtype)


@pytest.mark.parametrize(
    (
        "layout_name",
        "query_len",
        "kv_len",
        "num_query_heads",
        "num_kv_heads",
        "dtype",
    ),
    tuple(
        (layout, query_len, kv_len, num_query_heads, num_kv_heads, dtype)
        for layout in ("LBHNC", "LBNHC")
        for query_len, kv_len, num_query_heads, num_kv_heads, dtype in (
            (3, 3, 4, 2, torch.bfloat16),
            (1, 5, 4, 2, torch.bfloat16),
            (5, 5, 14, 2, torch.bfloat16),
            (3, 3, 2, 2, torch.float16),
            (3, 3, 4, 2, torch.float16),
        )
    ),
)
@pytest.mark.parametrize("explicit_kv_dtype", (False, True))
@torch.inference_mode()
def test_hcu_writer_to_vendor_varlen_matches_reference(
    layout_name,
    query_len,
    kv_len,
    num_query_heads,
    num_kv_heads,
    dtype,
    explicit_kv_dtype,
):
    import vllm._C_stable_libtorch  # noqa: F401

    torch.manual_seed(17 + query_len)
    device = torch.device("cuda")
    block_size, num_blocks, cache_block = 64, 2, 1
    head_size = 64
    query = torch.randn(
        query_len,
        num_query_heads,
        head_size,
        device=device,
        dtype=dtype,
    )
    key = torch.randn(
        kv_len,
        num_kv_heads,
        head_size,
        device=device,
        dtype=dtype,
    )
    value = torch.randn_like(key)
    packed_cache = _make_packed_cache(
        layout_name=layout_name,
        num_blocks=num_blocks,
        num_heads=num_kv_heads,
        block_size=block_size,
        head_size=head_size,
        device=device,
        dtype=dtype,
        block_padding=64,
    )
    impl = _make_impl(layout_name, head_size)
    if explicit_kv_dtype:
        impl.kv_cache_dtype = str(dtype).removeprefix("torch.")
    key_cache, value_cache = impl._get_kv_cache_views(packed_cache)
    slot_mapping = cache_block * block_size + torch.arange(
        kv_len, device=device, dtype=torch.long
    )
    scale = torch.ones((), device=device, dtype=torch.float32)
    impl.do_kv_cache_update(
        SimpleNamespace(_k_scale=scale, _v_scale=scale),
        key,
        value,
        packed_cache,
        slot_mapping,
    )
    cached_key = key_cache[cache_block, :, :kv_len].transpose(0, 1)
    cached_value = value_cache[cache_block, :, :kv_len].transpose(0, 1)
    if layout_name == "LBNHC":
        cached_key = key_cache[cache_block, :kv_len]
        cached_value = value_cache[cache_block, :kv_len]
    torch.testing.assert_close(cached_key, key)
    torch.testing.assert_close(cached_value, value)

    output = impl._run_flash_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=torch.tensor(
            [0, query_len], device=device, dtype=torch.int32
        ),
        seqused_k=torch.tensor([kv_len], device=device, dtype=torch.int32),
        max_seqlen_q=query_len,
        max_seqlen_k=kv_len,
        softmax_scale=1.0 / math.sqrt(head_size),
        causal=True,
        block_table=torch.full(
            (1, 1), cache_block, device=device, dtype=torch.int32
        ),
        fa_version=2,
    )
    expected = _reference_attention(query, key, value)

    torch.testing.assert_close(output, expected, atol=1.6e-2, rtol=1.6e-2)


@pytest.mark.parametrize("layout_name", ("LBHNC", "LBNHC"))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
@pytest.mark.parametrize("explicit_kv_dtype", (False, True))
@torch.inference_mode()
def test_hcu_writer_and_vendor_varlen_replay_with_changed_graph_inputs(
    layout_name,
    dtype,
    explicit_kv_dtype,
):
    import vllm._C_stable_libtorch  # noqa: F401

    torch.manual_seed(29)
    device = torch.device("cuda")
    query_len, kv_len = 1, 5
    block_size, num_query_heads, num_kv_heads, head_size = 64, 4, 2, 64
    query = torch.randn(
        query_len, num_query_heads, head_size, device=device, dtype=dtype
    )
    key = torch.randn(
        kv_len, num_kv_heads, head_size, device=device, dtype=dtype
    )
    value = torch.randn_like(key)
    cache_block = 1
    packed_cache = _make_packed_cache(
        layout_name=layout_name,
        num_blocks=2,
        num_heads=num_kv_heads,
        block_size=block_size,
        head_size=head_size,
        device=device,
        dtype=dtype,
        block_padding=64,
    )
    output = torch.empty_like(query)
    impl = _make_impl(layout_name, head_size)
    if explicit_kv_dtype:
        impl.kv_cache_dtype = str(dtype).removeprefix("torch.")
    key_cache, value_cache = impl._get_kv_cache_views(packed_cache)
    slot_mapping = cache_block * block_size + torch.arange(
        kv_len, device=device, dtype=torch.long
    )
    scale = torch.ones((), device=device, dtype=torch.float32)
    cu_seqlens_q = torch.tensor(
        [0, query_len], device=device, dtype=torch.int32
    )
    seqused_k = torch.tensor([kv_len], device=device, dtype=torch.int32)
    block_table = torch.full(
        (1, 1), cache_block, device=device, dtype=torch.int32
    )

    def run() -> None:
        impl.do_kv_cache_update(
            SimpleNamespace(_k_scale=scale, _v_scale=scale),
            key,
            value,
            packed_cache,
            slot_mapping,
        )
        impl._run_flash_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            max_seqlen_q=query_len,
            max_seqlen_k=kv_len,
            softmax_scale=1.0 / math.sqrt(head_size),
            causal=True,
            block_table=block_table,
        )

    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(warmup_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    torch.cuda.synchronize()

    expected_first = _reference_attention(query, key, value)
    graph.replay()
    torch.cuda.synchronize()
    first_output = output.clone()
    torch.testing.assert_close(
        first_output, expected_first, atol=1.6e-2, rtol=1.6e-2
    )

    query.copy_(torch.randn_like(query))
    key.copy_(torch.randn_like(key))
    value.copy_(torch.randn_like(value))
    expected_second = _reference_attention(query, key, value)
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(
        output, expected_second, atol=1.6e-2, rtol=1.6e-2
    )
    assert not torch.equal(output, first_output)


@pytest.mark.parametrize(
    (
        "layout_name",
        "query_len",
        "kv_len",
        "num_query_heads",
        "num_kv_heads",
    ),
    tuple(
        (layout, query_len, kv_len, num_query_heads, num_kv_heads)
        for layout in ("LBHNC", "LBNHC")
        for query_len, kv_len, num_query_heads, num_kv_heads in (
            (3, 3, 2, 2),
            (1, 5, 4, 2),
        )
    ),
)
@pytest.mark.kv_e5m2
@torch.inference_mode()
def test_hcu_e5m2_writer_to_vendor_varlen_matches_quantized_reference(
    layout_name,
    query_len,
    kv_len,
    num_query_heads,
    num_kv_heads,
):
    import vllm._C_stable_libtorch  # noqa: F401

    torch.manual_seed(71 + query_len)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    block_size, num_blocks, cache_block, head_size = 64, 2, 1, 64
    query = torch.randn(
        query_len,
        num_query_heads,
        head_size,
        device=device,
        dtype=dtype,
    )
    key = torch.randn(
        kv_len,
        num_kv_heads,
        head_size,
        device=device,
        dtype=dtype,
    )
    value = torch.randn_like(key)
    packed_cache = _make_packed_cache(
        layout_name=layout_name,
        num_blocks=num_blocks,
        num_heads=num_kv_heads,
        block_size=block_size,
        head_size=head_size,
        device=device,
        dtype=torch.uint8,
        block_padding=64,
    )
    impl = _make_impl(layout_name, head_size)
    impl.kv_cache_dtype = "fp8_e5m2"
    key_cache, value_cache = impl._get_kv_cache_views(packed_cache)
    slot_mapping = cache_block * block_size + torch.arange(
        kv_len, device=device, dtype=torch.long
    )
    scale = torch.ones((), device=device, dtype=torch.float32)
    impl.do_kv_cache_update(
        SimpleNamespace(_k_scale=scale, _v_scale=scale),
        key,
        value,
        packed_cache,
        slot_mapping,
    )
    if layout_name == "LBHNC":
        cached_key = key_cache[cache_block, :, :kv_len].transpose(0, 1)
        cached_value = value_cache[cache_block, :, :kv_len].transpose(0, 1)
    else:
        cached_key = key_cache[cache_block, :kv_len]
        cached_value = value_cache[cache_block, :kv_len]
    quantized_key = cached_key.view(torch.float8_e5m2).to(dtype)
    quantized_value = cached_value.view(torch.float8_e5m2).to(dtype)
    torch.testing.assert_close(quantized_key, _e5m2_round_trip(key), rtol=0, atol=0)
    torch.testing.assert_close(
        quantized_value,
        _e5m2_round_trip(value),
        rtol=0,
        atol=0,
    )

    descale = scale.expand(1, num_kv_heads)
    output = impl._run_flash_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=torch.tensor(
            [0, query_len], device=device, dtype=torch.int32
        ),
        seqused_k=torch.tensor([kv_len], device=device, dtype=torch.int32),
        max_seqlen_q=query_len,
        max_seqlen_k=kv_len,
        softmax_scale=1.0 / math.sqrt(head_size),
        causal=True,
        block_table=torch.full(
            (1, 1), cache_block, device=device, dtype=torch.int32
        ),
        k_descale=descale,
        v_descale=descale,
        fa_version=2,
    )
    expected = _reference_attention(query, quantized_key, quantized_value)

    torch.testing.assert_close(output, expected, atol=3.0e-2, rtol=3.0e-2)


@pytest.mark.parametrize("layout_name", ("LBHNC", "LBNHC"))
@pytest.mark.kv_e5m2
@torch.inference_mode()
def test_hcu_e5m2_writer_supports_per_head_scales(layout_name):
    torch.manual_seed(83)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_tokens, num_heads, head_size, block_size = 3, 2, 64, 64
    key = torch.randn(
        num_tokens, num_heads, head_size, device=device, dtype=dtype
    )
    value = torch.randn_like(key)
    packed_cache = _make_packed_cache(
        layout_name=layout_name,
        num_blocks=1,
        num_heads=num_heads,
        block_size=block_size,
        head_size=head_size,
        device=device,
        dtype=torch.uint8,
        block_padding=64,
    )
    impl = _make_impl(layout_name, head_size)
    impl.kv_cache_dtype = "fp8_e5m2"
    k_scale = torch.tensor([0.5, 1.25], device=device, dtype=torch.float32)
    v_scale = torch.tensor([1.5, 0.75], device=device, dtype=torch.float32)
    impl.do_kv_cache_update(
        SimpleNamespace(_k_scale=k_scale, _v_scale=v_scale),
        key,
        value,
        packed_cache,
        torch.arange(num_tokens, device=device, dtype=torch.long),
    )

    key_cache, value_cache = impl._get_kv_cache_views(packed_cache)
    if layout_name == "LBHNC":
        cached_key = key_cache[0, :, :num_tokens].transpose(0, 1)
        cached_value = value_cache[0, :, :num_tokens].transpose(0, 1)
    else:
        cached_key = key_cache[0, :num_tokens]
        cached_value = value_cache[0, :num_tokens]
    expected_key = (key / k_scale[None, :, None]).to(torch.float8_e5m2)
    expected_value = (value / v_scale[None, :, None]).to(torch.float8_e5m2)
    torch.testing.assert_close(
        cached_key,
        expected_key.view(torch.uint8),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        cached_value,
        expected_value.view(torch.uint8),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("layout_name", ("LBHNC", "LBNHC"))
@pytest.mark.kv_e5m2
@torch.inference_mode()
def test_hcu_e5m2_writer_and_vendor_replay_changed_graph_inputs(layout_name):
    import vllm._C_stable_libtorch  # noqa: F401

    torch.manual_seed(89)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    query_len, kv_len = 1, 5
    block_size, num_query_heads, num_kv_heads, head_size = 64, 4, 2, 64
    query = torch.randn(
        query_len, num_query_heads, head_size, device=device, dtype=dtype
    )
    key = torch.randn(
        kv_len, num_kv_heads, head_size, device=device, dtype=dtype
    )
    value = torch.randn_like(key)
    output = torch.empty_like(query)
    cache_block = 1
    packed_cache = _make_packed_cache(
        layout_name=layout_name,
        num_blocks=2,
        num_heads=num_kv_heads,
        block_size=block_size,
        head_size=head_size,
        device=device,
        dtype=torch.uint8,
        block_padding=64,
    )
    impl = _make_impl(layout_name, head_size)
    impl.kv_cache_dtype = "fp8_e5m2"
    key_cache, value_cache = impl._get_kv_cache_views(packed_cache)
    slot_mapping = cache_block * block_size + torch.arange(
        kv_len, device=device, dtype=torch.long
    )
    scale = torch.ones((), device=device, dtype=torch.float32)
    descale = scale.expand(1, num_kv_heads)
    cu_seqlens_q = torch.tensor(
        [0, query_len], device=device, dtype=torch.int32
    )
    seqused_k = torch.tensor([kv_len], device=device, dtype=torch.int32)
    block_table = torch.full(
        (1, 1), cache_block, device=device, dtype=torch.int32
    )
    layer = SimpleNamespace(_k_scale=scale, _v_scale=scale)

    def run() -> None:
        impl.do_kv_cache_update(
            layer,
            key,
            value,
            packed_cache,
            slot_mapping,
        )
        impl._run_flash_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            max_seqlen_q=query_len,
            max_seqlen_k=kv_len,
            softmax_scale=1.0 / math.sqrt(head_size),
            causal=True,
            block_table=block_table,
            k_descale=descale,
            v_descale=descale,
        )

    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(warmup_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    torch.cuda.synchronize()

    expected_first = _reference_attention(
        query,
        _e5m2_round_trip(key),
        _e5m2_round_trip(value),
    )
    graph.replay()
    torch.cuda.synchronize()
    first_output = output.clone()
    torch.testing.assert_close(
        first_output,
        expected_first,
        atol=3.0e-2,
        rtol=3.0e-2,
    )

    query.copy_(torch.randn_like(query))
    key.copy_(torch.randn_like(key))
    value.copy_(torch.randn_like(value))
    expected_second = _reference_attention(
        query,
        _e5m2_round_trip(key),
        _e5m2_round_trip(value),
    )
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(
        output,
        expected_second,
        atol=3.0e-2,
        rtol=3.0e-2,
    )
    assert not torch.equal(output, first_output)


@pytest.mark.parametrize("layout_name", ["LBHNC", "LBNHC"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch,width", [(1, 257), (2, 129)])
@torch.inference_mode()
def test_dense_prefill_graph_crosses_gather_limit(monkeypatch, layout_name, dtype, batch, width):
    """Replay changed page IDs and aggregate KV lengths beyond DTK's 16K scratch."""
    from hcu_vllm_das.attention import flash_attn

    torch.manual_seed(301)
    page, dim, heads, qlen = 64, 256, 8, 4
    limit = width * page
    impl = _make_impl(layout_name, dim)
    impl.model_config = SimpleNamespace(max_model_len=limit)
    packed = _make_packed_cache(
        layout_name=layout_name, num_blocks=batch * width, num_heads=1,
        block_size=page, head_size=dim, device=torch.device("cuda"), dtype=dtype,
    )
    k, v = impl._get_kv_cache_views(packed)
    k.normal_()
    v.normal_()
    q = torch.randn(batch * qlen, heads, dim, device="cuda", dtype=dtype)
    out = torch.empty_like(q)
    table = torch.randperm(batch * width, dtype=torch.int32, device="cuda").view(batch, width)
    lengths = torch.full((batch,), 64, device="cuda", dtype=torch.int32)
    cuq = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * qlen
    args = dict(q=q, k=k, v=v, out=out, block_table=table, seqused_k=lengths,
                max_seqlen_q=qlen, max_seqlen_k=limit, cu_seqlens_q=cuq,
                softmax_scale=dim ** -0.5, causal=True)
    # Avoid ever invoking an unsafe vendor kernel, even on a regression.
    monkeypatch.setattr(flash_attn, "_vendor_varlen_func",
                        lambda: pytest.fail("unsafe fixed-size gather during capture"))
    args["layout"] = "bhsd" if layout_name == "LBHNC" else "bshd"
    flash_attn._run_paged_graph(args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        impl._run_flash_attention(**args)
    for live in (67, limit - 1, 128):
        lengths.fill_(live)
        table.copy_(table.roll(1, dims=1))
        q.normal_()
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        pos = torch.arange(live, device="cuda")
        for row in range(batch):
            span = slice(row * qlen, (row + 1) * qlen)
            ids = table[row, pos // page].long()
            indexes = ((ids, 0, pos % page) if layout_name == "LBHNC"
                       else (ids, pos % page, 0))
            scores = (q[span].float() @ k[indexes].float().T) * dim ** -0.5
            scores.masked_fill_(pos > pos[-qlen:, None, None], -torch.inf)
            expected = scores.softmax(-1) @ v[indexes].float()
            torch.testing.assert_close(out[span].float(), expected, atol=0.025, rtol=0.025)


@pytest.mark.parametrize("layout_name", ["LBHNC", "LBNHC"])
@pytest.mark.parametrize("batch,limit,width", [(1, 16384, 272), (2, 8191, 129), (4, 4096, 68)])
@pytest.mark.kv_e5m2
@torch.inference_mode()
def test_e5m2_padded_table_short_prefill_graph(monkeypatch, layout_name, batch, limit, width):
    """Padding the block table must not change the bounded vendor prefill path."""
    import vllm._C_stable_libtorch  # noqa: F401
    from hcu_vllm_das.attention import flash_attn

    torch.manual_seed(172)
    device = torch.device("cuda")
    page, dim, blocks = 64, 256, batch * width
    impl = _make_impl(layout_name, dim)
    impl.kv_cache_dtype = "fp8_e5m2"
    impl.model_config = SimpleNamespace(max_model_len=limit)
    packed = _make_packed_cache(
        layout_name=layout_name, num_blocks=blocks, num_heads=1, block_size=page,
        head_size=dim, device=device, dtype=torch.uint8,
    )
    key = torch.randn(blocks * page, 1, dim, device=device, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    scale = torch.ones((), device=device, dtype=torch.float32)
    positions = torch.arange(blocks * page, device=device)
    impl.do_kv_cache_update(SimpleNamespace(_k_scale=scale, _v_scale=scale),
                            key, value, packed, positions)
    k, v = impl._get_kv_cache_views(packed)
    q = torch.randn(batch * 4, 8, dim, device=device, dtype=key.dtype)
    out = torch.empty_like(q)
    cu = torch.arange(batch + 1, dtype=torch.int32, device=device) * 4
    lengths = torch.full((batch,), limit, dtype=torch.int32, device=device)
    table = torch.randperm(blocks, dtype=torch.int32, device=device).view(batch, width)
    vendor = flash_attn._vendor_varlen_func()
    calls = []

    def native(**kw):
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            trimmed = kw["block_table"]
            assert trimmed.shape == (batch, (limit + page - 1) // page)
            assert trimmed.is_contiguous()
            if batch > 1:
                assert trimmed.data_ptr() != table.data_ptr()
        calls.append((capturing, kw["max_seqlen_k"]))
        return vendor(**kw)

    monkeypatch.setattr(flash_attn, "_vendor_varlen_func", lambda: native)
    monkeypatch.setattr(flash_attn, "_run_paged_graph",
                        lambda _: pytest.fail("bounded E5M2 capture fell back to Triton"))

    def run(max_k):
        impl._run_flash_attention(
            q=q, k=k, v=v, out=out, cu_seqlens_q=cu, seqused_k=lengths,
            max_seqlen_q=4, max_seqlen_k=max_k, softmax_scale=dim ** -0.5,
            causal=True, block_table=table, k_descale=scale.expand(batch, 1),
            v_descale=scale.expand(batch, 1),
        )

    for _ in range(3):
        run(limit)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(limit)
    assert calls[-1] == (True, limit)
    # Swap short and cross-page requests, then use the final page in every row.
    for sizes in ((9, 67, 64, 5)[:batch], (67, 9, 65, 128)[:batch],
                  tuple(limit - i for i in range(batch))):
        q.normal_()
        updated = table.roll((1, 1), dims=(0, 1))
        table.copy_(updated)
        lengths.copy_(torch.tensor(sizes, dtype=lengths.dtype, device=device))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(table, updated)
        observed = out.clone()
        out.fill_(float("nan"))
        run(max(sizes))
        assert calls[-1] == (False, max(sizes))
        assert torch.equal(table, updated)
        torch.testing.assert_close(observed, out, atol=0, rtol=0)

        # Share one KV head in the FP32 reference instead of expanding 16K rows.
        for row, length in enumerate(sizes):
            span = slice(row * 4, row * 4 + 4)
            pos = positions[:length]
            slots = updated[row, pos // page].long() * page + pos % page
            keys = _e5m2_round_trip(key[slots, 0]).float()
            values = _e5m2_round_trip(value[slots, 0]).float()
            scores = (q[span].float() @ keys.T) * dim ** -0.5
            scores.masked_fill_(pos > pos[-4:, None, None], -torch.inf)
            expected = scores.softmax(-1) @ values
            torch.testing.assert_close(observed[span].float(), expected, atol=0.025, rtol=0.025)


@pytest.mark.parametrize("layout_name", ["LBHNC", "LBNHC"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
@torch.inference_mode()
def test_d256_mixed_pd_matches_paged_reference(monkeypatch, layout_name, dtype, gather, ragged):
    from hcu_vllm_das.attention.mixed_pd import _plan

    torch.manual_seed(713)
    impl = _make_impl(layout_name, 256)
    impl._prefill_gather_enabled = gather
    impl.num_kv_heads = 2
    impl.scale = 256 ** -0.5
    impl.alibi_slopes = None
    impl.logits_soft_cap = 0.0
    # The ragged case packs 1024 KV tokens but the last tile ends at 1279.
    lengths = torch.tensor([65, 80, 767, 257] if ragged else [65, 80, 68], dtype=torch.int32)
    offsets = torch.tensor([0, 1, 2, 7, 9] if ragged else [0, 1, 2, 7], dtype=torch.int32)
    rows, pages = len(lengths), (int(lengths.max()) + 63) // 64
    table = torch.randperm(rows * pages, device="cuda", dtype=torch.int32).view(rows, pages)
    cache = _make_packed_cache(
        layout_name=layout_name, num_blocks=rows * pages, num_heads=2, block_size=64,
        head_size=256, device=torch.device("cuda"), dtype=dtype,
    )
    cache.normal_()
    key, value = impl._get_kv_cache_write_views(cache)
    query = torch.randn(int(offsets[-1]), 4, 256, device="cuda", dtype=dtype)
    out = torch.full_like(query, -99)
    batch = SimpleNamespace(
        num_actual_tokens=len(query), query_start_loc=offsets.cuda(), max_query_len=5,
        block_table=table, max_seq_len=int(lengths.max()), causal=True, scheduler_metadata=None,
        seq_lens=lengths.cuda(),
        mm_prefix_query_range_tensor=None, rswa_prefix_lens=None, dcp_context_kv_lens=None,
    )
    common = SimpleNamespace(
        num_reqs=rows, query_start_loc_cpu=offsets, seq_lens_cpu_upper_bound=lengths
    )
    batch._hcu_mixed_pd = _plan(common, batch, gather=gather)
    calls = []
    run = impl._run_flash_attention

    def record(**kwargs):
        calls.append((kwargs["max_seqlen_q"], kwargs["max_seqlen_k"]))
        return run(**kwargs)

    monkeypatch.setattr(impl, "_run_flash_attention", record)
    assert impl.forward(None, query, None, None, cache, batch, out) is out
    max_k = int(lengths[2:].max()) if gather else batch.max_seq_len
    assert calls == [(1, batch.max_seq_len), (5, max_k)]
    for row, length in enumerate(lengths.tolist()):
        lo, hi = offsets[row : row + 2].tolist()
        pages = table[row].long()
        expected = _reference_attention(
            query[lo:hi],
            key[pages].flatten(0, 1)[:length],
            value[pages].flatten(0, 1)[:length],
        )
        torch.testing.assert_close(out[lo:hi], expected, atol=0.015, rtol=0.03)
