import asyncio
import ctypes
from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake.glm53_kda_transfer import (
    KDAStateLayout,
    plan_tp2_to_tp1,
    plan_tp_to_tp1,
    state_layout,
)
from tests.runtime_patch.test_hcu_mooncake_contract import _mamba_worker, _metadata, _worker, mooncake
from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake.glm53_kda_transfer import plan_attention_blocks


@pytest.mark.parametrize("tokens", [34, 35, 2303, 2304, 2305, 4479, 4480, 4481, 8832, 8833, 16418, 100000, 102400])
@pytest.mark.parametrize("cached_pages", [0, 1])
@pytest.mark.parametrize("local_ratio", [35, 18])
def test_attention_page_geometry_is_independent_on_each_peer(tokens, cached_pages, local_ratio):
    local_page_tokens = local_ratio * 128
    local_pages = (tokens + local_page_tokens - 1) // local_page_tokens
    remote_pages = (tokens + 8831) // 8832
    cached_pages = min(cached_pages, remote_pages)
    local = list(range(2, 2 + local_pages))
    remote = list(range(8, 8 + remote_pages))[cached_pages:]
    source, destination = plan_attention_blocks(
        local, remote, local_ratio=local_ratio, remote_ratio=69,
        kernel_block_size=128, prefill_tokens=tokens,
    )
    first = cached_pages * 69
    last = (tokens + 127) // 128
    assert len(source) == len(destination) == max(0, last - first)
    for position, source_block, destination_block in zip(range(first, last), source, destination):
        assert source_block == local[position // local_ratio] * local_ratio + position % local_ratio
        assert destination_block == remote[position // 69 - cached_pages] * 69 + position % 69


@pytest.mark.parametrize("arguments", [
    {"local_ratio": 0}, {"remote_ratio": -1}, {"kernel_block_size": True},
    {"prefill_tokens": 0}, {"local_blocks": []},
    {"remote_blocks": [1, 2]}, {"local_blocks": [0]},
])
def test_attention_page_plan_rejects_unproven_geometry(arguments):
    parameters = dict(local_blocks=[1], remote_blocks=[2], local_ratio=35,
                      remote_ratio=69, kernel_block_size=128, prefill_tokens=35)
    parameters.update(arguments)
    with pytest.raises(ValueError):
        plan_attention_blocks(**parameters)


@pytest.mark.parametrize("tokens,cached_pages", [(35, 0), (16418, 0), (16418, 1), (100000, 5)])
@pytest.mark.parametrize("producer_tp_size", [2, 4])
def test_real_transfer_planner_copies_attention_to_consumer_geometry(mooncake, tokens, cached_pages, producer_tp_size):
    worker = _worker(mooncake, blocks_first=True, tp_size=producer_tp_size, tp_rank=0)
    worker.block_size = 128
    local_ratio = 35 if producer_tp_size == 2 else 18
    local_page_tokens = local_ratio * worker.block_size
    worker._physical_blocks_per_logical_kv_block = local_ratio
    worker.glm53_kda_layouts = {"state": {}}
    worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(
        kv_cache_spec=mooncake.FullAttentionSpec(block_size=local_page_tokens, num_kv_heads=1,
                                               head_size=8, dtype=torch.float16))])
    local_pages = (tokens + local_page_tokens - 1) // local_page_tokens
    remote_pages = (tokens + 8831) // 8832
    local = list(range(2, local_pages + 2))
    remote = list(range(4, remote_pages + 4))[cached_pages:]
    source_buffer = torch.arange((local_pages + 4) * local_ratio, dtype=torch.int64)
    destination_buffer = torch.full(((remote_pages + 6) * 69,), -1, dtype=torch.int64)
    source_region = mooncake.TransferRegion("attention", 0, source_buffer.data_ptr(), 8, 8,
                                            num_blocks=source_buffer.numel())
    destination_region = mooncake.TransferRegion("attention", 0, destination_buffer.data_ptr(), 8, 8,
                                                 num_blocks=destination_buffer.numel())
    metadata = _metadata(mooncake, remote_tp_size=1, req_blocks={"d": ("x", [remote])},
                         glm53_physical_blocks_per_logical=69, glm53_kernel_block_size=128,
                         glm53_prefill_tokens={"d": tokens})
    send = mooncake.SendBlockMeta("p", "x", [local], asyncio.Event(), prefill_tokens=tokens)
    source, destination, lengths, errors, message = asyncio.run(worker._build_transfer_params(
        [("d", send)], metadata, [source_region], [destination_region]))
    assert errors == [] and message is None
    for source_ptr, destination_ptr, length in zip(source, destination, lengths):
        ctypes.memmove(destination_ptr, source_ptr, length)
    expected = torch.full_like(destination_buffer, -1)
    for position in range(cached_pages * 69, (tokens + 127) // 128):
        expected[remote[position // 69 - cached_pages] * 69 + position % 69] = local[position // local_ratio] * local_ratio + position % local_ratio
    assert torch.equal(destination_buffer, expected)


def layout(heads=32, conv_layout="SD"):
    return KDAStateLayout(1, conv_layout, heads, 128, 6,
                          "torch.bfloat16", "torch.float32")


@pytest.mark.parametrize("conv_layout", ["SD", "DS"])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("producer_tp_size", [2, 4])
def test_component_transfer_matches_golden_bytes(mooncake, conv_layout, padded, wrapped, producer_tp_size):
    name = "model.layers.0.self_attn"

    def make_worker(heads, tp_size, tp_rank=0):
        state = layout(heads, conv_layout)
        conv_shape = (6, 3 * state.channels)
        if conv_layout == "DS":
            conv_shape = conv_shape[::-1]
        spec = mooncake.MambaSpec(
            block_size=16, shapes=(conv_shape, (heads, 128, 128)),
            dtypes=(torch.bfloat16, torch.float32),
            page_size_padded=state.payload_bytes + (64 if padded else 0),
        )
        worker, cache = _mamba_worker(mooncake, name, spec, tp_size=tp_size,
                                     tp_rank=tp_rank, wrapped=wrapped, kernel_ratio=17)
        worker.glm53_kda_layouts = {name: state_layout(spec.shapes, spec.dtypes, conv_layout)}
        worker.glm53_kda_tp2_to_tp1 = producer_tp_size == 2
        worker.glm53_kda_tp4_to_tp1 = producer_tp_size == 4
        return worker, cache, state, spec

    consumer, d_cache, remote, d_spec = make_worker(64, 1)
    metadata = _metadata(
        mooncake, remote_tp_size=1, remote_tp_rank=0,
        req_blocks={"d": ("x", [[mooncake.NULL_BLOCK_ID, 3]])},
        kv_caches_base_addr=consumer.kv_caches_base_addr,
        block_lens=consumer.block_len_per_layer,
        kv_block_lens=consumer.kv_block_len_per_layer,
        registered_layer_names=consumer.registered_layer_names,
        registered_layer_indices=consumer.registered_layer_indices,
        registered_group_indices=consumer.registered_group_indices,
        num_blocks_per_layer=consumer.num_blocks_per_layer,
        glm53_kda_tp2_to_tp1=producer_tp_size == 2, glm53_kda_layouts=consumer.glm53_kda_layouts,
        glm53_kda_tp4_to_tp1=producer_tp_size == 4,
    )
    metadata = msgspec.msgpack.decode(msgspec.msgpack.encode(metadata), type=mooncake.MooncakeXferMetadata)

    def regions(worker):
        return worker._get_transfer_regions(
            worker.kv_caches_base_addr, worker.block_len_per_layer,
            worker.kv_block_len_per_layer, worker.registered_layer_names,
            worker.registered_layer_indices, worker.registered_group_indices,
            num_blocks_per_layer=worker.num_blocks_per_layer,
        )

    conv_parts, recurrent_parts, destination_ranges = [], [], []
    for rank in range(producer_tp_size):
        producer, p_cache, local, p_spec = make_worker(64 // producer_tp_size, producer_tp_size, rank)
        conv = (torch.arange(3 * local.channels * 6).reshape(p_spec.shapes[0]) % 97 + rank * 100).to(torch.bfloat16)
        recurrent = torch.full((local.heads, 128, 128), 11.25 + rank, dtype=torch.float32)
        source_bytes = torch.cat((conv.flatten().view(torch.int8), recurrent.flatten().view(torch.int8)))
        ctypes.memmove(producer.kv_caches_base_addr[0] + 2 * p_spec.page_size_bytes,
                       source_bytes.data_ptr(), source_bytes.numel())
        producer._validate_glm53_kda_hetero(metadata)
        send = mooncake.SendBlockMeta(p_req_id="p", transfer_id="x",
                                     local_block_ids=[[mooncake.NULL_BLOCK_ID, 2]], ready=asyncio.Event())
        source, destination, lengths, errors, message = asyncio.run(
            producer._build_transfer_params([("d", send)], metadata, regions(producer), regions(consumer)))
        assert errors == [] and message is None
        assert len(lengths) == (19 if conv_layout == "SD" else 4)
        for source_ptr, destination_ptr, length in zip(source, destination, lengths):
            destination_ranges.append((destination_ptr, destination_ptr + length))
            ctypes.memmove(destination_ptr, source_ptr, length)
        conv_parts.append(conv)
        recurrent_parts.append(recurrent)
    axis = 1 if conv_layout == "SD" else 0
    components = [torch.chunk(part, 3, dim=axis) for part in conv_parts]
    golden_conv = torch.cat([torch.cat([part[component] for part in components], dim=axis)
                             for component in range(3)], dim=axis)
    golden_state = torch.cat(recurrent_parts, dim=0)
    golden_bytes = torch.cat((golden_conv.flatten().view(torch.int8), golden_state.flatten().view(torch.int8)))
    actual = ctypes.string_at(consumer.kv_caches_base_addr[0] + 3 * d_spec.page_size_bytes, remote.payload_bytes)
    assert actual == golden_bytes.numpy().tobytes()
    destination_ranges.sort()
    assert all(first[1] <= second[0] for first, second in zip(destination_ranges, destination_ranges[1:]))
    assert sum(end - start for start, end in destination_ranges) == remote.payload_bytes
    base = consumer.kv_caches_base_addr[0]
    for page in range(3):
        assert not any(ctypes.string_at(base + page * d_spec.page_size_bytes, d_spec.page_size_bytes))
    assert not any(ctypes.string_at(base + 3 * d_spec.page_size_bytes + remote.payload_bytes,
                                   d_spec.page_size_bytes - remote.payload_bytes))


@pytest.mark.parametrize("field,value", [("version", 2), ("heads", 0), ("head_dim", -1),
    ("conv_width", True), ("conv_dtype", "torch.float8_e4m3fn"),
    ("recurrent_dtype", "torch.bfloat16"), ("conv_layout", "unknown")])
def test_invalid_layout_is_rejected(field, value):
    local, remote = layout(), layout(64)
    metadata = local.metadata()
    metadata[field] = value
    with pytest.raises(ValueError):
        plan_tp2_to_tp1(metadata, remote.metadata(), tp_rank=0,
                       local_payload=local.payload_bytes, remote_payload=remote.payload_bytes)


@pytest.mark.parametrize("remote_layout,rank,payload_delta", [("DS", 0, 0), ("SD", 2, 0), ("SD", 0, 64)])
def test_layout_rank_and_payload_mismatch_is_rejected(remote_layout, rank, payload_delta):
    local, remote = layout(), layout(64, remote_layout)
    with pytest.raises(ValueError):
        plan_tp2_to_tp1(local.metadata(), remote.metadata(), tp_rank=rank,
                       local_payload=local.payload_bytes + payload_delta,
                       remote_payload=remote.payload_bytes)


@pytest.mark.parametrize("producer_tp_size", [2, 4])
def test_completion_waits_for_all_producer_shards(mooncake, producer_tp_size):
    worker = object.__new__(mooncake.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.finished_recving_reqs = set()
    worker._kv_load_error = None
    worker.tp_rank = 0
    pull = mooncake.PullReqMeta("d", "x", [[1]], "engine", "bootstrap", pull_tasks_count=producer_tp_size)
    response = mooncake.MooncakeXferResponse(status=mooncake.MooncakeXferResponseStatus.FINISH, ok_reqs=["d"])
    for rank in range(producer_tp_size - 1):
        worker.process_pulling_result(response, {"d": pull})
        assert worker.finished_recving_reqs == set()
    worker.process_pulling_result(response, {"d": pull})
    assert worker.finished_recving_reqs == {"d"}


@pytest.mark.parametrize("consumer,tp,pcp,dp,expected", [
    (False, 2, 4, 1, True), (True, 1, 1, 8, True),
    (False, 4, 2, 1, False), (False, 2, 1, 1, False), (True, 2, 1, 4, False)])
@pytest.mark.parametrize("frozen,local", [(False, "1"), (True, "0"), (None, "0"), (None, "1")])
def test_capability_is_limited_to_requested_topology(
    mooncake, monkeypatch, consumer, tp, pcp, dp, expected, frozen, local,
):
    monkeypatch.setenv("VLLM_HCU_GLM53_KDA_CP_HEAD_SHARD", local)
    worker = object.__new__(mooncake.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Glm5NextForConditionalGeneration"]),
        hf_text_config=SimpleNamespace(linear_num_heads=64, linear_head_dim=128,
                                       linear_conv_kernel_dim=4),
    )
    worker.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp, data_parallel_size=dp,
                                        data_parallel_size_local=dp, decode_context_parallel_size=1, pipeline_parallel_size=1),
        speculative_config=SimpleNamespace(num_speculative_tokens=3))
    worker.is_kv_consumer = consumer
    worker.tp_size = tp
    if frozen is not None:
        worker.vllm_config.additional_config = {"hcu": {"glm53_kda_cp_head_shard": frozen}}
    enabled = not (frozen if frozen is not None else local == "1")
    assert worker._glm53_kda_transfer_supported() is (expected and enabled)
    expected_tp4 = (consumer, tp, pcp, dp) in ((False, 4, 2, 1), (True, 1, 1, 8))
    assert worker._glm53_kda_transfer_supported(4) is (expected_tp4 and enabled)
    assert worker._glm53_kda_transfer_supported(8) is False


@pytest.mark.parametrize("conv_dtype,width", [
    (torch.float32, 6), (torch.bfloat16, 5), (torch.bfloat16, 6),
])
@pytest.mark.parametrize("verify", [False, True])
def test_same_tp_registration_survives_unsupported_state(mooncake, monkeypatch, conv_dtype, width, verify):
    from vllm.model_executor.layers.mamba import mamba_utils

    monkeypatch.setattr(mamba_utils, "get_conv_state_layout", lambda: "SD")
    env = "VLLM_HCU_GLM53_KDA_TRANSFER_VERIFY_DIR"
    if verify:
        monkeypatch.setenv(env, "diagnostic-only")
    else:
        monkeypatch.delenv(env, raising=False)
    worker = _worker(mooncake, blocks_first=False, tp_size=1)
    worker._has_mamba = True
    worker.block_size = 128
    worker._glm53_kda_transfer_supported = lambda producer_tp_size=2: True
    caches = {}
    specs = []
    for i, (dtype, size) in enumerate(((torch.bfloat16, 6), (conv_dtype, width))):
        name = f"model.layers.{i}.self_attn"
        spec = mooncake.MambaSpec(
            block_size=128, shapes=((size, 3 * 64 * 128), (64, 128, 128)),
            dtypes=(dtype, torch.float32),
        )
        worker._layer_specs[name] = spec
        worker._layer_group_indices[name] = i
        specs.append(SimpleNamespace(kv_cache_spec=spec))
        caches[name] = torch.zeros((2, 1, 1, spec.page_size_bytes), dtype=torch.int8)
    worker.kv_cache_config = SimpleNamespace(kv_cache_groups=specs)
    worker.register_kv_caches(caches)
    assert worker.registered_layer_names == list(caches)
    assert worker.kv_block_len_per_layer == [g.kv_cache_spec.state_content_size_bytes for g in specs]
    supported = conv_dtype == torch.bfloat16 and width == 6
    assert worker.glm53_kda_tp2_to_tp1 is supported
    assert worker.glm53_kda_tp4_to_tp1 is supported
    expected = set(caches) if supported else set()
    assert set(worker.glm53_kda_layouts) == expected
    assert set(worker._glm53_kda_verify_caches) == (expected if verify else set())
    monkeypatch.setenv(env, "changed-after-registration")
    assert worker._glm53_kda_verify_dir == ("diagnostic-only" if verify else None)
    if not verify and supported:
        worker._verify_glm53_kda_page("P", "d", name, 1, 1, [(0, [(0, 0, 4)])])
    regions = worker._get_transfer_regions(
        worker.kv_caches_base_addr, worker.block_len_per_layer, worker.kv_block_len_per_layer,
        worker.registered_layer_names, worker.registered_layer_indices,
        worker.registered_group_indices, num_blocks_per_layer=worker.num_blocks_per_layer,
    )
    peer = _metadata(mooncake, remote_tp_size=1, req_blocks={"d": ("x", [[1], [1]])})
    send = mooncake.SendBlockMeta("p", "x", [[1], [1]], asyncio.Event())
    _, _, lengths, errors, message = asyncio.run(
        worker._build_transfer_params([("d", send)], peer, regions, regions)
    )
    assert not errors and message is None
    assert lengths == worker.kv_block_len_per_layer


@pytest.mark.parametrize("mutate", [
    "old_consumer", "old_producer", "reverse", "layer_set", "payload", "layout",
    "extra_attention", "ambiguous_tp",
])
@pytest.mark.parametrize("producer_tp_size", [2, 4])
def test_unnegotiated_or_inconsistent_state_transfer_remains_blocked(mooncake, mutate, producer_tp_size):
    worker = object.__new__(mooncake.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.block_size = 128
    worker._physical_blocks_per_logical_kv_block = 1
    worker.tp_size = producer_tp_size
    worker.tp_rank = 0
    worker.glm53_kda_tp2_to_tp1 = True
    worker.glm53_kda_tp4_to_tp1 = producer_tp_size == 4
    local = layout(64 // producer_tp_size)
    worker.glm53_kda_layouts = {"layer": local.metadata()}
    worker.registered_layer_names = ["layer"]
    worker.kv_block_len_per_layer = [local.payload_bytes]
    metadata = _metadata(mooncake, remote_tp_size=1, remote_tp_rank=0,
                         registered_layer_names=["layer"], kv_block_lens=[layout(64).payload_bytes],
                         glm53_kda_tp2_to_tp1=producer_tp_size == 2,
                         glm53_kda_tp4_to_tp1=producer_tp_size == 4,
                         glm53_kda_layouts={"layer": layout(64).metadata()})
    capability = f"glm53_kda_tp{producer_tp_size}_to_tp1"
    if mutate == "old_consumer":
        setattr(metadata, capability, False)
    elif mutate == "old_producer":
        setattr(worker, capability, False)
    elif mutate == "reverse":
        worker.tp_size, metadata.remote_tp_size = 1, 2
    elif mutate == "layer_set":
        metadata.glm53_kda_layouts = {}
    elif mutate == "extra_attention":
        metadata.registered_layer_names.append("attention")
        metadata.kv_block_lens.append(128)
    elif mutate == "ambiguous_tp":
        metadata.glm53_kda_tp2_to_tp1 = metadata.glm53_kda_tp4_to_tp1 = True
    elif mutate == "payload":
        metadata.kv_block_lens[0] += 64
    else:
        metadata.glm53_kda_layouts["layer"]["conv_layout"] = "DS"
    with pytest.raises(ValueError):
        worker._validate_glm53_kda_hetero(metadata)


@pytest.mark.parametrize("producer_tp_size,failed_rank", [(2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3)])
def test_one_failed_shard_never_releases_request_for_decode(mooncake, producer_tp_size, failed_rank):
    worker = object.__new__(mooncake.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.finished_recving_reqs = set()
    worker._kv_load_error = None
    worker.tp_rank = 0
    pull = mooncake.PullReqMeta("d", "x", [[1]], "engine", "bootstrap", pull_tasks_count=producer_tp_size)
    failure = mooncake.MooncakeXferResponse(status=mooncake.MooncakeXferResponseStatus.ERROR,
                                          err_reqs=["d"], err_msg="test failure")
    success = mooncake.MooncakeXferResponse(status=mooncake.MooncakeXferResponseStatus.FINISH, ok_reqs=["d"])
    for rank in range(producer_tp_size):
        worker.process_pulling_result(failure if rank == failed_rank else success, {"d": pull})
    assert worker.finished_recving_reqs == set()
    assert "test failure" in worker._kv_load_error


@pytest.mark.parametrize("producer_tp_size,rank", [(1, 0), (3, 0), (8, 0), (True, 0), (4, -1), (4, 4)])
def test_tp4_planner_rejects_unsupported_groups_and_ranks(producer_tp_size, rank):
    local, remote = layout(16), layout(64)
    with pytest.raises(ValueError):
        plan_tp_to_tp1(local.metadata(), remote.metadata(), producer_tp_size=producer_tp_size,
                       tp_rank=rank, local_payload=local.payload_bytes, remote_payload=remote.payload_bytes)


@pytest.mark.parametrize("producer_tp_size", [1, 2, 4])
@pytest.mark.parametrize("blocks", [[], [[]], [[0, 1]]])
def test_consumer_digests_use_actual_producer_tp(mooncake, monkeypatch, tmp_path, producer_tp_size, blocks):
    import hashlib
    import json

    worker = object.__new__(mooncake.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.finished_recving_reqs = set()
    worker._kv_load_error = None
    worker.glm53_kda_tp2_to_tp1 = True
    worker.glm53_kda_tp4_to_tp1 = True
    worker.dp_rank = worker.tp_rank = 0
    # A second bootstrap response arrived while the first pull was in flight.
    worker._tp_size = {"engine": 4 if producer_tp_size == 1 else 1}
    remote = layout(64)
    worker.glm53_kda_layouts = {"layer": remote.metadata()}
    worker.registered_layer_names = ["layer"]
    worker.kv_block_len_per_layer = [remote.payload_bytes]
    worker._layer_group_indices = {"layer": 0}
    page = torch.randint(256, (remote.payload_bytes,), dtype=torch.uint8)
    worker._glm53_kda_verify_caches = {"layer": page.expand(2, -1)}
    worker._glm53_kda_verify_dir = str(tmp_path)
    reads = []
    cpu = torch.Tensor.cpu

    def read(tensor):
        reads.append(tensor.numel())
        return cpu(tensor)

    monkeypatch.setattr(torch.Tensor, "cpu", read)
    monkeypatch.delenv("VLLM_HCU_GLM53_KDA_TRANSFER_VERIFY_DIR", raising=False)
    pull = mooncake.PullReqMeta("d", "x", blocks, "engine", "bootstrap",
                                pull_tasks_count=producer_tp_size, producer_tp_size=producer_tp_size)
    response = mooncake.MooncakeXferResponse(status=mooncake.MooncakeXferResponseStatus.FINISH, ok_reqs=["d"])
    for rank in range(producer_tp_size - 1):
        worker.process_pulling_result(response, {"d": pull})
        assert not reads
    worker.process_pulling_result(response, {"d": pull})
    assert worker.finished_recving_reqs == ({"d"} if any(blocks) else set())
    assert pull.pull_tasks_count == 0
    assert worker._kv_load_error is None
    output = tmp_path / "D.dp0.tp0.jsonl"
    if producer_tp_size == 1 or not any(blocks):
        assert not reads and not output.exists()
        return
    assert reads == [remote.payload_bytes]
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert {record["producer_tp_rank"] for record in records} == set(range(producer_tp_size))
    assert sum(record["length"] for record in records) == remote.payload_bytes
    for record in records:
        assert record["destination_block"] == 1
        offset = record["destination_offset"]
        segment = page[offset:offset + record["length"]].numpy().tobytes()
        assert record["sha256"] == hashlib.sha256(segment).hexdigest()


@pytest.mark.parametrize("producer_tp_size", [2, 4])
def test_replicated_pcp_receives_all_tp_shards_from_pcp_zero(mooncake, producer_tp_size):
    worker = _worker(mooncake, blocks_first=True, tp_size=1, tp_rank=0)
    worker.glm53_kda_tp2_to_tp1 = worker.glm53_kda_tp4_to_tp1 = True
    worker.pp_rank, worker.pp_size = 0, 1
    pcp_size = 8 // producer_tp_size
    workers = {rank * pcp_size: {0: f"producer-{rank}"} for rank in range(producer_tp_size)}
    agent = mooncake.HCUEngineEntry("engine", workers, pcp_size=pcp_size)
    calls = []

    async def receive(address, pull_metas):
        calls.append(address)

    worker.receive_kv_from_single_worker = receive
    pull = mooncake.PullReqMeta("d", "x", [[1]], "engine", "bootstrap")

    async def run():
        worker.receive_kv(agent, {"d": pull})
        await asyncio.sleep(0)

    asyncio.run(run())
    assert calls == [f"producer-{rank}" for rank in range(producer_tp_size)]
    assert pull.pull_tasks_count == producer_tp_size


def _pull_receiver(mooncake, monkeypatch, producer_tp_size):
    from contextlib import nullcontext
    from unittest.mock import AsyncMock, MagicMock

    worker = _worker(mooncake, blocks_first=True, tp_size=1)
    worker.glm53_kda_tp2_to_tp1 = worker.glm53_kda_tp4_to_tp1 = True
    worker.hostname, worker.rpc_port, worker.block_size = "host", 1234, 128
    worker.kv_caches_base_addr = worker.block_len_per_layer = worker.kv_block_len_per_layer = []
    worker.registered_layer_names = worker.registered_layer_indices = []
    worker.registered_group_indices = worker.num_blocks_per_layer = []
    worker.async_zmq_ctx = MagicMock()
    worker.xfer_stats = MagicMock()
    worker._encoder = msgspec.msgpack.Encoder()
    worker._xfer_resp_decoder = msgspec.msgpack.Decoder(type=mooncake.MooncakeXferResponse)
    socket = MagicMock()
    socket.send = AsyncMock()
    socket.recv = AsyncMock()
    monkeypatch.setattr(mooncake, "make_zmq_socket", MagicMock(return_value=nullcontext(socket)))
    return worker, socket


@pytest.mark.parametrize("producer_tp", [2, 4])
@pytest.mark.parametrize("page_tokens", [32, 64])
@pytest.mark.parametrize("producer_layout,consumer_layout", [
    ("normal", "normal"), ("preshuffle", "preshuffle"),
    ("normal", "preshuffle"), ("preshuffle", "normal"),
    ("normal", "legacy"), ("unknown", "unknown"),
])
def test_indexer_encoding_checked_before_heterogeneous_write(
    mooncake, monkeypatch, producer_tp, page_tokens, producer_layout, consumer_layout,
):
    import sys
    from vllm.model_executor.layers.mamba import mamba_utils
    from vllm_hcu.patch.worker.core_fix import patch_glm5next_channel_fp8 as glm_patch

    monkeypatch.setattr(mamba_utils, "get_conv_state_layout", lambda: "SD")
    monkeypatch.delenv("VLLM_HCU_GLM53_KDA_TRANSFER_VERIFY_DIR", raising=False)
    state = "model.layers.0.self_attn"
    indexer = "model.layers.1.self_attn.indexer.k_cache"

    def register(worker, ratio, encoding):
        # Both peers have identical page lengths for either encoding.
        worker._has_mamba = True
        worker.block_size = 128
        worker._physical_blocks_per_logical_kv_block = ratio
        worker._glm53_kda_transfer_supported = lambda producer_tp_size=2: producer_tp_size == producer_tp
        heads = 64 // worker.tp_size
        specs = [
            mooncake.MambaSpec(
                block_size=128 * ratio, shapes=((6, 3 * heads * 128), (heads, 128, 128)),
                dtypes=(torch.bfloat16, torch.float32),
            ),
            mooncake.MLAAttentionSpec(
                block_size=128 * ratio, num_kv_heads=1, head_size=132,
                tokens_per_state=128 // page_tokens, dtype=torch.uint8,
            ),
        ]
        worker._layer_specs = dict(zip([state, indexer], specs))
        worker._layer_group_indices = {state: 0, indexer: 1}
        worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=spec) for spec in specs
        ])
        cache = torch.empty(2 * ratio, 1, 1, specs[1].page_size_bytes // ratio, dtype=torch.uint8)
        cache[ratio].zero_()
        kpool = SimpleNamespace()
        if encoding != "unknown":
            kpool._vllm_hcu_indexer_kcache_layout = encoding
        monkeypatch.setitem(sys.modules, glm_patch.KPOOL_MODULE, kpool)
        worker.register_kv_caches({
            state: torch.empty(2, 1, 1, specs[0].page_size_bytes, dtype=torch.uint8),
            indexer: cache,
        })
        assert worker.glm53_indexer_kcache_layout == encoding
        return cache[ratio]

    producer = _worker(mooncake, blocks_first=True, use_mla=True, tp_size=producer_tp)
    consumer, socket = _pull_receiver(mooncake, monkeypatch, producer_tp)
    source = register(producer, 18 if producer_tp == 4 else 35, producer_layout)
    destination = register(consumer, 69, consumer_layout)
    # Slot 1, channel 0 is at byte 128 in token-major order and 16 in
    # 16 x 16 tiled order. Identical page lengths cannot distinguish them.
    source.flatten()[128 if producer_layout == "normal" else 16] = 17
    producer.finished_sending_reqs = set()
    producer._encoder = msgspec.msgpack.Encoder()
    producer._sender_executor = None
    hold = mooncake.SendBlockMeta("p", "x", [[1], [1]], asyncio.Event(), prefill_tokens=128)
    hold.ready.set()
    producer.reqs_need_send = {"x": hold}
    writes, replies = [], []

    def submit(executor, fn, session, sources, destinations, lengths):
        writes.extend(destinations)
        for src, dst, length in zip(sources, destinations, lengths):
            if dst == destination.data_ptr():
                assert src == source.data_ptr() and length == source.numel()
                destination.copy_(source)
        future = asyncio.get_running_loop().create_future()
        future.set_result(0)
        return future

    async def reply(parts):
        replies.append(consumer._xfer_resp_decoder.decode(parts[1]))
        socket.recv.return_value = parts[1]

    async def send(data):
        meta = msgspec.msgpack.decode(data, type=mooncake.MooncakeXferMetadata)
        # Old producers only inspect these flags and must reject this request.
        assert not meta.glm53_kda_tp2_to_tp1 and not meta.glm53_kda_tp4_to_tp1
        assert meta.glm53_indexer_producer_tp == producer_tp
        if consumer_layout == "legacy":
            meta.glm53_indexer_kcache_layout = ""
            meta.glm53_indexer_producer_tp = 0
            setattr(meta, f"glm53_kda_tp{producer_tp}_to_tp1", True)
        await producer.send_kv_to_decode(b"id", SimpleNamespace(send_multipart=reply), meta)

    socket.send.side_effect = send
    producer.sender_loop = SimpleNamespace(run_in_executor=submit)
    pull = mooncake.PullReqMeta("d", "x", [[1], [1]], "engine", "bootstrap",
                                pull_tasks_count=producer_tp, prefill_tokens=128, producer_tp_size=producer_tp)
    asyncio.run(consumer.receive_kv_from_single_worker("endpoint", {"d": pull}))
    assert len(replies) == 1
    if producer_layout == consumer_layout and producer_layout != "unknown":
        assert replies[0].ok_reqs == ["d"] and writes
        assert torch.equal(destination, source)
        assert destination.flatten()[128 if consumer_layout == "normal" else 16] == 17
        assert pull.pull_tasks_count == producer_tp - 1 and consumer._kv_load_error is None
    else:
        assert not writes and not destination.any() and not replies[0].ok_reqs
        assert "indexer K-cache layout" in replies[0].err_msg
        assert pull.pull_tasks_count == producer_tp and consumer._kv_load_error
        assert not consumer.finished_recving_reqs and not producer.finished_sending_reqs


@pytest.mark.parametrize("producer_tp_size", [1, 2, 4])
def test_pull_advertises_only_the_selected_producer_width(mooncake, monkeypatch, producer_tp_size):
    worker, socket = _pull_receiver(mooncake, monkeypatch, producer_tp_size)
    worker.pp_size = 1
    pcp = 2 if producer_tp_size == 4 else 4
    workers = {rank * pcp: {0: f"p{rank}"} for rank in range(producer_tp_size)}
    agent = mooncake.HCUEngineEntry("engine", workers, pcp_size=pcp)
    if producer_tp_size == 1:
        worker.glm53_indexer_kcache_layout = "normal"
    response = mooncake.MooncakeXferResponse(status=mooncake.MooncakeXferResponseStatus.FINISH, ok_reqs=["d"])
    socket.recv.return_value = msgspec.msgpack.encode(response)
    pull = mooncake.PullReqMeta("d", "x", [[1]], "engine", "bootstrap")

    async def run():
        worker.receive_kv(agent, {"d": pull})
        # The socket must advertise the selected width, not a later directory snapshot.
        other_size = 4 if producer_tp_size == 1 else 1
        agent.worker_addr.clear()
        agent.worker_addr.update({rank * pcp: {0: f"new-{rank}"} for rank in range(other_size)})
        await asyncio.sleep(0)

    asyncio.run(run())
    assert worker.finished_recving_reqs == {"d"} and not worker._kv_load_error
    assert socket.send.await_count == producer_tp_size
    for call in socket.send.await_args_list:
        meta = msgspec.msgpack.decode(call.args[0], type=mooncake.MooncakeXferMetadata)
        assert meta.glm53_kda_tp2_to_tp1 is (producer_tp_size == 2)
        assert meta.glm53_kda_tp4_to_tp1 is (producer_tp_size == 4)
        assert not meta.glm53_indexer_producer_tp and not meta.glm53_indexer_kcache_layout


@pytest.mark.parametrize("engine,width", [("engine", 0), ("engine", 4), ("other", 2)])
def test_reject_missing_or_mixed_pull_topology(mooncake, monkeypatch, engine, width):
    worker, socket = _pull_receiver(mooncake, monkeypatch, 2)
    pulls = {
        "a": mooncake.PullReqMeta("a", "x", [], engine, "bootstrap", producer_tp_size=width),
        "b": mooncake.PullReqMeta("b", "y", [], "engine", "bootstrap", producer_tp_size=2),
    }
    asyncio.run(worker.receive_kv_from_single_worker("p0", pulls))
    socket.send.assert_not_awaited()
    assert "pull topology" in worker._kv_load_error and not worker.finished_recving_reqs


@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize("indexer_layout", ["", "normal"])
def test_release_ack_required_only_for_negotiated_kda(mooncake, monkeypatch, width, indexer_layout):
    worker, socket = _pull_receiver(mooncake, monkeypatch, width)
    worker.glm53_indexer_kcache_layout = indexer_layout
    pulls = {
        rid: mooncake.PullReqMeta(rid, "x", blocks, "engine", "bootstrap",
                                  pull_tasks_count=width, producer_tp_size=width)
        for rid, blocks in (("release", [[]]), ("live", [[1]]))
    }
    socket.recv.return_value = msgspec.msgpack.encode(mooncake.MooncakeXferResponse(
        status=mooncake.MooncakeXferResponseStatus.FINISH, ok_reqs=["live"],
    ))
    asyncio.run(worker.receive_kv_from_single_worker("p0", pulls))
    if width == 1:
        assert asyncio.run(worker.fetch_finished_recving_reqs()) == {"live"}
    else:
        with pytest.raises(RuntimeError, match="missing request IDs.*release"):
            asyncio.run(worker.fetch_finished_recving_reqs())
        assert pulls["live"].pull_tasks_count == width


@pytest.mark.parametrize("last_ids", [["a", "b"], ["b", "b"], ["unknown"], []])
def test_peer_must_ack_each_request_once(mooncake, monkeypatch, last_ids):
    worker, socket = _pull_receiver(mooncake, monkeypatch, 2)
    pulls = {key: mooncake.PullReqMeta(key, key, [], "engine", "bootstrap", pull_tasks_count=2, producer_tp_size=2)
             for key in ("a", "b")}
    status = mooncake.MooncakeXferResponseStatus
    socket.recv.side_effect = [
        msgspec.msgpack.encode(mooncake.MooncakeXferResponse(status=status.CONTINUE, ok_reqs=["a"])),
        msgspec.msgpack.encode(mooncake.MooncakeXferResponse(status=status.FINISH, ok_reqs=last_ids)),
    ]
    asyncio.run(worker.receive_kv_from_single_worker("p0", pulls))
    assert [pull.pull_tasks_count for pull in pulls.values()] == [1, 2]
    assert not worker.finished_recving_reqs
    with pytest.raises(RuntimeError, match="Duplicate|missing"):
        asyncio.run(worker.fetch_finished_recving_reqs())
    worker.xfer_stats.record_failed_recv.assert_called_once()


def test_two_peers_can_ack_the_same_requests_in_different_orders(mooncake, monkeypatch):
    worker, socket = _pull_receiver(mooncake, monkeypatch, 2)
    pulls = {key: mooncake.PullReqMeta(key, key, [[i]], "engine", "bootstrap", pull_tasks_count=2, producer_tp_size=2)
             for i, key in enumerate(("a", "b"), start=1)}
    status = mooncake.MooncakeXferResponseStatus
    socket.recv.side_effect = [
        msgspec.msgpack.encode(mooncake.MooncakeXferResponse(status=state, ok_reqs=[key]))
        for order in ("ab", "ba") for state, key in zip((status.CONTINUE, status.FINISH), order)
    ]

    async def run():
        await worker.receive_kv_from_single_worker("p0", pulls)
        assert not await worker.fetch_finished_recving_reqs()
        await worker.receive_kv_from_single_worker("p1", pulls)
        assert await worker.fetch_finished_recving_reqs() == {"a", "b"}

    asyncio.run(run())


@pytest.mark.parametrize("ranks", [(0, 2), (0, 2, 4), (0, 2, 4, 6)])
def test_incomplete_tp4_fanout_cannot_release_partial_state(mooncake, ranks):
    worker = _worker(mooncake, blocks_first=True, tp_size=1)
    worker.pp_rank, worker.pp_size = 0, 1
    worker.glm53_kda_tp2_to_tp1 = worker.glm53_kda_tp4_to_tp1 = True
    # A complete rank list with a repeated endpoint also misses a shard.
    workers = {rank: {0: f"worker-{rank % 6}"} for rank in ranks}
    agent = mooncake.HCUEngineEntry("engine", workers, pcp_size=2)
    calls = []

    async def receive(address, pulls):
        calls.append(address)

    worker.receive_kv_from_single_worker = receive
    pull = mooncake.PullReqMeta("d", "x", [[1]], "engine", "bootstrap")

    async def run():
        worker.receive_kv(agent, {"d": pull})
        await asyncio.sleep(0)
        assert not calls and not worker.finished_recving_reqs
        with pytest.raises(RuntimeError, match="KDA"):
            await worker.fetch_finished_recving_reqs()

    asyncio.run(run())


def _kda_sender(mooncake, monkeypatch, failure=None):
    from unittest.mock import Mock

    name = "model.layers.0.self_attn"
    local, remote = layout(16), layout(64)
    worker = _worker(mooncake, blocks_first=False, tp_size=4)
    worker._has_mamba = True
    worker.block_size = 128
    worker.glm53_kda_tp4_to_tp1 = True
    worker.glm53_kda_layouts = {name: local.metadata()}
    worker.registered_layer_names = [name]
    worker.registered_layer_indices = worker.registered_group_indices = [0]
    worker.kv_caches_base_addr = [4096]
    worker.block_len_per_layer = worker.kv_block_len_per_layer = [local.payload_bytes]
    worker.num_blocks_per_layer = [4]
    spec = mooncake.MambaSpec(
        block_size=16, shapes=((6, 3 * local.channels), (16, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
    )
    worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)])
    worker.finished_sending_reqs = set()
    worker.xfer_stats = Mock()
    worker.reqs_need_send = {}
    for key in ("x", "y"):
        send = mooncake.SendBlockMeta("p" + key, key, [[1]], asyncio.Event(), expire_time=0)
        send.ready.set()
        worker.reqs_need_send[key] = send
    meta = _metadata(
        mooncake, remote_tp_size=1, req_blocks={"dx": ("x", [[2]]), "dy": ("y", [[3]])},
        kv_caches_base_addr=[8192], block_lens=[remote.payload_bytes],
        kv_block_lens=[remote.payload_bytes], registered_layer_names=[name],
        registered_layer_indices=[0], registered_group_indices=[0], num_blocks_per_layer=[4],
        glm53_kda_tp4_to_tp1=True, glm53_kda_layouts={name: remote.metadata()},
    )
    worker._glm53_kda_verify_dir = "diagnostic-only"
    worker._verify_glm53_kda_page = Mock()
    if failure == "digest":
        worker._verify_glm53_kda_page.side_effect = [None, PermissionError("digest denied")]
    worker.engine = Mock()
    worker.engine.batch_transfer_sync_write.side_effect = RuntimeError("write failed")
    worker._sender_executor = None
    worker._encoder = msgspec.msgpack.Encoder()
    worker._xfer_meta_decoder = msgspec.msgpack.Decoder(type=mooncake.MooncakeXferMetadata)
    replies = []

    async def reply(parts):
        replies.append(msgspec.msgpack.decode(parts[1], type=mooncake.MooncakeXferResponse))

    return worker, meta, reply, replies


@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("fault", ["timeout", "again", "disconnect", "peer_error", "rejected"])
def test_independent_release_failure_does_not_poison_live_route(
    mooncake, monkeypatch, width, live, fault, caplog,
):
    from contextlib import nullcontext
    from unittest.mock import AsyncMock, MagicMock
    from tests.runtime_patch.test_hcu_mooncake_contract import _drain_bootstrap

    worker, _ = _pull_receiver(mooncake, monkeypatch, width)
    pcp = 8 // width if width > 1 else 1
    worker._pending_bootstrap_queries = {}
    worker._remote_agents = {
        ("engine", route): mooncake.HCUEngineEntry(
            "engine", {i * pcp: {0: f"{route}-{i}"} for i in range(width)}, pcp_size=pcp,
        ) for route in ("a", "b")
    }
    # Only A's first producer fails. Both routes use the same engine ID.
    a = mooncake.PullReqMeta("a", "x", [[], [0]] if live else [[]], "engine", "a")
    b = mooncake.PullReqMeta("b", "y", [[2]], "engine", "b")
    sent = {}

    def socket(ctx, address, *args, **kwargs):
        sock = MagicMock()

        async def send(data):
            request = msgspec.msgpack.decode(data, type=mooncake.MooncakeXferMetadata)
            sent[address] = set(request.req_blocks)
            if address == "a-0" and fault == "disconnect":
                raise ConnectionResetError("connection lost")
            sock.recv.return_value = msgspec.msgpack.encode(mooncake.MooncakeXferResponse(
                mooncake.MooncakeXferResponseStatus.FINISH, ok_reqs=list(request.req_blocks),
            ))

        sock.send = send
        sock.recv = AsyncMock()
        if address == "a-0":
            status = mooncake.MooncakeXferResponseStatus
            if fault in ("peer_error", "rejected"):
                refusal = (mooncake.MooncakeXferResponse(status.ERROR, err_msg="sender unavailable")
                           if fault == "peer_error" else
                           mooncake.MooncakeXferResponse(status.FINISH, err_reqs=["a"]))
                sock.recv.side_effect = [msgspec.msgpack.encode(refusal)]
            else:
                sock.recv.side_effect = mooncake.zmq.Again() if fault == "again" else TimeoutError("no reply")
        return nullcontext(sock)

    async def run():
        monkeypatch.setattr(mooncake, "make_zmq_socket", socket)
        await worker._start_load_kv({"engine": {"a": a, "b": b}})
        await _drain_bootstrap(worker)
        assert sent == {f"{r}-{i}": {r} for r in ("a", "b") for i in range(width)}
        worker.xfer_stats.record_failed_recv.assert_called_once()
        assert a.pull_tasks_count == 1 and b.pull_tasks_count == 0
        assert worker.finished_recving_reqs == {"b"}
        if live:
            for _ in range(2):
                with pytest.raises(RuntimeError, match="KV receive failed"):
                    await worker.fetch_finished_recving_reqs()
        else:
            assert await worker.fetch_finished_recving_reqs() == {"b"}
            assert not await worker.fetch_finished_recving_reqs()
            assert "a-0" in caplog.text

    asyncio.run(run())


@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize("after_continue", [False, True])
@pytest.mark.parametrize("frame", [
    pytest.param(b"", id="empty"),
    pytest.param(msgspec.msgpack.encode({"status": 99}), id="unknown-status"),
    pytest.param(msgspec.msgpack.encode({"status": 0, "ok_reqs": "a"}), id="wrong-type"),
    pytest.param(msgspec.msgpack.encode({"status": 0, "ok_reqs": ["a"]})[:-1] + b"\xff",
                 id="invalid-utf8"),
    pytest.param(None, id="valid"),
])
def test_release_frame_validation_is_independent_of_pending_ids(
    mooncake, monkeypatch, width, after_continue, frame,
):
    from contextlib import nullcontext
    from unittest.mock import AsyncMock, MagicMock
    from tests.runtime_patch.test_hcu_mooncake_contract import _drain_bootstrap

    worker, _ = _pull_receiver(mooncake, monkeypatch, width)
    worker.is_kv_producer = False
    worker._pending_bootstrap_queries = {}
    pcp = 8 // width if width > 1 else 1
    worker._remote_agents = {
        ("engine", route): mooncake.HCUEngineEntry(
            "engine", {i * pcp: {0: f"{route}-{i}"} for i in range(width)}, pcp_size=pcp,
        ) for route in ("a", "b")
    }
    a = mooncake.PullReqMeta("a", "x", [[]], "engine", "a")
    b = mooncake.PullReqMeta("b", "y", [[2]], "engine", "b")
    status = mooncake.MooncakeXferResponseStatus

    def ack(kind, ids):
        return msgspec.msgpack.encode(mooncake.MooncakeXferResponse(kind, ok_reqs=ids))

    def socket(ctx, address, *args, **kwargs):
        sock = MagicMock()
        sock.send = AsyncMock()
        replies = [ack(status.FINISH, [address[0]])]
        if address == "a-0":
            if after_continue:
                replies = [ack(status.CONTINUE, ["a"]), ack(status.FINISH, [])]
            if frame is not None:
                replies[-1] = frame
        sock.recv = AsyncMock(side_effect=replies)
        return nullcontext(sock)

    async def run():
        worker.receiver_loop = asyncio.get_running_loop()
        monkeypatch.setattr(mooncake, "make_zmq_socket", socket)
        await worker._start_load_kv({"engine": {"b": b, "a": a}})
        await _drain_bootstrap(worker)
        assert b.pull_tasks_count == 0
        assert a.pull_tasks_count == int(frame is not None and not after_continue)
        assert worker.finished_recving_reqs == {"b"}
        if frame is None:
            assert await asyncio.to_thread(worker.get_finished) == (None, {"b"})
            assert await asyncio.to_thread(worker.get_finished) == (None, None)
            worker.xfer_stats.record_failed_recv.assert_not_called()
        else:
            for _ in range(2):
                with pytest.raises(RuntimeError, match="a-0: Invalid Mooncake response frame"):
                    await asyncio.to_thread(worker.get_finished)
            assert worker.finished_recving_reqs == {"b"}
            worker.xfer_stats.record_failed_recv.assert_called_once()

    asyncio.run(run())


@pytest.mark.parametrize("width,errors,accepted,replay", [
    (1, ["foreign"], ["b"], False),
    (4, ["foreign"], ["b"], False),
    (4, ["a", "a"], ["b"], False),
    (4, ["a"], ["a", "b"], False),
    (4, ["a"], [], False),
    (4, ["a"], ["b"], True),
])
def test_invalid_release_error_still_fails_protocol(mooncake, monkeypatch, width, errors, accepted, replay):
    worker, socket = _pull_receiver(mooncake, monkeypatch, width)
    pulls = {rid: mooncake.PullReqMeta(rid, rid, [], "engine", "addr",
                                       pull_tasks_count=width, producer_tp_size=width)
             for rid in ("a", "b")}
    status, reply = mooncake.MooncakeXferResponseStatus, mooncake.MooncakeXferResponse
    responses = []
    if replay:
        responses.append(reply(status.CONTINUE, err_reqs=["a"]))
    responses.append(reply(status.FINISH, err_reqs=errors, ok_reqs=accepted))
    socket.recv.side_effect = [msgspec.msgpack.encode(r) for r in responses]
    asyncio.run(worker.receive_kv_from_single_worker("p0", pulls))
    with pytest.raises(RuntimeError, match="Invalid Mooncake release response"):
        asyncio.run(worker.fetch_finished_recving_reqs())
    assert all(p.pull_tasks_count == width for p in pulls.values())
    assert not worker.finished_recving_reqs


@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize("fault", ["unknown", "contradiction", "retired"])
def test_release_only_success_cannot_hide_invalid_ids(mooncake, monkeypatch, width, fault):
    worker, socket = _pull_receiver(mooncake, monkeypatch, width)
    pull = mooncake.PullReqMeta("a", "x", [], "engine", "addr",
                                pull_tasks_count=width, producer_tp_size=width)
    status, reply = mooncake.MooncakeXferResponseStatus, mooncake.MooncakeXferResponse
    frames = []
    if fault == "contradiction":
        frames.append(reply(status.CONTINUE, err_reqs=["a"]))
    frames.append(reply(status.FINISH, ok_reqs=["foreign" if fault == "unknown" else "a"],
                        retired_reqs=["a"] if fault == "retired" else None))
    socket.recv.side_effect = [msgspec.msgpack.encode(r) for r in frames]
    asyncio.run(worker.receive_kv_from_single_worker("p0", {"a": pull}))
    with pytest.raises(RuntimeError, match="Invalid Mooncake release response"):
        asyncio.run(worker.fetch_finished_recving_reqs())
    assert pull.pull_tasks_count == width
    assert not worker.finished_recving_reqs


@pytest.mark.parametrize("split", [False, True])
def test_refusal_consumes_only_its_own_release_id(mooncake, monkeypatch, split):
    worker, socket = _pull_receiver(mooncake, monkeypatch, 2)
    pulls = {rid: mooncake.PullReqMeta(rid, rid, [], "engine", "addr",
                                       pull_tasks_count=2, producer_tp_size=2)
             for rid in ("a", "b")}
    status, reply = mooncake.MooncakeXferResponseStatus, mooncake.MooncakeXferResponse
    if split:
        responses = [reply(status.CONTINUE, err_reqs=["a"]), reply(status.FINISH, ok_reqs=["b"])]
    else:
        responses = [reply(status.FINISH, ok_reqs=["b"], err_reqs=["a"])]
    socket.recv.side_effect = [msgspec.msgpack.encode(r) for r in responses]
    asyncio.run(worker.receive_kv_from_single_worker("p0", pulls))
    assert [pulls[rid].pull_tasks_count for rid in ("a", "b")] == [2, 1]
    assert not asyncio.run(worker.fetch_finished_recving_reqs())
    worker.xfer_stats.record_failed_recv.assert_called_once()


def test_mixed_kda_timeout_after_live_ack_is_not_a_release_only_batch(mooncake, monkeypatch):
    worker, socket = _pull_receiver(mooncake, monkeypatch, 2)
    pulls = {
        rid: mooncake.PullReqMeta(rid, rid, blocks, "engine", "addr",
                                  pull_tasks_count=2, producer_tp_size=2)
        for rid, blocks in (("live", [[1]]), ("release", []))
    }
    socket.recv.side_effect = [
        msgspec.msgpack.encode(mooncake.MooncakeXferResponse(
            mooncake.MooncakeXferResponseStatus.CONTINUE, ok_reqs=["live"],
        )),
        TimeoutError("missing final response"),
    ]
    asyncio.run(worker.receive_kv_from_single_worker("p0", pulls))
    assert pulls["live"].pull_tasks_count == 1
    assert not worker.finished_recving_reqs
    with pytest.raises(RuntimeError, match="missing final response"):
        asyncio.run(worker.fetch_finished_recving_reqs())


@pytest.mark.parametrize("lost", ["notification", "reply"])
def test_kda_release_timeout_reclaims_producer_once(mooncake, monkeypatch, lost):
    producer, template, reply, replies = _kda_sender(mooncake, monkeypatch)
    producer.reqs_need_send.pop("y")
    source = producer.reqs_need_send["x"]
    source.expire_time = float("inf")
    receiver, socket = _pull_receiver(mooncake, monkeypatch, 4)
    receiver.glm53_kda_layouts = template.glm53_kda_layouts
    receiver.kv_caches_base_addr = template.kv_caches_base_addr
    receiver.block_len_per_layer = template.block_lens
    receiver.kv_block_len_per_layer = template.kv_block_lens
    receiver.registered_layer_names = template.registered_layer_names
    receiver.registered_layer_indices = template.registered_layer_indices
    receiver.registered_group_indices = template.registered_group_indices
    receiver.num_blocks_per_layer = template.num_blocks_per_layer
    pull = mooncake.PullReqMeta("a", "x", [], "engine", "a", pull_tasks_count=4, producer_tp_size=4)

    async def send(data):
        if lost == "reply":
            meta = producer._xfer_meta_decoder.decode(data)
            await producer.send_kv_to_decode(b"id", SimpleNamespace(send_multipart=reply), meta)
            assert replies[0].ok_reqs == ["a"]

    async def run():
        socket.send.side_effect = send
        socket.recv.side_effect = mooncake.zmq.Again()
        await receiver.receive_kv_from_single_worker("a-0", {"a": pull})
        assert not await receiver.fetch_finished_recving_reqs()
        assert not await receiver.fetch_finished_recving_reqs()
        if lost == "notification":
            assert not await producer.fetch_finished_sending_reqs()
            source.expire_time = 0
        assert await producer.fetch_finished_sending_reqs() == {"px"}
        assert not await producer.fetch_finished_sending_reqs()
        assert not producer.reqs_need_send
        producer.engine.batch_transfer_sync_write.assert_not_called()
        assert producer.xfer_stats.record_kv_expired_req.call_count == int(lost == "notification")

    asyncio.run(run())


@pytest.mark.parametrize("producer_tp,dp", [(4, 8), (1, 8), (1, 1)])
@pytest.mark.parametrize("case", ["unregistered", "ready", "mixed"])
def test_preallocation_abort_never_reaches_decode_scheduler(
    mooncake, monkeypatch, producer_tp, dp, case,
):
    from unittest.mock import Mock
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.core.sched.scheduler import Scheduler
    from tests.runtime_patch.test_hcu_mooncake_contract import (
        _allocate_pd, _pd_request, _pd_scheduler, _producer_worker,
    )

    connector = _pd_scheduler(mooncake, "kv_consumer", 4, model="glm5")
    core = object.__new__(Scheduler)
    core.connector = connector
    core.vllm_config = SimpleNamespace(kv_transfer_config=None)
    core.waiting, core.skipped_waiting = Mock(), Mock()
    core.kv_cache_manager, core.encoder_cache_manager = Mock(), Mock()
    core.kv_cache_manager.get_block_ids_for_computed_tokens.return_value = ([],)
    core.finished_req_ids, core.finished_recving_kv_req_ids = set(), set()
    core._inflight_prefills = set()
    core.ec_connector = core.finished_req_ids_dict = None
    core.defer_block_free = False
    status = mooncake.RequestStatus
    a = Mock(**vars(_pd_request("a")), status=status.WAITING,
             num_computed_tokens=0, num_in_flight_tokens=0)
    a.is_finished.side_effect = lambda: status.is_finished(a.status)
    a.kv_transfer_params["transfer_id"] = "x"
    core.requests = {a.request_id: a}
    connector.on_new_request(a)
    core.finish_requests(a.request_id, status.FINISHED_ABORTED)
    assert a.request_id not in core.requests
    expected = set()
    if case == "mixed":
        b = _pd_request("b")
        b.kv_transfer_params["transfer_id"] = "x"
        connector.on_new_request(b)
        _allocate_pd(connector, b, 1, 5)
        b.status = status.WAITING_FOR_REMOTE_KVS
        core.requests[b.request_id] = b
        expected.add(b.request_id)
    pulls = connector.build_connector_meta(SimpleNamespace()).reqs_to_recv["remote"]
    assert not pulls[a.request_id].local_block_ids
    receiver, socket = _pull_receiver(mooncake, monkeypatch, producer_tp)
    receiver.glm53_kda_tp2_to_tp1 = receiver.glm53_kda_tp4_to_tp1 = dp == 8
    for pull in pulls.values():
        pull.pull_tasks_count = pull.producer_tp_size = producer_tp

    async def run():
        for rank in range(producer_tp):
            if producer_tp == 4:
                p, template, reply, replies = _kda_sender(mooncake, monkeypatch)
                p.tp_rank = rank
                p.transfer_topo = _worker(mooncake, blocks_first=False, tp_size=4, tp_rank=rank).transfer_topo
                receiver.glm53_kda_layouts = template.glm53_kda_layouts
                receiver.kv_caches_base_addr = template.kv_caches_base_addr
                receiver.block_len_per_layer = template.block_lens
                receiver.kv_block_len_per_layer = template.kv_block_lens
            else:
                p = _producer_worker(mooncake)
                p._step5_aux = None
                p.reqs_need_send["x"] = mooncake.SendBlockMeta("p", "x", [[1]], asyncio.Event())
                p.reqs_need_send["x"].ready.set()
                receiver.kv_caches_base_addr = [8192]
                receiver.block_len_per_layer = receiver.kv_block_len_per_layer = [16]
                replies = []

                async def reply(parts):
                    replies.append(receiver._xfer_resp_decoder.decode(parts[1]))

            if case == "unregistered":
                p.reqs_need_send.clear()
            receiver.registered_layer_names = p.registered_layer_names
            receiver.registered_layer_indices = receiver.registered_group_indices = [0]
            receiver.num_blocks_per_layer = [4]
            p.sender_loop = asyncio.get_running_loop()
            p._send_blocks = Mock(return_value=0)

            async def send(data):
                meta = msgspec.msgpack.decode(data, type=mooncake.MooncakeXferMetadata)
                await p.send_kv_to_decode(b"id", SimpleNamespace(send_multipart=reply), meta)
                socket.recv.return_value = msgspec.msgpack.encode(replies[0])

            socket.send.side_effect = send
            await receiver.receive_kv_from_single_worker(f"p{rank}", pulls)
            assert p._send_blocks.call_count == int(case == "mixed")
            assert len(replies) == 1 and not replies[0].err_reqs
            assert set(replies[0].ok_reqs) == (
                expected if producer_tp == 1 and case == "mixed" else set(pulls)
            )
            if rank < producer_tp - 1:
                assert not await receiver.fetch_finished_recving_reqs()
        aggregator = KVOutputAggregator(1)
        for wanted in (expected, set()):
            done = await receiver.fetch_finished_recving_reqs()
            output = mooncake.KVConnectorOutput(finished_recving=done)
            result = aggregator.aggregate([SimpleNamespace(kv_connector_output=output)])
            core._update_from_kv_xfer_finished(result.kv_connector_output)
            assert done == wanted
        assert core.finished_recving_kv_req_ids == expected

    asyncio.run(run())


@pytest.mark.parametrize("indexer_layout", ["", "normal"])
def test_partial_bootstrap_cannot_upgrade_an_inflight_pull(mooncake, monkeypatch, indexer_layout):
    producer, template, _, replies = _kda_sender(mooncake, monkeypatch)
    consumer, socket = _pull_receiver(mooncake, monkeypatch, 1)
    consumer.pp_size = 1
    agent = mooncake.HCUEngineEntry("engine", {0: {0: "p0"}}, pcp_size=2)
    consumer.glm53_indexer_kcache_layout = producer.glm53_indexer_kcache_layout = indexer_layout
    consumer.glm53_kda_layouts = template.glm53_kda_layouts
    consumer.kv_caches_base_addr = template.kv_caches_base_addr
    consumer.block_len_per_layer = template.block_lens
    consumer.kv_block_len_per_layer = template.kv_block_lens
    consumer.registered_layer_names = template.registered_layer_names
    consumer.registered_layer_indices = template.registered_layer_indices
    consumer.registered_group_indices = template.registered_group_indices
    consumer.num_blocks_per_layer = template.num_blocks_per_layer
    pull = mooncake.PullReqMeta("d", "x", [[2]], "engine", "bootstrap")

    async def reply(parts):
        replies.append(consumer._xfer_resp_decoder.decode(parts[1]))
        socket.recv.return_value = parts[1]

    async def send(data):
        meta = producer._xfer_meta_decoder.decode(data)
        await producer.send_kv_to_decode(b"id", SimpleNamespace(send_multipart=reply), meta)

    async def run():
        socket.send.side_effect = send
        producer.sender_loop = asyncio.get_running_loop()
        consumer.receive_kv(agent, {"d": pull})
        # A second bootstrap alias publishes all ranks before the socket task runs.
        agent.worker_addr.update({rank * 2: {0: f"p{rank}"} for rank in range(4)})
        await asyncio.sleep(0)

    asyncio.run(run())
    assert len(replies) == 1 and replies[0].status == mooncake.MooncakeXferResponseStatus.ERROR
    assert "not negotiated" in replies[0].err_msg or "indexer K-cache layout" in replies[0].err_msg
    producer.engine.batch_transfer_sync_write.assert_not_called()
    assert pull.pull_tasks_count == 1 and consumer._kv_load_error
    assert not consumer.finished_recving_reqs


@pytest.mark.parametrize("failure", ["digest", "submit", "write", "cancel", "expired"])
def test_failed_batch_releases_holds_only_after_transfer_stops(mooncake, monkeypatch, failure):
    worker, meta, reply, replies = _kda_sender(mooncake, monkeypatch, failure)

    async def run():
        loop = asyncio.get_running_loop()
        worker.sender_loop = loop
        submitted = asyncio.Event()
        transfer = loop.create_future()

        async def expire_before_dispatch():
            # Reclaim the pages between readiness notification and dispatch.
            await worker.fetch_finished_sending_reqs()

        if failure == "expired":
            for send in worker.reqs_need_send.values():
                send.ready = SimpleNamespace(wait=expire_before_dispatch)

        def submit(*args):
            if failure == "submit":
                raise RuntimeError("submit failed")
            submitted.set()
            return transfer

        if failure in ("submit", "cancel"):
            worker.sender_loop = SimpleNamespace(run_in_executor=submit)
        worker.sender_worker_queue = asyncio.Queue()
        worker.sender_worker_queue.put_nowait((b"id", msgspec.msgpack.encode(meta)))
        task = asyncio.create_task(worker._sender_worker(SimpleNamespace(send_multipart=reply)))
        try:
            if failure == "cancel":
                await asyncio.wait_for(submitted.wait(), timeout=5)
            else:
                await asyncio.wait_for(worker.sender_worker_queue.join(), timeout=5)
        finally:
            task.cancel()
            await task
        if failure == "expired":
            assert len(replies) == 1 and not replies[0].ok_reqs
            assert set(replies[0].err_reqs or []) == {"dx", "dy"}
            assert not worker.reqs_need_send
            worker.engine.batch_transfer_sync_write.assert_not_called()
            return
        if failure == "cancel":
            assert not transfer.done() and not replies
            assert not await worker.fetch_finished_sending_reqs()
            assert all(m.sending == 1 for m in worker.reqs_need_send.values())
            transfer.set_result(0)
            await asyncio.sleep(0)
        else:
            assert len(replies) == 1 and replies[0].status == mooncake.MooncakeXferResponseStatus.ERROR
            assert failure in replies[0].err_msg
        assert worker.engine.batch_transfer_sync_write.call_count == int(failure == "write")
        assert all(m.sending == m.sent == 0 for m in worker.reqs_need_send.values())
        assert await worker.fetch_finished_sending_reqs() == {"px", "py"}
        assert not worker.reqs_need_send

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["late_error", "cancelled"])
def test_cancelled_sender_defers_exception_and_release(mooncake, monkeypatch, outcome):
    worker, meta, reply, replies = _kda_sender(mooncake, monkeypatch)

    async def run():
        submitted = asyncio.Event()
        observed = []

        class Transfer(asyncio.Future):
            def exception(self):
                observed.append((self.done(), self.cancelled()))
                return super().exception()

        transfer = Transfer()

        def submit(*args):
            submitted.set()
            return transfer

        worker.sender_loop = SimpleNamespace(run_in_executor=submit)
        held = list(worker.reqs_need_send.values())
        sender = asyncio.create_task(worker.send_kv_to_decode(
            b"id", SimpleNamespace(send_multipart=reply), meta,
        ))
        await asyncio.wait_for(submitted.wait(), 5)
        sender.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sender
        assert not transfer.done() and not observed
        assert all(send.sending == 1 for send in held)
        if outcome == "late_error":
            transfer.set_exception(RuntimeError("late write failure"))
        else:
            transfer.cancel()
        await asyncio.sleep(0)
        assert observed == ([(True, False)] if outcome == "late_error" else [])
        assert all(send.sending == send.sent == 0 for send in held)
        assert not replies and not worker.finished_sending_reqs

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True])
def test_duplicate_pull_cannot_retire_inflight_pages(mooncake, monkeypatch, cancel):
    worker, meta, reply, replies = _kda_sender(mooncake, monkeypatch)
    sock = SimpleNamespace(send_multipart=reply)

    async def run():
        submitted = asyncio.Event()
        transfer = asyncio.get_running_loop().create_future()
        held = list(worker.reqs_need_send.values())

        def submit(*args):
            assert not submitted.is_set()
            submitted.set()
            return transfer

        worker.sender_loop = SimpleNamespace(run_in_executor=submit)
        first = asyncio.create_task(worker.send_kv_to_decode(b"first", sock, meta))
        await asyncio.wait_for(submitted.wait(), 5)
        if cancel:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        await worker.send_kv_to_decode(b"retry", sock, meta)
        assert len(replies) == 1 and not replies[0].ok_reqs
        assert set(replies[0].err_reqs) == {"dx", "dy"}
        assert not await worker.fetch_finished_sending_reqs()
        assert all(send.sending == 1 and send.sent == 0 for send in held)
        transfer.set_result(0)
        if cancel:
            await asyncio.sleep(0)
            assert all(send.sending == send.sent == 0 for send in held)
            submitted.clear()
            await worker.send_kv_to_decode(b"retry-after-stop", sock, meta)
        else:
            await first
        assert all(send.sending == 0 and send.sent == 1 for send in held)
        assert await worker.fetch_finished_sending_reqs() == {"px", "py"}
        assert not await worker.fetch_finished_sending_reqs()

    asyncio.run(run())


@pytest.mark.parametrize("placeholders", [[], [0, 0]])
def test_same_batch_children_share_one_source_hold(mooncake, monkeypatch, placeholders):
    worker, meta, reply, replies = _kda_sender(mooncake, monkeypatch)
    meta.req_blocks = {"a": ("x", [[*placeholders, 2]]), "b": ("x", [[*placeholders, 3]])}
    send = worker.reqs_need_send["x"]
    worker.reqs_need_send.pop("y")
    writes = []

    def submit(executor, fn, session, sources, destinations, lengths):
        assert send.sending == 1
        writes.extend(destinations)
        future = asyncio.get_running_loop().create_future()
        future.set_result(0)
        return future

    async def run():
        worker.sender_loop = SimpleNamespace(run_in_executor=submit)
        await worker.send_kv_to_decode(b"id", SimpleNamespace(send_multipart=reply), meta)
        assert set(replies[0].ok_reqs) == {"a", "b"}
        base, stride = meta.kv_caches_base_addr[0], meta.block_lens[0]
        assert {(addr - base) // stride for addr in writes} == {2, 3}
        assert send.sent == 1 and send.sending == 0
        assert await worker.fetch_finished_sending_reqs() == {"px"}

    asyncio.run(run())


@pytest.mark.parametrize("cancel_first", [False, True])
def test_concurrent_children_pin_source_until_last_write(mooncake, monkeypatch, cancel_first):
    worker, meta, reply, replies = _kda_sender(mooncake, monkeypatch)
    worker.reqs_need_send.pop("y")
    send = worker.reqs_need_send["x"]
    sock = SimpleNamespace(send_multipart=reply)
    meta.req_blocks = {"d0": ("x", [[2]])}

    async def run():
        submitted = asyncio.Event()
        pending = asyncio.get_running_loop().create_future()

        def submit(*args):
            if not submitted.is_set():
                submitted.set()
                return pending
            assert send.sending == 2
            future = asyncio.get_running_loop().create_future()
            future.set_result(0)
            return future

        worker.sender_loop = SimpleNamespace(run_in_executor=submit)
        first = asyncio.create_task(worker.send_kv_to_decode(b"first", sock, meta))
        await asyncio.wait_for(submitted.wait(), 5)
        second = worker._xfer_meta_decoder.decode(worker._encoder.encode(meta))
        second.req_blocks = {"d1": ("x", [[2]])}
        await worker.send_kv_to_decode(b"overlap", sock, second)
        assert replies[-1].err_reqs == ["d1"]
        second.req_blocks = {"d1": ("x", [[3]])}
        await worker.send_kv_to_decode(b"sibling", sock, second)
        assert replies[-1].ok_reqs == ["d1"]
        assert send.sending == send.sent == send.need_send == 1
        assert not await worker.fetch_finished_sending_reqs()
        if cancel_first:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert not await worker.fetch_finished_sending_reqs()
        pending.set_result(0)
        if cancel_first:
            await asyncio.sleep(0)
        else:
            await first
            assert replies[-1].ok_reqs == ["d0"]
        assert send.sending == 0 and send.sent == 1
        assert await worker.fetch_finished_sending_reqs() == {"px"}
        assert not await worker.fetch_finished_sending_reqs()

    asyncio.run(run())


def test_reused_transfer_id_cannot_rebind_or_abort_source(mooncake, monkeypatch):
    worker, meta, reply, replies = _kda_sender(mooncake, monkeypatch)
    worker.reqs_need_send.clear()
    worker._pcp_dummy_sender = False
    meta.req_blocks = {"d": ("x", [[2]])}

    async def register(request_id, blocks):
        data = mooncake.MooncakeConnectorMetadata()
        data.reqs_to_send[request_id] = ("x", blocks)
        await worker.record_send_reqs(data)

    async def run():
        await register("p0", [])
        await register("p1", [])
        aborted = mooncake.MooncakeConnectorMetadata()
        aborted.reqs_not_processed.add("x")
        aborted.aborted_req_ids.add("p1")
        await worker.record_send_reqs(aborted)
        send = worker.reqs_need_send["x"]
        assert send.p_req_id == "p0"
        await register("p0", [[1]])
        submitted = asyncio.Event()
        pending = asyncio.get_running_loop().create_future()

        def submit(*args):
            submitted.set()
            return pending

        worker.sender_loop = SimpleNamespace(run_in_executor=submit)
        task = asyncio.create_task(worker.send_kv_to_decode(b"id", SimpleNamespace(send_multipart=reply), meta))
        await asyncio.wait_for(submitted.wait(), 5)
        await register("p2", [[3]])
        await register("p0", [[2]])
        assert send.p_req_id == "p0" and send.local_block_ids == [[1]]
        assert send.sending == 1
        assert await worker.fetch_finished_sending_reqs() == {"p2"}
        pending.set_result(0)
        await task
        assert replies[-1].ok_reqs == ["d"]
        assert await worker.fetch_finished_sending_reqs() == {"p0"}
        assert not worker.reqs_need_send
        await register("late", [[3]])
        assert await worker.fetch_finished_sending_reqs() == {"late"}
        assert not worker.reqs_need_send
        await register("p1", [])
        await worker.record_send_reqs(aborted)
        assert not worker.reqs_need_send

    asyncio.run(run())


def test_only_distinct_tp_consumers_complete_a_send(mooncake):
    worker = _worker(mooncake, blocks_first=True, tp_size=1)
    worker._has_mamba = False
    worker.kv_caches_base_addr = worker.block_len_per_layer = worker.kv_block_len_per_layer = []
    worker.registered_layer_names = worker.registered_layer_indices = []
    worker.registered_group_indices = worker.num_blocks_per_layer = []
    worker.finished_sending_reqs = set()
    worker._encoder = msgspec.msgpack.Encoder()
    send = mooncake.SendBlockMeta("p", "x", [[1]], asyncio.Event())
    send.ready.set()
    worker.reqs_need_send = {"x": send}
    replies = []

    async def reply(parts):
        replies.append(msgspec.msgpack.decode(parts[1], type=mooncake.MooncakeXferResponse))

    async def run():
        for rank in (0, 0, 1):
            meta = _metadata(mooncake, remote_tp_rank=rank, req_blocks={"d": ("x", [])})
            await worker.send_kv_to_decode(b"id", SimpleNamespace(send_multipart=reply), meta)
            assert await worker.fetch_finished_sending_reqs() == ({"p"} if rank else set())
        assert [resp.ok_reqs for resp in replies] == [["d"], None, ["d"]]
        assert replies[1].err_reqs == ["d"]
        assert send.sent == send.need_send == 2

    asyncio.run(run())


def test_timeout_drains_waiters_before_reply_socket_can_block(mooncake, monkeypatch):
    worker, meta, _, _ = _kda_sender(mooncake, monkeypatch)
    worker.reqs_need_send.clear()
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0)

    async def run():
        before = asyncio.all_tasks()
        replying = asyncio.Event()

        async def blocked_reply(parts):
            replying.set()
            await asyncio.Event().wait()

        sender = asyncio.create_task(worker.send_kv_to_decode(
            b"timeout", SimpleNamespace(send_multipart=blocked_reply), meta,
        ))
        await asyncio.wait_for(replying.wait(), 5)
        assert not worker.reqs_need_send
        assert not (asyncio.all_tasks() - before - {sender})
        sender.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sender

    asyncio.run(run())


def test_timeout_discards_only_orphaned_pull_events(mooncake, monkeypatch):
    worker, meta, reply, replies = _kda_sender(mooncake, monkeypatch)
    worker.reqs_need_send.clear()
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0)
    sock = SimpleNamespace(send_multipart=reply)

    async def run():
        await worker.send_kv_to_decode(b"timeout", sock, meta)
        assert set(replies[0].err_reqs) == {"dx", "dy"}
        assert not worker.reqs_need_send

        monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 60)
        waiting = [asyncio.create_task(worker.send_kv_to_decode(name, sock, meta))
                   for name in (b"first", b"second")]
        await asyncio.sleep(0)
        original = worker.reqs_need_send.copy()
        assert set(original) == {"x", "y"}
        waiting[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting[0]
        assert all(worker.reqs_need_send[key] is item for key, item in original.items())
        # P claims x before the final D waiter leaves. Only y is orphaned.
        alloc = mooncake.MooncakeConnectorMetadata()
        alloc.reqs_to_send["px"] = ("x", [])
        await worker.record_send_reqs(alloc)
        waiting[1].cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting[1]
        assert worker.reqs_need_send == {"x": original["x"]}
        assert original["x"].p_req_id == "px"

    asyncio.run(run())


def test_verification_digest_covers_transferred_bytes_only(mooncake, monkeypatch, tmp_path):
    import hashlib
    import json

    worker = object.__new__(mooncake.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.dp_rank, worker.tp_rank = 0, 1
    worker._glm53_kda_verify_caches = {"layer": torch.arange(16, dtype=torch.uint8).reshape(1, 1, 1, 16)}
    worker._glm53_kda_verify_dir = str(tmp_path)
    monkeypatch.delenv("VLLM_HCU_GLM53_KDA_TRANSFER_VERIFY_DIR", raising=False)
    worker._verify_glm53_kda_page("P", "request", "layer", 0, 4, [(1, [(2, 8, 6)])])
    records = [json.loads(line) for line in (tmp_path / "P.dp0.tp1.jsonl").read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["sha256"] == hashlib.sha256(bytes(range(2, 8))).hexdigest()
    assert records[0]["destination_offset"] == 8
    assert records[0]["destination_block"] == 4
