# SPDX-License-Identifier: Apache-2.0
"""Pinned upstream ownership, operators and executor contracts without devices."""
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace as NS
import importlib

import pytest
import torch

from vllm_hcu.hisparse import alignment
from vllm_hcu.hisparse.executor import StreamEventTransport, create_reclaim_runtime
from vllm_hcu.hisparse.ops import register_ops, RuntimeCacheOps
from vllm_hcu.hisparse.upstream import interface as api
from vllm_hcu.hisparse.upstream import single_type_kv_cache_manager as managers
from vllm_hcu.hisparse.upstream.coordinator import get_hisparse_coordinator
from vllm_hcu.hisparse.upstream.kv_manager import KVCacheManager


def make_manager(*, resident_size=2, caching=False):
    source = api.MLAAttentionSpec(block_size=2, num_kv_heads=1, head_size=4,
                                  dtype=torch.float16, cache_dtype_str='auto')
    groups = [
        api.KVCacheGroup.from_layers({'layer': managers.HiSparseSourceManager.layer_config(source)}, host_resident=True),
        api.KVCacheGroup.from_layers({'layer.hisparse_resident': managers.HiSparseResidentManager.layer_config(
            api.HiSparsePageSpec(block_size=resident_size, page_size=resident_size * 8))}, enable_kv_transfer=False),
        api.KVCacheGroup.from_layers({'layer.hisparse_hot': managers.HiSparseHotManager.layer_config(
            api.HiSparseHotPageSpec(block_size=2, page_size=16), blocks_per_request=2)}, enable_kv_transfer=False)]
    config = api.KVCacheConfig(num_blocks=32, kv_cache_tensors=[], kv_cache_groups=groups,
        hisparse_host_num_blocks=16)
    manager = KVCacheManager(config, 64, resident_size, 2, enable_caching=caching)
    coordinator = get_hisparse_coordinator(manager)
    return manager, coordinator


@pytest.mark.parametrize('module', ['runtime', 'coordinator', 'layout', 'binding', 'index_group',
                                  'single_type_kv_cache_manager', 'kv_cache_planning', 'conn_connector',
                                  'conn_worker', 'conn_stats', 'dsa_cache', 'sparse_mla_attention', 'flashmla_sparse'])
def test_pinned_components_import_without_device_allocation(module, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError('device operation during import')
    # Third-party flash_attn checks availability at import. Give it a CPU
    # placement answer without querying a device or loading a device context.
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(torch.cuda, 'current_device', forbidden)
    importlib.import_module('vllm_hcu.hisparse.upstream.' + module)


@pytest.mark.parametrize('resident_size', [2, 4])
def test_official_managers_split_host_gpu_ownership_and_wait_for_all_workers(resident_size):
    from vllm.v1.request import RequestStatus
    manager, c = make_manager(resident_size=resident_size)
    req = NS(request_id='r', num_tokens=16, num_prompt_tokens=16, num_computed_tokens=0,
             num_in_flight_tokens=0, status=RequestStatus.WAITING, block_hashes=[])
    assert manager.allocate_slots(req, 16) is not None
    assert c.host_manager.block_pool is not manager.block_pool
    assert [type(m).__name__ for m in manager.coordinator.single_type_managers] == [
        'HiSparseSourceManager', 'HiSparseResidentManager', 'HiSparseHotManager']
    before = manager.block_pool.get_num_free_blocks()
    c.advance_scheduled([('r', 16)])
    command = c.build_offload_command()
    assert command is not None and command.page_transfers
    if resident_size == 4:
        assert c.pages_per_block == 2
        assert {t.resident_page for t in command.page_transfers} == {0, 1}
    ids = [t.transfer_id for t in command.page_transfers]
    c.update_spills(dict.fromkeys(ids, 2), dict.fromkeys(ids, 1))
    assert manager.block_pool.get_num_free_blocks() == before
    assert c.pending_spills
    c.update_spills({}, dict.fromkeys(ids, 1))
    assert not c.pending_spills
    # PR #67262: clean resident pages stay pinned until a hot region exists.
    assert manager.block_pool.get_num_free_blocks() == before
    hot = c.hot_managers[0]
    hot.require_hot('r')
    hot.allocate_new_blocks('r', 0, 0)
    c.update_residency('r')
    assert c.request_states['r'].valid_pages
    assert c.request_states['r'].unpinned_blocks
    # An actual allocator reuse notification removes stale residency.
    free = manager.block_pool.get_num_free_blocks()
    foreign = manager.block_pool.get_new_blocks(free)
    assert any(b.is_null for b in c.resident_managers[0].get_residency_row('r'))
    manager.block_pool.free_blocks(foreign)


def test_real_service_factory_binds_official_coordinator_without_worker_mirror():
    manager, c = make_manager()
    state = NS(coordinator=None)
    connector = NS(connector_scheduler=state)
    connector.bind_kv_cache_manager = lambda km: setattr(state, 'coordinator', get_hisparse_coordinator(km))
    runtime = create_reclaim_runtime(NS(kv_cache_manager=manager), connector).install()
    assert runtime.coordinator is c and state.coordinator is c
    assert runtime.group_indices == (1,)
    assert runtime.stats()['host_free_blocks'] == 15
    assert runtime.install() is runtime


def test_stream_event_transport_does_not_report_or_release_before_completion():
    events, copies = [], []
    class Event:
        complete = False
        def record(self, stream): events.append(self)
        def query(self): return self.complete
        def synchronize(self): self.complete = True
    class Stream:
        def wait_stream(self, stream): copies.append('wait')
    api = NS(Stream=lambda device: Stream(), Event=Event,
             current_stream=lambda: 'compute', stream=lambda stream: nullcontext())
    transport = StreamEventTransport('cuda:0', api=api)
    owner = object()
    transport.enqueue('D2H', lambda: copies.append('copy'), owners=(owner,))
    assert copies == ['wait', 'copy']
    assert transport.poll() == [] and transport.pending[0][2] == (owner,)
    events[0].complete = True
    assert transport.poll() == ['D2H'] and not transport.pending
    transport.enqueue('H2D', lambda: None, owners=(owner,))
    assert transport.drain() == ['H2D']


def test_registered_gather_operators_preserve_hits_and_copy_only_misses():
    register_ops()
    host = torch.arange(12, dtype=torch.int32).view(6, 2)
    hot = torch.full((3, 2, 2), -7, dtype=torch.int32)
    src, dst = torch.tensor([[2, 3]]), torch.tensor([[4, 5]])
    torch.ops.hcu_hisparse.gather_plan(host, hot, src, dst, torch.tensor([[1, 0]]))
    assert torch.equal(hot[2, 0], host[2]) and hot[2, 1].tolist() == [-7, -7]
    torch.ops.hcu_hisparse.gather_compact(host, hot, src, dst, torch.tensor([2]))
    assert torch.equal(hot[2], host[2:4])


def test_owned_pointer_table_invalidation_and_native_symbol_priority(monkeypatch):
    ops = RuntimeCacheOps()
    table = torch.tensor([[2, 7], [3, 8]], dtype=torch.int32)
    pointers = torch.tensor([table.data_ptr()], dtype=torch.int64)
    ops.register_index_tables(pointers, [table])
    ops.hisparse_invalidate_written_slots(pointers, torch.tensor([1, 0]),
        torch.tensor([0]), torch.tensor([3]), 2, 2)
    assert table.tolist() == [[2, 7], [-1, 8]]
    called = []
    monkeypatch.setattr(torch.ops._C_cache_ops, 'hisparse_gather_plan', lambda *a: called.append(a), raising=False)
    ops.hisparse_gather_plan('native')
    assert called == [('native',)]


def test_wheel_manager_constructor_dispatches_only_aligned_configs():
    from vllm.v1.core.kv_cache_manager import KVCacheManager as NativeManager
    class Legacy(NativeManager):
        def __init__(self, config, **kwargs): self.config = config
    module = ModuleType('test.manager'); module.KVCacheManager = Legacy
    alignment.install_manager_factory(module)
    sentinel = object()
    assert Legacy(sentinel).config is sentinel
    manager, c = make_manager()
    instance = Legacy(manager.kv_cache_config, max_model_len=64, scheduler_block_size=2,
                      hash_block_size=2, enable_caching=False, log_stats=False)
    assert isinstance(instance, KVCacheManager)
    assert isinstance(instance.coordinator.single_type_managers[0], managers.HiSparseSourceManager)


def test_prefix_hashes_publish_only_after_all_copies_and_survive_preemption(monkeypatch):
    from vllm import SamplingParams
    from vllm.v1 import request as request_module
    # Scope the native Request compatibility additions to this test.
    monkeypatch.setattr(request_module.Request, 'prefix_cache_hit_limit',
        property(lambda self: 0 if self.skip_reading_prefix_cache else None), raising=False)
    monkeypatch.setattr(request_module.Request, 'get_max_cache_hit_length',
        lambda self, upper=None: min(self.num_tokens - 1, upper) if upper is not None else self.num_tokens - 1,
        raising=False)
    manager, c = make_manager(caching=True)
    req = request_module.Request(request_id='r', prompt_token_ids=list(range(16)),
        sampling_params=SamplingParams(max_tokens=4), pooling_params=None)
    req.block_hashes = [bytes([i]) * 32 for i in range(8)]
    assert manager.allocate_slots(req, 16) is not None
    assert not c.host_manager.block_pool.cached_block_hash_to_block
    c.advance_scheduled([('r', 16)])
    ids = [t.transfer_id for t in c.build_offload_command().page_transfers]
    c.update_spills(dict.fromkeys(ids, 2), dict.fromkeys(ids, 1))
    assert not c.host_manager.block_pool.cached_block_hash_to_block
    c.update_spills({}, dict.fromkeys(ids, 1))
    assert c.host_manager.num_cached_block['r'] == 8
    assert len(c.host_manager.block_pool.cached_block_hash_to_block) == 8
    req.num_computed_tokens = 16
    manager.free(req)
    other = request_module.Request(request_id='other', prompt_token_ids=list(range(16)),
        sampling_params=SamplingParams(max_tokens=4), pooling_params=None)
    other.block_hashes = req.block_hashes
    blocks, tokens, _ = manager.get_computed_blocks(other)
    assert tokens == 14 and blocks.blocks[0]


def test_graph_hash_includes_alignment_and_hot_buffer_geometry(monkeypatch):
    class Config:
        def compute_hash(self): return 'baseline'
    module = ModuleType('attention.config'); module.AttentionConfig = Config
    alignment.install_attention_config(module)
    config = Config()
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '0')
    assert config.compute_hash() == 'baseline'
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    first = config.compute_hash()
    assert first != 'baseline'
    config.hisparse_config = NS(device_buffer_size=4096, eager_host_mirror=False)
    assert config.compute_hash() != first


def test_mamba_conversion_preserves_native_metadata_shape_and_prefix_policy():
    from vllm.v1.kv_cache_interface import MambaSpec
    native = MambaSpec(block_size=64, shapes=((3, 4), (2, 4)),
        dtypes=(torch.float16, torch.float32), mamba_cache_mode='align', num_speculative_blocks=3)
    config = NS(cache_config=NS(enable_prefix_caching=True, mamba_cache_mode='align'), num_speculative_tokens=3)
    layer = alignment.layer_config(native, config=config)
    assert layer.manager_cls is managers.MambaManager
    assert layer.manager_config.params.enable_prefix_caching
    assert layer.spec.page_size_bytes == native.page_size_bytes
    class NativeBuilder: pass
    NativeBuilder.__module__ = 'vllm.native_builder'
    metadata = alignment.metadata_spec(layer.spec, config, NativeBuilder)
    assert isinstance(metadata, MambaSpec)
    assert metadata.shapes == native.shapes and metadata.dtypes == native.dtypes
    assert metadata.num_speculative_blocks == 3 and metadata.mamba_cache_mode == 'align'


def test_mapped_host_view_keeps_ownership_offsets_and_dtype_without_device_call():
    from vllm_hcu.hisparse.ops import MappedHostTensor
    tensor = torch.arange(12, dtype=torch.float16).view(6, 2)
    mapped = MappedHostTensor(tensor, torch.device('cuda:0'), pointer=123456)
    byte_view = mapped.view(torch.uint8)
    assert mapped.data_ptr() == byte_view.data_ptr() == 123456
    assert byte_view.shape == (6, 4) and byte_view.dtype == torch.uint8
    assert mapped.tensor is tensor


def planning_case():
    from vllm.config import CacheConfig
    cache = CacheConfig(block_size=64, enable_prefix_caching=True)
    cache.kv_cache_layout = 'BLHNC'
    config = NS(cache_config=cache, model_config=NS(max_model_len=12288,
        original_max_model_len=12288, hf_text_config=NS(index_topk=4)),
        attention_config=NS(hisparse_config=None),
        kv_transfer_config=NS(kv_connector='HiSparseConnector', kv_connector_extra_config={
            'host_pool_gib': .01, 'device_buffer_size': 128}), speculative_config=None,
        parallel_config=NS(tensor_parallel_size=4, data_parallel_size=2,
            decode_context_parallel_size=1, prefill_context_parallel_size=1),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=False,
            max_num_batched_tokens=64, max_num_seqs=2), num_speculative_tokens=0,
        max_in_flight_tokens=64)
    layers = {
        'attn': managers.FullAttentionManager.layer_config(api.MLAAttentionSpec(
            block_size=64, num_kv_heads=1, head_size=8, dtype=torch.float16,
            cache_role=api.SparseCacheRole.SPARSE, topk_buffer_width=4)),
        'indexer': managers.FullAttentionManager.layer_config(api.MLAAttentionSpec(
            block_size=64, num_kv_heads=1, head_size=4, dtype=torch.float16,
            cache_role=api.SparseCacheRole.INDEXER)),
        'kda': managers.MambaManager.layer_config(api.MambaSpec(block_size=64,
            shapes=((16, 16),), dtypes=(torch.float16,)), enable_prefix_caching=True)}
    return config, layers


def test_native_three_argument_planner_uses_host_capacity_and_joint_hybrid_peak(monkeypatch):
    from vllm_hcu.hisparse.upstream import kv_cache_planning as planner
    from vllm_hcu.hisparse.upstream import kv_cache_utils as utils
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    config, layers = planning_case()
    module = ModuleType('test.planning')
    def configurations(vllm_config, kv_cache_specs, available_memory):
        raise AssertionError('legacy planner')
    def check(vllm_config, kv_cache_spec, available_memory):
        raise AssertionError('legacy check')
    def concurrency(vllm_config, kv_cache_config):
        raise AssertionError('legacy concurrency')
    def scheduler(kv_cache_configs):
        raise AssertionError('legacy scheduler config')
    module.get_kv_cache_configs = configurations
    module.check_enough_kv_cache_memory = check
    module.get_max_concurrency_for_kv_cache_config = concurrency
    module.generate_scheduler_kv_cache_config = scheduler
    alignment.install_planning(module)
    configs = module.get_kv_cache_configs(vllm_config=config, kv_cache_specs=[layers],
                                         available_memory=[128 * 1024])
    result = configs[0]
    assert result.host_group_ids and result.hisparse_host_num_blocks > result.num_blocks
    # The dense logical history alone exceeds the fixed device budget.
    assert layers['attn'].spec.page_size_bytes * (config.model_config.max_model_len // 64) > 128 * 1024
    module.check_enough_kv_cache_memory(config, layers, 128 * 1024)
    assert module.generate_scheduler_kv_cache_config(kv_cache_configs=configs) == result
    assert module.get_max_concurrency_for_kv_cache_config(vllm_config=config,
        kv_cache_config=result) == utils.get_max_concurrency_for_kv_cache_config(config, result)
    assert any(g.role is api.KVCacheGroupRole.HISPARSE_INDEXER for g in result.kv_cache_groups)
    assert any(isinstance(s, api.MambaSpec) for g in result.kv_cache_groups for s in g.kv_cache_specs.values())
    config.kv_transfer_config.kv_connector_extra_config['host_pool_gib'] = .00001
    with pytest.raises(ValueError, match='host pool holds'):
        module.get_kv_cache_configs(config, [layers], [128 * 1024])


@pytest.mark.parametrize('method,lookahead,hash_lookahead', [
    ('eagle3', 1, 1), ('dspark', 1, 0), ('dflash', 1, 0), ('mtp', 4, 4)])
def test_speculation_policy_uses_official_context_projection_hash_rules(
        monkeypatch, method, lookahead, hash_lookahead):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    config, _ = planning_case()
    config.num_speculative_tokens = 4
    config.speculative_config = NS(method=method, use_eagle=lambda: True,
        use_multi_module_mtp=lambda: method == 'mtp')
    alignment.prepare_config(config)
    assert alignment.get_num_reprefillable_tokens(config) == max(lookahead - 1, 0)
    assert alignment.get_num_hash_lookahead_tokens(config) == hash_lookahead


def test_common_metadata_abi_keeps_extra_fields_and_native_builders(monkeypatch):
    from vllm_hcu.hisparse.upstream.attn_utils import build_attn_metadata
    from vllm_hcu.hisparse.upstream.worker_utils import AttentionGroup
    seen = []
    class Builder:
        supports_update_block_table = False
        def build(self, common_prefix_len, metadata, **kwargs):
            seen.append(metadata)
            return metadata
    spec = api.MLAAttentionSpec(block_size=2, num_kv_heads=1, head_size=2, dtype=torch.float16)
    group = AttentionGroup(backend=object, layer_names=['layer'], kv_cache_spec=spec,
                           kv_cache_group_id=0, metadata_builders=[Builder()])
    config = api.KVCacheConfig(8, [], [api.KVCacheGroup.from_layers({
        'layer': managers.FullAttentionManager.layer_config(spec)})])
    result = build_attn_metadata([[group]], 1, 2, torch.tensor([0, 2]),
        torch.tensor([0, 2]), 2, torch.tensor([2]), 2, [torch.tensor([[2]])],
        torch.tensor([[4, 5]]), config, dcp_local_seq_lens_cpu_upper_bound=torch.tensor([2]))
    assert result['layer'] is seen[0]
    unpadded = seen[0].unpadded(1, 1)
    assert unpadded.dcp_local_seq_lens_cpu_upper_bound.tolist() == [2]
    assert unpadded.slot_mapping.tolist() == [4]


def test_native_mamba_consumers_recognize_upstream_groups_and_keep_manager_sizing():
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.mamba_utils import get_mamba_groups
    from vllm_hcu.hisparse.legacy_spec import group_spec
    alignment.install_legacy_group_access()
    _, layers = planning_case()
    group = api.KVCacheGroup.from_layers({'kda': layers['kda']})
    config = api.KVCacheConfig(16, [], [group])
    spec = group_spec(group)
    assert isinstance(spec, MambaSpec)
    assert get_mamba_groups(config) == {spec: [0]}
    assert spec.mamba_cache_mode == 'align'
    c, _ = planning_case()
    assert spec.max_num_blocks_per_req(c, 4096) == group.max_num_blocks_per_req(c, 4096)


def test_backend_block_size_adapter_accepts_both_wheel_and_pr_signatures():
    from vllm_hcu.hisparse.upstream.worker_utils import select_common_block_size
    class Old:
        @staticmethod
        def get_supported_kernel_block_sizes(): return [64]
    class New:
        @staticmethod
        def get_supported_kernel_block_sizes(spec): return [64, spec.block_size]
    spec = api.MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=2, dtype=torch.float16)
    assert select_common_block_size(128, [Old, New], [spec, spec]) == 64


def test_single_child_multi_connector_host_budget_and_unsupported_topology(monkeypatch):
    from vllm_hcu.hisparse.upstream.compat import hisparse_host_pool_gib
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    config, _ = planning_case()
    child = {'kv_connector': 'HiSparseConnector', 'kv_connector_extra_config': {'host_pool_gib': 8}}
    config.kv_transfer_config = NS(kv_connector='MultiConnector', kv_connector_extra_config={'connectors': [child]})
    alignment.prepare_config(config)
    assert hisparse_host_pool_gib(config.kv_transfer_config) == 8
    config.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match='DCP=1'):
        alignment.prepare_config(config)
    config.kv_transfer_config.kv_connector_extra_config['connectors'].append(child)
    with pytest.raises(ValueError, match='single HiSparse'):
        alignment.prepare_config(config)


@pytest.mark.parametrize('with_batch', [True, False])
@pytest.mark.parametrize('multi', [True, False])
def test_connector_publishes_actual_batch_before_forward_even_without_sync_loads(
        monkeypatch, with_batch, multi):
    from vllm import forward_context as context
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector as NativeActive
    from vllm_hcu.hisparse.upstream import conn_connector
    order, received = [], []
    class Connector:
        def handle_preemptions(self, meta): order.append('preemptions')
        def bind_connector_metadata(self, meta): order.append('bind')
        def start_load_kv(self, ctx, **kwargs):
            order.append('start'); received.append(kwargs)
        def finish_forward(self): order.append('finish')
    monkeypatch.setattr(conn_connector, 'HiSparseConnector', Connector)
    child = Connector()
    class Multi(Connector):
        def __init__(self): self._connectors = [child]
        def start_load_kv(self, ctx, **kwargs): child.start_load_kv(ctx, **kwargs)
    class Active:
        pre_forward = NativeActive.pre_forward
        _start_load_kv = NativeActive._start_load_kv
        def post_forward(self, *a, **k): order.append('post')
    module = ModuleType('test.worker_connector'); module.ActiveKVConnector = Active
    alignment.install_worker_connector(module)
    active = Active(); active._disabled = False; active._pending_load_start = False
    active.kv_connector = Multi() if multi else child
    active.vllm_config = object()
    metadata = {'layer': object()} if with_batch else None
    batch = NS(idx_mapping=torch.tensor([5, 2]), req_ids=['b', 'a'], num_tokens=3) if with_batch else None
    runner = NS(_hcu_hisparse_batch=batch, _hcu_hisparse_metadata=metadata)
    monkeypatch.setattr(context, 'is_forward_context_available', lambda: False)
    contexts = []
    monkeypatch.setattr(context, 'set_forward_context', lambda meta, config: contexts.append(meta) or nullcontext())
    monkeypatch.setattr(context, 'get_forward_context', lambda: NS(attn_metadata=metadata))
    token = alignment.RUNNER.set(runner)
    try:
        active.pre_forward(NS(kv_connector_metadata=object(), has_sync_kv_loads=False))
        order.append('forward')
        active.post_forward(set())
    finally:
        alignment.RUNNER.reset(token)
    assert order == ['preemptions', 'bind', 'start', 'forward', 'finish', 'post']
    assert not active._pending_load_start and contexts == [metadata]
    assert received[0]['attn_metadata'] is metadata
    assert received[0]['request_state_indices'] is (batch.idx_mapping if with_batch else None)
    assert received[0]['num_tokens'] == (3 if with_batch else 0)


@pytest.mark.parametrize('method,expected', [('eagle3', 1), ('dspark', 2)])
def test_engine_hashes_are_constructed_with_the_allocator_lookahead(monkeypatch, method, expected):
    from vllm import SamplingParams
    from vllm.v1.request import Request
    from vllm.utils.hashing import sha256
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    config, _ = planning_case()
    config.speculative_config = NS(method=method, use_eagle=lambda: True, use_multi_module_mtp=lambda: False)
    module = ModuleType('test.engine')
    class Engine:
        def __init__(self, vllm_config):
            module.init_none_hash(sha256)
            self.hasher = module.get_request_block_hasher(2, sha256)
    module.EngineCore = Engine
    module.init_none_hash = lambda fn: None
    module.get_request_block_hasher = lambda *a: pytest.fail('legacy hasher selected')
    alignment.install_engine(module)
    engine = Engine(config)
    request = Request(request_id='hash', prompt_token_ids=[1, 2, 3, 4],
        sampling_params=SamplingParams(max_tokens=1), pooling_params=None)
    assert len(engine.hasher(request)) == expected
    assert alignment.ENGINE_CONFIG.get() is None


def test_physical_topk_shared_group_converts_once_and_orders_late_indexer(monkeypatch):
    from vllm_hcu.hisparse.upstream import index_group as groups
    order = []
    class Event:
        def __init__(self, name): self.name = name
        def record(self, stream): order.append('record ' + self.name)
    class Stream:
        def wait_event(self, event): order.append('wait ' + event.name)
        def wait_stream(self, stream): order.append('wait stream')
        def __enter__(self): return self
        def __exit__(self, *a): return False
    stream = Stream()
    monkeypatch.setattr(groups, 'current_stream', lambda: stream)
    monkeypatch.setattr(groups, 'in_piecewise_cudagraph', lambda: False)
    converted = []
    def convert(reqs, table, logical, **kwargs):
        converted.append(logical)
        kwargs['out'].copy_(torch.tensor([[18, 19, -1]], dtype=torch.int32))
        kwargs['valid_counts_out'].fill_(2)
    monkeypatch.setattr(groups, 'triton_convert_req_index_to_global_index', convert)
    logical = torch.tensor([[2, 3, -1]], dtype=torch.int32)
    group = groups.SparseMLAIndexGroup(logical, torch.empty_like(logical),
        torch.empty(1, dtype=torch.int32), stream, Event('logical'), Event('physical'), True, 2)
    metadata = NS(req_id_per_token=torch.tensor([0]), block_table=torch.tensor([[4, 9]]), block_size=2)
    group.set_logical_topk_ready(0)
    first = group.convert_logical_to_physical_topk(0, logical, metadata,
        block_stride_rows=2, return_valid_counts=True)
    second = group.convert_logical_to_physical_topk(1, logical, metadata,
        block_stride_rows=2, return_valid_counts=True)
    assert len(converted) == 1
    assert first[0].data_ptr() == second[0].data_ptr() and second[1].tolist() == [2]
    assert order == ['record logical', 'wait logical', 'record physical', 'wait physical', 'wait physical']


@pytest.mark.parametrize('with_output', [False, True])
def test_sparse_prefill_honors_pr_output_buffer_over_old_hcu_kernel_abi(monkeypatch, with_output):
    from vllm_hcu.hisparse.upstream import flashmla_compat, flashmla_sparse
    output = torch.randn(2, 64, 512, dtype=torch.bfloat16)
    logits, lse = torch.randn(2, 64), torch.randn(2, 64)
    def old_kernel(q, kv, indices, scale, d_v, sink, length):
        return output, logits, lse
    monkeypatch.setattr(flashmla_compat, 'native_sparse_fwd', old_kernel)
    impl = object.__new__(flashmla_sparse.FlashMLASparseImpl)
    impl.prefill_padding, impl.softmax_scale = 64, .125
    impl._should_use_bf16_small_head_kernel = lambda *a: False
    buffer = torch.empty_like(output) if with_output else None
    result, result_lse = impl._bf16_flash_mla_kernel(
        torch.zeros(2, 64, 576, dtype=torch.bfloat16),
        torch.zeros(4, 1, 576, dtype=torch.bfloat16),
        torch.tensor([[0, 1], [2, 3]], dtype=torch.int32), out=buffer)
    assert torch.equal(result, output) and torch.equal(result_lse, lse)
    if buffer is not None:
        assert result.data_ptr() == buffer.data_ptr()


def test_kimi_hybrid_packing_uses_all_dsa_rows_and_unpadded_kda_state(monkeypatch):
    from vllm.model_executor.models import ModelRegistry
    from vllm_hcu.hisparse.upstream import compat
    config, _ = planning_case()
    config.model_config.architecture = 'KimiK3ForConditionalGeneration'
    config.model_config.get_head_size = lambda: 576
    config.model_config.hf_text_config.dsa_config = NS(index_head_dim=128)
    config.model_config.hf_text_config.linear_attn_config = {
        'full_attn_layers': [3, 7], 'kda_layers': [0, 1, 2, 4, 5, 6]}
    config.attention_config.resolve_indexer_kv_dtype = lambda default: default
    config.cache_config.cache_dtype = 'fp8_ds_mla'
    config.cache_config.mamba_page_size_padded = 65536
    class Model:
        @staticmethod
        def get_mamba_state_shape_from_config(config): return ((128, 128),)
        @staticmethod
        def get_mamba_state_dtype_from_config(config): return (torch.float16,)
    class Backend:
        @staticmethod
        def get_supported_kernel_block_sizes(): return [64]
    monkeypatch.setattr(ModelRegistry, 'resolve_model_cls', lambda *a, **k: (Model, None))
    monkeypatch.setattr(compat, 'get_mamba_prefill_checkpoint_alignment', lambda c: 1)
    assert alignment.configure_packed_hybrid(config, Backend)
    assert config.cache_config.block_size == config.cache_config.mamba_block_size == 256
    assert config.cache_config.mamba_page_size_padded is None


def test_multiple_resident_groups_keep_one_host_prefix_and_independent_device_rows():
    from vllm.v1.request import RequestStatus
    source = api.MLAAttentionSpec(block_size=2, num_kv_heads=1, head_size=4,
        dtype=torch.float16)
    layers = ['a', 'b']
    groups = [api.KVCacheGroup.from_layers({name:
        managers.HiSparseSourceManager.layer_config(source) for name in layers}, host_resident=True)]
    for name in layers:
        groups.extend([
            api.KVCacheGroup.from_layers({name + '.hisparse_resident':
                managers.HiSparseResidentManager.layer_config(api.HiSparsePageSpec(
                    block_size=4, page_size=32))}, enable_kv_transfer=False),
            api.KVCacheGroup.from_layers({name + '.hisparse_hot':
                managers.HiSparseHotManager.layer_config(api.HiSparseHotPageSpec(
                    block_size=4, page_size=32), blocks_per_request=2)}, enable_kv_transfer=False)])
    config = api.KVCacheConfig(64, [], groups, hisparse_host_num_blocks=32)
    manager = KVCacheManager(config, 64, 4, 2, enable_caching=False)
    c = get_hisparse_coordinator(manager)
    request = NS(request_id='multi', num_tokens=16, num_prompt_tokens=16,
        num_computed_tokens=0, num_in_flight_tokens=0, block_hashes=[], status=RequestStatus.WAITING)
    assert manager.allocate_slots(request, 16) is not None
    assert len(c.resident_managers) == len(c.hot_managers) == 2
    rows = [m.get_residency_row('multi') for m in c.resident_managers]
    assert not ({b.block_id for b in rows[0]} & {b.block_id for b in rows[1]})
    c.advance_scheduled([('multi', 16)])
    ids = [t.transfer_id for t in c.build_offload_command().page_transfers]
    c.update_spills(dict.fromkeys(ids, 4), dict.fromkeys(ids, 3))
    assert c.pending_spills
    c.update_spills({}, dict.fromkeys(ids, 1))
    assert not c.pending_spills and c.request_states['multi'].valid_pages


@pytest.mark.parametrize('dtype,mode', [('auto', api.KVQuantMode.NONE),
    ('bfloat16', api.KVQuantMode.NONE), ('fp8_ds_mla', api.KVQuantMode.FP8_PER_TENSOR),
    ('fp8', api.KVQuantMode.FP8_PER_TENSOR), ('int4_per_token_head', api.KVQuantMode.INT4_PER_TOKEN_HEAD)])
def test_quantization_mapping_uses_builtin_rules_without_new_wheel_registry(dtype, mode):
    assert api.get_kv_quant_mode(dtype) is mode


def test_old_engine_prefix_participation_excludes_auxiliary_hot_and_resident_groups():
    alignment.install_legacy_group_access()
    manager, _ = make_manager()
    groups = manager.kv_cache_config.kv_cache_groups
    assert [g.kv_cache_spec.prefix_cacheable for g in groups] == [True, False, False]
    assert [g.kv_cache_spec.block_size for g in groups if g.kv_cache_spec.prefix_cacheable] == [2]


def test_alignment_takes_priority_over_legacy_gather_flags_and_callbacks(monkeypatch):
    from vllm_hcu.hisparse import sparse_gather
    from vllm_hcu.patch.platform.core_fix import patch_hisparse_sparse_gather as patch
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')
    monkeypatch.setenv('VLLM_HCU_HISPARSE_GATHER', '1')
    assert not sparse_gather.gather_enabled()
    assert not patch.apply_to_module()
    sentinel = object()
    inner = lambda *a, **k: sentinel
    assert sparse_gather.wrap_sparse_fwd(inner)(object(), object(), object(), 1) is sentinel


def test_native_lightop_symbols_work_without_triton(monkeypatch):
    from vllm_hcu.hisparse.upstream.backend import HCUHiSparseBackend
    from vllm_hcu.hisparse.triton import kernels
    monkeypatch.setattr(kernels, 'triton', None)
    for name in ('resolve_residency', 'invalidate_written_slots', 'gather_plan', 'gather_compact'):
        monkeypatch.setattr(torch.ops.lightop, 'hisparse_' + name, lambda *a: None, raising=False)
    HCUHiSparseBackend().check_available()


def test_kimi_self_addressed_indexer_keeps_packed_manager_blocks(monkeypatch):
    from vllm_hcu.hisparse.upstream.binding import resolve_hisparse_specs
    from vllm_hcu.hisparse.upstream.dsa_cache import SelfAddressedMLASpec, KimiK3IndexerBackend
    from vllm_hcu.v1.attention.backends.mla.flashmla_sparse import HcuFlashMLASparseBackend
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    config, _ = planning_case()
    config.cache_config.block_size = 256
    alignment.prepare_config(config)
    source = api.MLAAttentionSpec(block_size=256, num_kv_heads=1, head_size=576,
        dtype=torch.uint8, cache_dtype_str='fp8_ds_mla',
        kv_quant_mode=api.KVQuantMode.FP8_PER_TENSOR, state_content_bytes=656,
        cache_role=api.SparseCacheRole.SPARSE, topk_buffer_width=4)
    indexer = SelfAddressedMLASpec(block_size=256, num_kv_heads=1, head_size=132,
        dtype=torch.uint8, cache_role=api.SparseCacheRole.INDEXER)
    layers = {'attn': managers.FullAttentionManager.layer_config(source),
              'indexer': managers.FullAttentionManager.layer_config(indexer)}
    modules = {'attn': NS(get_attn_backend=lambda: HcuFlashMLASparseBackend),
               'indexer': NS(get_attn_backend=lambda: KimiK3IndexerBackend)}
    resolved = resolve_hisparse_specs(config, layers, modules)
    assert resolved['attn'].spec.block_size == resolved['indexer'].spec.block_size == 256
    assert not resolved['indexer'].spec.uses_slot_mapping
    assert resolved['attn.hisparse_resident'].spec.block_size == 256


@pytest.mark.parametrize('packed_size', [256, 1024])
def test_hisparse_packed_hybrid_dense_draft_maps_read_and_write_pages(monkeypatch, packed_size):
    from dataclasses import replace
    from vllm.v1.attention.backend import MultipleOf
    from vllm_hcu.hisparse.upstream import kv_cache_planning as planner
    from vllm_hcu.hisparse.upstream.binding import resolve_hisparse_specs
    from vllm_hcu.hisparse.upstream.attn_utils import bind_kv_caches
    from vllm_hcu.hisparse.upstream.dsa_cache import SelfAddressedMLASpec, KimiK3IndexerBackend
    from vllm_hcu.hisparse.upstream.worker_utils import (
        AttentionGroup, allocate_kv_cache, map_kv_caches_to_kernel_blocks,
        prepare_kernel_block_sizes, select_common_block_size,
    )
    from vllm_hcu.v1.attention.backends.mla.flashmla import HcuFlashMLABackend
    from vllm_hcu.v1.attention.backends.mla.flashmla_sparse import HcuFlashMLASparseBackend
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    config, original = planning_case()
    config.compilation_config = NS(static_forward_context={})
    config.cache_config.block_size = config.cache_config.mamba_block_size = packed_size
    alignment.prepare_config(config)
    source = api.MLAAttentionSpec(block_size=packed_size, num_kv_heads=1,
        head_size=576, dtype=torch.uint8, cache_dtype_str='fp8_ds_mla',
        kv_quant_mode=api.KVQuantMode.FP8_PER_TENSOR, state_content_bytes=656,
        cache_role=api.SparseCacheRole.SPARSE, topk_buffer_width=4)
    indexer = SelfAddressedMLASpec(block_size=packed_size, num_kv_heads=1,
        head_size=132, dtype=torch.uint8, cache_role=api.SparseCacheRole.INDEXER)
    dense = replace(source, cache_role=None, topk_buffer_width=None,
                    block_stride_alignment=MultipleOf(64))
    layers = {'attn': managers.FullAttentionManager.layer_config(source),
              'indexer': managers.FullAttentionManager.layer_config(indexer),
              'draft': replace(managers.FullAttentionManager.layer_config(dense), is_draft=True),
              'kda': replace(original['kda'], spec=replace(original['kda'].spec, block_size=packed_size))}
    backends = {'attn': HcuFlashMLASparseBackend, 'indexer': KimiK3IndexerBackend,
                'draft': HcuFlashMLABackend}
    modules = {name: NS(get_attn_backend=lambda b=backend: b)
               for name, backend in backends.items()}
    resolved = resolve_hisparse_specs(config, layers, modules)
    assert resolved['draft'].is_draft and resolved['draft'].spec.uses_slot_mapping
    assert all(resolved[name].spec.block_size == packed_size
               for name in ('draft', 'kda', 'attn', 'indexer', 'attn.hisparse_resident'))
    resolved['draft2'] = resolved['draft']
    backends['draft2'] = HcuFlashMLABackend
    groups = planner.get_global_kv_cache_groups(config, [resolved])
    budget = 32 * 1024 * 1024
    planned, = planner.get_kv_cache_configs(config, [resolved], [budget], groups)
    assert max(t.size for t in planned.kv_cache_tensors if not t.host_resident) <= budget
    draft_gid, draft_group = next((i, g) for i, g in enumerate(planned.kv_cache_groups)
                                 if 'draft' in g.layer_names)
    draft_spec = draft_group.kv_cache_specs['draft']
    assert draft_spec.block_size == packed_size
    attn_groups = [[AttentionGroup(backends[name], [name], spec, gid)
                   for name, spec in group.kv_cache_specs.items() if name in backends]
                  for gid, group in enumerate(planned.kv_cache_groups)]
    kernel_sizes = prepare_kernel_block_sizes(planned, attn_groups)
    assert kernel_sizes[draft_gid] == packed_size
    draft_attn = next(g for g in attn_groups[draft_gid] if 'draft' in g.layer_names)
    # create_metadata_builders selects a per-backend size inside the packed group.
    draft_attn.kernel_block_size = select_common_block_size(
        packed_size, [HcuFlashMLABackend], [draft_spec])
    assert draft_attn.kernel_block_size == 64
    ratio = packed_size // 64
    draft_attn.kernel_block_offsets = torch.arange(ratio, dtype=torch.int32)
    draft_attn.kernel_block_table = torch.empty((1, 1, 2 * ratio), dtype=torch.int32)
    monkeypatch.setattr('vllm_hcu.hisparse.upstream.worker_utils.current_platform.is_rocm', lambda: False)
    device_plan = replace(planned, kv_cache_tensors=[t for t in planned.kv_cache_tensors
                                                   if not t.host_resident])
    caches = allocate_kv_cache(device_plan, torch.device('cpu'), api.KVCacheLayout.BLHNC,
                              kernel_sizes, allocate=lambda size: torch.zeros(size, dtype=torch.int8))
    seen = []
    def writer(kv, pe, cache, slots, dtype, scale):
        seen.append(slots)
        if slots is not None:
            valid = slots >= 0
            cache[slots[valid] // 64, 0, slots[valid] % 64] = kv[valid]
    layer = NS(impl=NS(do_kv_cache_update=writer))
    # The original guard stays active unless both the view and writer are wired.
    with pytest.raises(ValueError, match='cannot be split'):
        map_kv_caches_to_kernel_blocks({'draft': caches['draft']}, [draft_attn])
    # Invalid physical strides must still fail with a connected writer.
    cache = caches['draft']
    bad = cache.as_strided((2, *cache.shape[1:]), (cache.stride(0) + 1, *cache.stride()[1:]))
    with pytest.raises(ValueError, match='cannot be split'):
        map_kv_caches_to_kernel_blocks({'draft': bad}, [draft_attn], {'draft': layer})
    layer.bind_kv_cache = lambda cache: setattr(layer, 'kv_cache', cache)
    manager_caches = {'draft': caches['draft']}
    for _ in range(2):  # production bind path; rebind must not double-remap
        assert bind_kv_caches(manager_caches, {'draft': layer}, planned, config,
                              [draft_attn]) is manager_caches
        bound = layer.kv_cache
    assert bound.shape[1:3] == (1, 64)
    assert bound.untyped_storage().data_ptr() == caches['draft'].untyped_storage().data_ptr()
    # Manager slots straddle a 64-token page and a packed manager block.
    slots = torch.tensor([packed_size + 63, packed_size + 64, 2 * packed_size, -1, -7])
    values = torch.tensor([17, 29, 43, 0, 0], dtype=torch.uint8)[:, None].expand(-1, 656)
    layer.impl.do_kv_cache_update(values, None, bound, slots, 'fp8_ds_mla', None)
    stride = draft_attn.kernel_block_stride
    assert seen[-1].tolist() == [stride * 64 + 63, stride * 64 + 64, 2 * stride * 64, -1, -7]
    assert slots.tolist() == [packed_size + 63, packed_size + 64, 2 * packed_size, -1, -7]
    table = draft_attn.map_to_kernel_block_table(torch.tensor([[1, 2]], dtype=torch.int32))
    for i, logical in enumerate(slots[:3].tolist()):
        block, row = divmod(logical, packed_size)
        assert caches['draft'][block, 0, row].eq(values[i]).all()
        page = table[0, (block - 1) * ratio + row // 64]
        assert bound[page, 0, row % 64].eq(values[i]).all()
    assert caches['draft'][1, 0, 62].eq(0).all()
    # Other groups deliberately overlay the pool; the neighbouring layer
    # within this group's packed descriptor must stay untouched.
    assert caches['draft2'].eq(0).all()
    layer.impl.do_kv_cache_update(None, None, bound, None, 'fp8_ds_mla', None)
    assert seen[-1] is None



def test_factory_initialization_takes_speculative_margins_from_real_connector(monkeypatch):
    from vllm_hcu.hisparse.upstream.conn_connector import HiSparseConnector
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    previous, _ = make_manager()
    manager = KVCacheManager(previous.kv_cache_config, 64, 2, 2,
        enable_caching=False, max_in_flight_tokens=8)
    config, _ = planning_case()
    config.model_config.max_model_len = 64
    config.cache_config.block_size = 2
    config.scheduler_config.async_scheduling = True
    config.num_speculative_tokens, config.num_lookahead_tokens = 3, 4
    config.speculative_config = NS(method='dspark', use_eagle=lambda: True,
        use_multi_module_mtp=lambda: False, num_speculative_tokens=3,
        max_num_new_slots_for_drafting=4)
    alignment.prepare_config(config)
    connector = HiSparseConnector(config, KVConnectorRole.SCHEDULER, manager.kv_cache_config)
    runtime = create_reclaim_runtime(NS(kv_cache_manager=manager), connector).install()
    assert runtime.coordinator is connector.connector_scheduler.coordinator
    assert runtime.coordinator.import_step_tokens == 8
    assert runtime.coordinator.num_reprefillable_tokens == 0
    assert runtime.install() is runtime


@pytest.mark.parametrize('order', [('bench', 'sparse'), ('sparse', 'bench'), ('sparse',)])
def test_hisparse_alignment_ignores_decode_bench_sibling_options(monkeypatch, order):
    from copy import deepcopy
    from vllm_hcu.hisparse.upstream import conn_connector
    from vllm_hcu.hisparse.upstream.compat import hisparse_host_pool_gib
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    config, _ = planning_case()
    child = {'kv_connector': 'HiSparseConnector', 'kv_role': 'kv_both',
             'kv_connector_extra_config': {'implementation': 'upstream', 'host_pool_gib': 2,
                                           'device_buffer_size': 16384}}
    bench = {'kv_connector': 'DecodeBenchConnector', 'kv_role': 'kv_both',
             'kv_connector_extra_config': {'fill_mean': .015, 'fill_std': 0.0,
                                           'host_pool_gib': 99, 'device_buffer_size': 1}}
    children = [dict(bench=bench, sparse=child)[name] for name in order]
    original = deepcopy(children)
    config.kv_transfer_config = NS(kv_connector='MultiConnector',
                                  kv_connector_extra_config={'connectors': children})
    assert alignment.connector_extra(config) is child['kv_connector_extra_config']
    alignment.prepare_config(config)
    assert alignment.get_hisparse_config(config).device_buffer_size == 16384
    assert hisparse_host_pool_gib(config.kv_transfer_config) == 2
    assert children == original
    class Sparse: pass
    monkeypatch.setattr(conn_connector, 'HiSparseConnector', Sparse)
    sparse = Sparse()
    runtime = NS(_connectors=[dict(bench=object(), sparse=sparse)[name] for name in order])
    assert alignment.aligned_connector(runtime) is sparse
    with pytest.raises(ValueError, match='exactly one'):
        alignment.aligned_connector(NS(_connectors=[sparse, Sparse()]))


@pytest.mark.parametrize('names', [[], ['DecodeBenchConnector'],
    ['HiSparseConnector', 'HiSparseConnector'],
    ['HiSparseConnector', 'DecodeBenchConnector', 'DecodeBenchConnector'],
    ['HiSparseConnector', 'OffloadingConnector']])
def test_hisparse_alignment_rejects_ambiguous_or_unhandled_siblings(names):
    config, _ = planning_case()
    config.kv_transfer_config = NS(kv_connector='MultiConnector',
        kv_connector_extra_config={'connectors': [{'kv_connector': name} for name in names]})
    with pytest.raises(ValueError, match='single HiSparse'):
        alignment.connector_extra(config)


def test_hisparse_decode_bench_keeps_raw_pages_out_of_fake_prefix_fill(monkeypatch):
    import importlib
    from vllm_hcu.patch.platform.core_fix import patch_decode_bench_connector as patch
    from vllm_hcu.hisparse.upstream import single_type_kv_cache_manager as policy
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    alignment.install_legacy_group_access()
    module = importlib.import_module(patch.TARGET_MODULE)
    cls = module.DecodeBenchConnectorScheduler
    monkeypatch.setattr(cls, 'update_state_after_alloc', cls.update_state_after_alloc)
    patch._arm_aligned_group_selection(module)
    config, _ = planning_case()
    manager, coordinator = make_manager()
    scheduler = cls(config, manager.kv_cache_config)
    # Four source pages; bounded resident/hot groups have fewer real blocks.
    block = lambda i: NS(block_id=i, is_null=i == 0)
    blocks = NS(blocks=[[block(i) for i in (1, 2, 3, 4)],
                        [block(0), block(0), block(5)], [block(6)]])
    request = NS(request_id='fake', num_tokens=8)
    scheduler.update_state_after_alloc(request, blocks, 7)
    assert scheduler._pending_fills == {'fake': (([1, 2, 3, 4], [], []), 7)}
    assert scheduler._filled_requests == {'fake'}
    # Still reject a genuine source-cache shortage rather than masking it.
    blocks.blocks[0] = blocks.blocks[0][:1]
    with pytest.raises(RuntimeError, match='logical prefix exceeds'):
        scheduler.update_state_after_alloc(NS(request_id='bad', num_tokens=8), blocks, 7)
    assert 'bad' not in scheduler._pending_fills


def test_hisparse_import_ack_uses_real_wheel_invalid_block_ids():
    from vllm.v1.outputs import KVConnectorOutput
    from vllm_hcu.hisparse.upstream.conn_connector import HiSparseConnectorScheduler
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    calls = {}
    scheduler.coordinator = NS(host_manager=NS(req_to_blocks={
        'good': [NS(block_id=3)], 'bad': [NS(block_id=7)]}),
        finish_host_import=lambda request_id, **kwargs: calls.update({request_id: kwargs}))
    scheduler.requests = {'good': object(), 'bad': object()}
    output = KVConnectorOutput(finished_recving={'good','bad'}, invalid_block_ids={7})
    assert not hasattr(output, 'failed_recving')
    scheduler.update_connector_output(output)
    assert calls == {'good': {'failed': False, 'restore': True},
                     'bad': {'failed': True, 'restore': True}}
