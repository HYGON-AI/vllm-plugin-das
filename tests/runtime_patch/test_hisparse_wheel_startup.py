# SPDX-License-Identifier: Apache-2.0
"""Regressions for ABI gaps found by the nmz16 aligned serve loop."""
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.hisparse.upstream import flashmla_sparse, sparse_mla_attention


def test_hisparse_fp8_row_width_matches_deployed_wheel_cache_spec():
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    impl = object.__new__(flashmla_sparse.FlashMLASparseImpl)
    spec = MLAAttentionSpec(block_size=1, num_kv_heads=1, head_size=576,
                            dtype=torch.uint8, cache_dtype_str='fp8_ds_mla',
                            state_content_bytes=656)
    assert impl.get_fp8_ds_mla_row_bytes() == spec.page_size_bytes == 656


@pytest.mark.parametrize('factor', [None, 2, 5])
def test_hisparse_workspace_factor_uses_wheel_default_without_config_mutation(factor):
    from vllm.config import AttentionConfig
    attention = AttentionConfig() if factor is None else NS(sparse_mla_prefill_workspace_factor=factor)
    before = vars(attention).copy()
    config = NS(attention_config=attention, model_config=NS(max_model_len=200000))
    assert flashmla_sparse.get_prefill_workspace_size(config) == 200000 * (5 if factor is None else factor)
    assert vars(attention) == before


def test_hisparse_prefill_route_accepts_deployed_attention_fields(monkeypatch):
    from vllm.config import AttentionConfig
    from vllm_hcu.hisparse.upstream.sparse_utils import SparseMLAPrefillRoute
    builder = object.__new__(sparse_mla_attention.SparseMLACommonMetadataBuilder)
    builder.vllm_config = NS(attention_config=AttentionConfig())
    builder.topk_tokens = 4
    builder.use_pcp, builder.dcp_world_size = False, 1
    assert builder._prefill_route(4, 4, torch.tensor([4]), None, False) == SparseMLAPrefillRoute.DENSE_MHA


@pytest.mark.parametrize('tokens', [None, 1, 7])
def test_hisparse_dspark_uses_wheel_query_width_not_drafting_reservations(tokens):
    from vllm.config import SpeculativeConfig, VllmConfig
    from vllm_hcu.hisparse.upstream.compat import max_decode_query_len
    from vllm_hcu.hisparse.upstream.runtime import ResolvedHiSparseConfig
    config = object.__new__(VllmConfig)
    spec = object.__new__(SpeculativeConfig) if tokens else None
    if spec is not None:
        spec.method, spec.num_speculative_tokens = 'dspark', tokens
        spec.parallel_drafting = True
    config.speculative_config = spec
    config.attention_config = NS(hisparse_config=NS(device_buffer_size=16384, eager_host_mirror=False))
    config.scheduler_config = NS(max_num_batched_tokens=256, max_num_seqs=16)
    expected = 1 + (tokens or 0)
    assert max_decode_query_len(config) == config.uniform_decode_query_len == expected
    if tokens == 7:
        assert spec.max_num_new_slots_for_drafting == 6
    resolved = ResolvedHiSparseConfig.from_vllm_config(config, 2048)
    assert resolved.device_buffer_size == 16384


@pytest.mark.parametrize('native', [False, True])
def test_hisparse_shared_memory_guard_matches_selected_resolver(monkeypatch, native):
    from vllm_hcu.hisparse.upstream import runtime
    from vllm_hcu.hisparse.upstream.backend import HCUHiSparseBackend
    monkeypatch.setattr(torch.ops._C_cache_ops, 'hisparse_resolve_residency', object() if native else None, raising=False)
    monkeypatch.setattr(torch.ops.lightop, 'hisparse_resolve_residency', None, raising=False)
    backend = HCUHiSparseBackend()
    assert backend.uses_cuda_residency_shared_memory() is native
    monkeypatch.setattr(runtime, 'get_hisparse_backend', lambda: backend)
    def shared_memory(index):
        assert native, 'CUDA hash table sizing must not gate the Triton resolver'
        return 65536
    monkeypatch.setattr(runtime, 'get_max_shared_memory_bytes', shared_memory)
    config = runtime.ResolvedHiSparseConfig(2048, 16384, 16384, False)
    if native:
        with pytest.raises(ValueError, match='170020 B'):
            runtime._check_residency_shared_memory(torch.device('cuda:0'), config)
    else:
        runtime._check_residency_shared_memory(torch.device('cuda:0'), config)


@pytest.mark.parametrize('mapping', [False, True])
def test_hisparse_hf_dsa_packing_uses_only_loaded_debug_layers(monkeypatch, mapping):
    from vllm_hcu.hisparse.upstream import dsa_cache
    monkeypatch.setattr(dsa_cache, 'kimi_k3_indexer_uses_fp4', lambda config: False)
    dsa = {'index_head_dim': 128}
    linear = {'full_attn_layers': [4, 8, 12, 16],
              'kda_layers': [idx for idx in range(1, 17) if idx % 4]}
    text = NS(num_hidden_layers=12, dsa_config=dsa if mapping else NS(**dsa),
              linear_attn_config=linear if mapping else NS(**linear))
    config = NS(model_config=NS(hf_text_config=text), speculative_config=None,
                parallel_config=NS(tensor_parallel_size=4))
    packed = dsa_cache.packed_dsa_block_size(config, 656, 1024 * 1024, 64)
    assert packed and packed % 64 == 0
    # Removing unloaded layers must not change the resulting physical row.
    filtered = {'full_attn_layers': [4, 8, 12],
                'kda_layers': [idx for idx in range(1, 13) if idx % 4]}
    text.linear_attn_config = filtered if mapping else NS(**filtered)
    assert dsa_cache.packed_dsa_block_size(config, 656, 1024 * 1024, 64) == packed
    assert linear['full_attn_layers'] == [4, 8, 12, 16]


@pytest.mark.parametrize('norm', ['layernorm', 'rmsnorm'])
def test_hisparse_dict_dsa_quantization_guard_reads_actual_values(monkeypatch, norm):
    from vllm_hcu.hisparse.upstream import dsa_cache
    monkeypatch.setattr(dsa_cache, 'dsa_indexer_uses_fp4', lambda config: True)
    config = NS(model_config=NS(hf_text_config=NS(dsa_config={
        'index_k_norm_type': norm, 'index_rope_dim': 0})),
        parallel_config=NS(prefill_context_parallel_size=1))
    if norm == 'layernorm':
        assert dsa_cache.kimi_k3_indexer_uses_fp4(config)
    else:
        with pytest.raises(ValueError, match='fused Kimi K3'):
            dsa_cache.kimi_k3_indexer_uses_fp4(config)


@pytest.mark.parametrize('kind', ['aligned', 'wheel', 'none'])
def test_hisparse_engine_layout_bridge_preserves_native_shape_checks(kind):
    from types import ModuleType
    from vllm.config import CacheConfig
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
    from vllm.v1.kv_cache_interface import FullAttentionSpec
    from vllm_hcu.hisparse import alignment
    from test_hisparse_alignment import planning_case
    class Engine:
        def __init__(self, vllm_config): pass
    module = ModuleType('test.hisparse_layout_engine')
    module.EngineCore = Engine
    module.resolve_kv_cache_layout = resolve_kv_cache_layout
    module.init_none_hash = lambda fn: None
    module.get_request_block_hasher = lambda bs, fn: None
    alignment.install_engine(module)
    config = NS(cache_config=CacheConfig(), kv_transfer_config=None)
    if kind == 'aligned':
        _, layers = planning_case()
        # Include the generated raw resident/hot pages, as workers do after
        # expanding their source layer configs.
        from vllm_hcu.hisparse.upstream.interface import HiSparsePageSpec, HiSparseHotPageSpec
        from vllm_hcu.hisparse.upstream.single_type_kv_cache_manager import HiSparseResidentManager, HiSparseHotManager
        specs = list(layers.values()) + [
            HiSparseResidentManager.layer_config(HiSparsePageSpec(block_size=64, page_size=41984)),
            HiSparseHotManager.layer_config(HiSparseHotPageSpec(block_size=64, page_size=41984), blocks_per_request=256)]
    elif kind == 'wheel':
        specs = [FullAttentionSpec(block_size=64, num_kv_heads=1,
                                  head_size=128, dtype=torch.float16)]
    else:
        specs = None
    layout = module.resolve_kv_cache_layout(config, [['LHBNC', 'BLHNC']], specs)
    assert layout.name == ('BLHNC' if kind == 'aligned' else 'LHBNC')
    assert config.cache_config.kv_cache_layout == layout.name


@pytest.mark.parametrize('row', [-2, 0, 63, 64, -1])
def test_hisparse_resolved_rows_reject_null_block_before_consumption(row):
    from vllm_hcu.hisparse.upstream.runtime import validate_resolved_rows
    rows = torch.tensor([[row, 128]], dtype=torch.int32)
    if row in (-1, 64):
        validate_resolved_rows(rows, 64)
    else:
        with pytest.raises(RuntimeError, match='NULL or invalid cache row'):
            validate_resolved_rows(rows, 64)


@pytest.mark.parametrize('serializer', ['pickle', 'cloudpickle'])
def test_hisparse_worker_alignment_constraints_survive_rpc(serializer):
    import importlib
    from dataclasses import replace
    from vllm.v1.attention.backend import MultipleOf
    from test_hisparse_alignment import planning_case
    from vllm_hcu.hisparse.upstream.kv_cache_planning import get_global_kv_cache_groups
    config, layers = planning_case()
    layers = {name: replace(lc, spec=replace(lc.spec, block_stride_alignment=MultipleOf(64)))
              for name, lc in layers.items()}
    codec = importlib.import_module(serializer)
    received = codec.loads(codec.dumps(layers))
    assert layers == received
    assert all(hash(layers[name]) == hash(received[name]) for name in layers)
    assert all(isinstance(lc.spec.block_stride_alignment, MultipleOf) for lc in received.values())
    get_global_kv_cache_groups(config, [layers, received])
    received['attn'] = replace(received['attn'], spec=replace(received['attn'].spec,
                              block_stride_alignment=MultipleOf(128)))
    with pytest.raises(AssertionError, match="layer='attn'"):
        get_global_kv_cache_groups(config, [layers, received])


def test_hisparse_runner_installs_group_bridge_in_fresh_worker(monkeypatch):
    from types import ModuleType
    from test_hisparse_alignment import make_manager, planning_case
    from vllm_hcu.hisparse import alignment
    from vllm_hcu.hisparse.upstream.interface import KVCacheGroup
    manager, _ = make_manager()
    vllm_config, _ = planning_case()
    monkeypatch.delattr(KVCacheGroup, 'kv_cache_spec', raising=False)
    monkeypatch.delattr(KVCacheGroup, 'is_eagle_group', raising=False)
    class Runner:
        def initialize_kv_cache(self, config):
            assert alignment.RUNNER.get() is self
            return [g.kv_cache_spec.max_num_blocks_per_req(vllm_config, 64)
                    for g in config.kv_cache_groups]
        def prepare_inputs(self): pass
        def execute_model(self): pass
    module = ModuleType('test.hisparse_fresh_worker')
    module.GPUModelRunner = Runner
    alignment.install_runner(module)
    widths = Runner().initialize_kv_cache(manager.kv_cache_config)
    assert widths == [g.max_num_blocks_per_req(vllm_config, 64)
                      for g in manager.kv_cache_config.kv_cache_groups]
    assert alignment.RUNNER.get() is None


@pytest.mark.parametrize('config_name', ['config', 'kv_cache_config'])
def test_hisparse_hcu_allocator_preserves_aligned_owner(monkeypatch, config_name):
    from vllm_hcu.v1 import kv_cache
    from test_hisparse_alignment import make_manager
    manager, _ = make_manager()
    sentinel = object()
    calls = []
    def aligned(**kwargs):
        calls.append(kwargs[config_name])
        return sentinel
    import inspect
    aligned.__signature__ = inspect.Signature([
        inspect.Parameter(config_name, inspect.Parameter.POSITIONAL_OR_KEYWORD)])
    def forbidden(*args, **kwargs):
        raise AssertionError('aligned config reached ordinary HCU allocator')
    monkeypatch.setattr(kv_cache, '_init_legacy_hcu_kv_cache', forbidden)
    monkeypatch.setattr(kv_cache, '_init_modern_hcu_kv_cache', forbidden)
    result = kv_cache._init_hcu_kv_cache(NS(), aligned, (), {config_name: manager.kv_cache_config})
    assert result is sentinel and calls == [manager.kv_cache_config]


def test_hisparse_runner_scopes_explicit_dummy_flag_and_restores_on_error():
    from types import ModuleType
    from vllm_hcu.hisparse import alignment
    seen = []
    class Runner:
        def initialize_kv_cache(self): pass
        def prepare_inputs(self): pass
        def execute_model(self, scheduler, intermediate_tensors=None, dummy_run=False):
            seen.append((alignment.RUNNER.get() is self, alignment.DUMMY_RUN.get()))
            if scheduler == 'fail':
                raise ValueError('injected runner failure')
    module = ModuleType('test.hisparse_dummy_runner'); module.GPUModelRunner = Runner
    alignment.install_runner(module)
    runner = Runner()
    runner.execute_model('dummy', dummy_run=True)
    runner.execute_model('real')
    with pytest.raises(ValueError, match='injected runner'):
        runner.execute_model('fail', None, True)
    assert seen == [(True, True), (True, False), (True, True)]
    assert alignment.RUNNER.get() is None and not alignment.DUMMY_RUN.get()


def test_hisparse_decode_bench_worker_installs_bridge_before_runner(monkeypatch):
    from vllm.config import KVTransferConfig
    from vllm_hcu.hisparse.upstream.interface import KVCacheGroup
    from test_hisparse_alignment import make_manager, planning_case
    from vllm_hcu.patch.platform.core_fix import patch_decode_bench_connector as patch
    import importlib
    module = importlib.import_module(patch.TARGET_MODULE)
    patch.apply_to_module(module)
    manager, _ = make_manager()
    config, _ = planning_case()
    config.kv_transfer_config = KVTransferConfig(kv_connector='DecodeBenchConnector',
        kv_role='kv_both', kv_connector_extra_config={'fill_mean': .015, 'fill_std': 0.0})
    monkeypatch.delattr(KVCacheGroup, 'kv_cache_spec', raising=False)
    monkeypatch.delattr(KVCacheGroup, 'is_eagle_group', raising=False)
    worker = module.DecodeBenchConnectorWorker(config, manager.kv_cache_config)
    assert worker.fill_mean == .015 and worker.fill_std == 0
    assert worker.group_to_layers[0] == ['layer']
    assert len(worker.group_to_layers) == len(manager.kv_cache_config.kv_cache_groups)
    assert all(hasattr(g, 'kv_cache_spec') for g in manager.kv_cache_config.kv_cache_groups)
