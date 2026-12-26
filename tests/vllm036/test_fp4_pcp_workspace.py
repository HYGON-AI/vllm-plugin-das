"""CPU integration: native PCP constructors, FP4 row windows and lifetimes.

GPU kernels/transport are explicit doubles. Passing does not certify device
quantization, collective execution, full-model accuracy or OOM elimination.
"""

from hcu_vllm_das.adapter_api import adapter_module as _adapter_module
from types import SimpleNamespace as NS
import weakref

import pytest
import torch

from test_fp4_full_chain import (
    chain, make_attention, bind_cache, metadata, query, lazy_profile_query,
)
validate_config = _adapter_module('fp4_indexer').validate_config
from hcu_vllm_das import fp4_indexer as impl, fp4_indexer_lightop as reader
from hcu_vllm_das import v41_pcp, v41_indexer as scorer


@pytest.fixture(autouse=True)
def pcp_adapter_mode(monkeypatch):
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')


def pcp_config(cfg):
    cfg.parallel_config.prefill_context_parallel_size = 8
    cfg.parallel_config.enable_expert_parallel = True
    cfg.parallel_config.all2all_backend = 'deepep_high_throughput'
    cfg.attention_config.backend = None
    return cfg


@pytest.mark.parametrize('pcp_width', [1, 8])
def test_fp4_backbone_uses_supported_decoder_swa_replay_gate(chain, pcp_width):
    from hcu_vllm_das.models import v41_pcp as models

    cfg = pcp_config(chain.cfg)
    cfg.parallel_config.prefill_context_parallel_size = pcp_width
    cfg.parallel_config.use_ubatching = False
    cfg.cache_config.swa_bounded_replay = True
    backbone = NS(start_layer=0, end_layer=40, use_sequence_parallel=False,
                  config=NS(num_hidden_layers=40, sliding_window=128,
                            engram_layer_ids=[]))
    assert models.HcuV41Fp4Backbone._decoder_replay_supported(backbone, cfg, 36)


@pytest.mark.parametrize('unsupported', ['sequence_parallel', 'microbatch', 'late_engram'])
def test_fp4_decoder_swa_replay_keeps_existing_restrictions(chain, unsupported):
    from hcu_vllm_das.models import v41_pcp as models

    cfg = pcp_config(chain.cfg)
    cfg.parallel_config.use_ubatching = unsupported == 'microbatch'
    cfg.cache_config.swa_bounded_replay = True
    backbone = NS(start_layer=0, end_layer=40,
                  use_sequence_parallel=unsupported == 'sequence_parallel',
                  config=NS(num_hidden_layers=40, sliding_window=128,
                            engram_layer_ids=[37] if unsupported == 'late_engram' else []))
    assert not models.HcuV41Fp4Backbone._decoder_replay_supported(backbone, cfg, 36)


def test_pcp8_without_speculation_and_fp8_route_unchanged(chain, monkeypatch):
    cfg = pcp_config(chain.cfg)
    assert validate_config(cfg) and v41_pcp.validate_config(cfg)
    from hcu_vllm_das.models import v41_pcp as models
    assert models._fp4_attention(cfg) is impl.Fp4PcpAttention
    assert models._FP4_PCP_DECODER_INIT.__globals__['RocmEngram'] is models.HcuV41PcpEngram
    monkeypatch.setenv('HCU_VLLM_FP4_INDEXER_IMPL', 'stock')
    cfg.attention_config.resolve_indexer_kv_dtype = lambda _: 'fp8'
    assert validate_config(cfg) is None
    assert models.select_attention(cfg) is v41_pcp.HcuV41PcpAttention


@pytest.mark.parametrize('pcp', [4, 8])
def test_latest_adapter_native_pcp4_and_pcp8_remain_admitted(chain, pcp):
    cfg = pcp_config(chain.cfg)
    cfg.parallel_config.prefill_context_parallel_size = pcp
    assert validate_config(cfg)


@pytest.mark.parametrize('field,value', [
    ('data_parallel_size', 8), ('tensor_parallel_size', 2),
    ('prefill_context_parallel_size', 2), ('decode_context_parallel_size', 2),
    ('enable_eplb', True), ('enable_expert_parallel', False),
    ('all2all_backend', 'deepep_low_latency')])
def test_pcp_domain_remains_narrow(chain, field, value):
    cfg = pcp_config(chain.cfg)
    setattr(cfg.parallel_config, field, value)
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.parametrize('field,value', [
    ('speculative_config', NS(method='dspark', num_speculative_tokens=5,
                             enable_adaptive_verification=False)),
    ('kv_transfer_config', object())])
def test_pcp_does_not_admit_draft_or_transfer(chain, field, value):
    cfg = pcp_config(chain.cfg)
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.parametrize('ratio', [1, 2])
def test_real_pcp_attention_keeps_native_schedule_and_source_cache(chain, ratio):
    cfg = pcp_config(chain.cfg)
    cfg.model_config.hf_config.compress_ratios = [ratio, 0]
    attention = impl.Fp4PcpAttention(
        vllm_config=cfg, prefix='model.layers.0.self_attn',
        topk_indices_buffer=torch.full((16, 4), -77, dtype=torch.int32))
    assert attention.use_pcp and attention.aux_stream_list is None
    assert attention.forward.__func__ is impl.common.DeepseekV4Attention.forward
    assert attention.backend_cls.supports_pcp()
    assert attention.swa_backend_cls.supports_pcp()
    assert isinstance(attention.indexer, impl.Fp4Indexer)
    assert attention.indexer.indexer_op.use_pcp
    assert attention.indexer.k_cache.head_dim == 68
    assert attention.indexer.k_cache.get_kv_cache_config(cfg).spec.num_states == 64 // ratio


@pytest.mark.parametrize('memory_gib,enabled', [(96, False), (144, True)])
@pytest.mark.parametrize('producer', [True, False])
def test_w4a8_pcp8_short_prefill_row_policy(chain, monkeypatch, memory_gib, enabled, producer):
    cfg = pcp_config(chain.cfg)
    cfg.model_config.quantization = 'hcu_dsv41_ct_w4a8'
    if producer:
        # Exercise the real reader constructor without setting up transport.
        monkeypatch.setattr(v41_pcp.pcp_fork, 'validate_kv_transfer_config', lambda cfg: None)
        cfg.kv_transfer_config = NS(kv_role='kv_producer', kv_connector='MooncakeConnector', kv_connector_module_path=None, is_kv_consumer=False, kv_connector_extra_config={})
    monkeypatch.setattr(torch.cuda, 'get_device_properties',
                        lambda _device: NS(total_memory=memory_gib * 1024**3))
    attention = impl.Fp4PcpAttention(
        vllm_config=cfg, prefix='model.layers.0.self_attn',
        topk_indices_buffer=torch.full((16, 4), -77, dtype=torch.int32))
    assert attention.indexer.indexer_op.fp4_widen_short_prefill is enabled
    assert attention.indexer.indexer_op.fp4_prefill_default is producer


@pytest.mark.parametrize('widen_short_prefill,expected_rows', [(False, [2, 2, 1]), (True, [5])])
@pytest.mark.parametrize('use_candidates', [False, True])
def test_prefill_subchunks_keep_windows_candidates_and_release_scores(
    chain, monkeypatch, use_candidates, widen_short_prefill, expected_rows,
):
    layer = make_attention(chain).indexer.indexer_op
    bind_cache(layer.k_cache)
    meta = metadata(chain, layer.k_cache, prefill=True)
    chunk = meta.prefill.chunks[0]
    # Two independent requests, nonzero window starts, partial final subchunk.
    meta.num_prefill_tokens = 5
    chunk.token_end = 5
    chunk.cu_seqlen_ks = torch.tensor([0, 0, 2, 2, 2], dtype=torch.int32)
    chunk.cu_seqlen_ke = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32)
    layer.max_model_len = 1048576
    layer.fp4_max_logits_bytes = 4 * 32768 * 2
    layer.fp4_widen_short_prefill = widen_short_prefill
    if use_candidates:
        layer.candidate_blocks = torch.arange(10, dtype=torch.int32).reshape(5, 2)
    layer.candidate_block_size = 2
    layer.candidate_write = False
    original_select = scorer._select
    seen, refs = [], []
    def prefill(q, kv, weights, ks, ke, clean, width, *args):
        assert not refs or refs[-1]() is None, 'previous logits still live'
        assert width == 8
        seen.append((ks.clone(), ke.clone(), weights.clone()))
        result = torch.full((len(ks), width), -float('inf'))
        for i, count in enumerate((ke - ks).tolist()):
            result[i, :count] = torch.arange(count, dtype=torch.float32)
        refs.append(weakref.ref(result))
        return result
    banks = []
    def select(logits, starts, ends, out, bank, block, write, *, bounded=False):
        assert bounded == use_candidates
        if bank is not None:
            banks.append(bank.clone())
        # Independently check candidate row alignment, then run production topk.
        assert block == 2 and not write
        original_select(logits, starts, ends, out, None, block, write)
    monkeypatch.setattr(reader, '_providers', reader.Providers(
        reader.providers().gather, prefill, reader.providers().decode, object()))
    monkeypatch.setattr(scorer, '_select', select)
    weights = torch.arange(5 * 32, dtype=torch.float32).reshape(5, 32)
    output = reader.execute(layer, torch.empty(5, 128), query(5), weights)
    assert [len(x[0]) for x in seen] == expected_rows
    assert torch.equal(torch.cat([x[0] for x in seen]), chunk.cu_seqlen_ks)
    assert torch.equal(torch.cat([x[1] for x in seen]), chunk.cu_seqlen_ke)
    assert torch.equal(torch.cat([x[2] for x in seen]), weights)
    if use_candidates:
        assert torch.equal(torch.cat(banks), layer.candidate_blocks)
    else:
        assert not banks
    assert output[:5].tolist() == [[0,-1,-1,-1], [0,1,-1,-1],
                                   [0,-1,-1,-1], [0,1,-1,-1], [0,1,2,-1]]
    assert all(ref() is None for ref in refs)


def test_profile_uses_frozen_capacity_without_current_config(
    chain, monkeypatch, lazy_profile_query,
):
    layer = make_attention(chain).indexer.indexer_op
    assert layer.fp4_decode_rows == 4
    chain.cfg.scheduler_config.max_num_seqs = 99999
    chain.context.attn_metadata = None
    import vllm.config
    from vllm.v1.worker import workspace
    def forbidden():
        raise AssertionError('profile must not consult construction config')
    monkeypatch.setattr(vllm.config, 'get_current_vllm_config', forbidden)
    # The estimate must raise the profile peak without retaining a duplicate
    # persistent workspace that runtime does not consume.
    monkeypatch.setattr(workspace, 'current_workspace_manager', forbidden)
    calls, allocations = [], []
    original_empty = torch.empty
    hidden = original_empty(16, 128)
    profile_query = lazy_profile_query.make(16)
    def allocate(*args, **kwargs):
        calls.append((args, kwargs))
        tensor = original_empty(*args, **kwargs)
        allocations.append(weakref.ref(tensor))
        return tensor
    monkeypatch.setattr(torch, 'empty', allocate)
    reader.execute(layer, hidden, profile_query, None)
    expected = reader.workspace_bytes(
        query_rows=16, decode_rows=4, max_model_len=layer.max_model_len,
        total_seq_lens=layer.max_total_seq_len, topk_tokens=4, num_query_heads=32,
        max_logits_bytes=layer.fp4_max_logits_bytes, physical_page_size=64)
    assert calls == [(((expected,),), dict(dtype=torch.uint8, device=hidden.device))]
    assert allocations[0]() is None
    assert len(lazy_profile_query.rotations) == 1
    assert lazy_profile_query.rotations[0]() is None
    assert profile_query._bf16 is None
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('ratio', [1, 2])
def test_pcp_reindex_layer_shares_source_fp4_cache(chain, ratio):
    cfg = pcp_config(chain.cfg)
    cfg.model_config.hf_config.compress_ratios = [ratio, ratio]
    cfg.model_config.hf_config.index_source_layer_ids = [0, 1]
    layers = [impl.Fp4PcpAttention(vllm_config=cfg,
              prefix=f'model.layers.{i}.self_attn',
              topk_indices_buffer=torch.empty(16, 4, dtype=torch.int32))
              for i in range(2)]
    assert layers[0].indexer.owns_k and not layers[1].indexer.owns_k
    assert layers[0].indexer.k_cache is layers[1].indexer.k_cache
    assert not hasattr(layers[1].indexer, 'wk')


@pytest.mark.parametrize('actual', [0, 1, 3])
def test_pcp_fp4_preserves_empty_rank_and_padding(chain, monkeypatch, actual):
    attn = object.__new__(impl.Fp4PcpAttention)
    torch.nn.Module.__init__(attn)
    attn.swa_cache_layer = NS(prefix='swa')
    chain.context.attn_metadata = {'swa': NS(num_decode_tokens=actual, num_prefill_tokens=0)}
    monkeypatch.setattr(v41_pcp, 'get_forward_context', lambda: chain.context)
    calls = []
    def native(self, q, kv, positions, output):
        calls.append(q.shape[0])
        output.copy_(q * 2)
    monkeypatch.setattr(impl.rocm.DeepseekV41ROCMAiterMLAAttention, 'forward_mqa', native)
    q = torch.ones(5, 1, 128)
    output = torch.full_like(q, 777)
    attn.forward_mqa(q, torch.ones(5, 128), torch.arange(5), output)
    assert calls == ([actual] if actual else [])
    assert output[:actual].eq(2).all() and output[actual:].eq(0).all()


@pytest.mark.parametrize('ratio', [1, 2])
def test_eight_rank_native_preparation_keeps_global_k_local_q(chain, monkeypatch, ratio):
    """Run the real common preparation with a recorded rank-major gather.

    The producer uses the real FP4 method; its final Triton store is captured
    by the existing fixture, so this verifies positions/slots, not GPU math.
    """
    common = impl.common
    cfg = pcp_config(chain.cfg)
    cfg.model_config.hf_config.compress_ratios = [ratio, 0]
    rows = [torch.tensor([r * 2, r * 2 + 1, (15-r)*2, (15-r)*2+1]) for r in range(8)]
    global_positions = torch.cat(rows)
    global_latent = global_positions[:, None].expand(-1, 128).bfloat16()
    global_slots = torch.where((global_positions + 1) % ratio == 0,
                               global_positions // ratio, -1)
    source = impl.Fp4PcpAttention(vllm_config=cfg, prefix='model.layers.0.self_attn',
              topk_indices_buffer=torch.empty(16, 4, dtype=torch.int32)).indexer
    source.k_cache.bind_kv_cache(torch.zeros((2, 1, 64 // ratio, 68), dtype=torch.uint8))
    for rank, positions in enumerate(rows):
        local = positions[:, None].expand(-1, 128).bfloat16()
        monkeypatch.setattr(source.wk, 'forward', lambda x: (x, None))
        events = []
        attn = object.__new__(impl.Fp4PcpAttention)
        torch.nn.Module.__init__(attn)
        attn.use_pcp = True
        attn.aux_stream_list = None
        attn.ln_events = [None, None]
        attn.swa_cache_layer = NS(prefix='swa')
        attn.rotary_emb = attn.indexer_rotary_emb = chain.rope
        attn.n_local_heads, attn.head_dim = 1, 128
        attn._wq_b_proj = lambda qr, scale: qr
        attn._fused_qnorm_rope_kv_insert = lambda q, kv, pos, meta: q
        class Compressor:
            def __call__(self, scores, pos):
                events.append('compress')
                return local
            def insert_cache(self, latent, pos, rope):
                events.append('main_store')
                assert torch.equal(latent, global_latent)
                assert torch.equal(pos, global_positions)
        attn.compressor = Compressor()
        def forward_q(qr, qr_scale, weights, pos, rope):
            events.append('query')
            assert torch.equal(qr, local) and torch.equal(pos, positions)
            return query(4), None, weights
        monkeypatch.setattr(source, 'forward_q', forward_q)
        attn.indexer = source
        def gather(x, dim):
            events.append('gather')
            assert dim == 0 and torch.equal(x, local)
            return global_latent
        def finish(hidden, iq, iqs, iw, q, kv, pos, out):
            events.append('attention')
            assert iq.bf16.shape[0] == 4 and torch.equal(pos, positions)
        attn._sparse_indexer_and_attn = finish
        chain.context.attn_metadata = {
            'swa': NS(cache_positions=global_positions),
            source.k_cache.prefix: NS(slot_mapping=global_slots, max_seq_len=4096)}
        monkeypatch.setattr(common, 'get_forward_context', lambda: chain.context)
        monkeypatch.setattr(common, 'get_pcp_group', lambda: NS(all_gather=gather))
        common.DeepseekV4Attention._prepare_and_attn(
            attn, local, local, local, None, local, torch.ones(4,32), positions,
            torch.empty(4,1,128))
        grid, args, options = chain.kernel.calls[-1]
        assert grid == (32,)
        assert torch.equal(args[0], global_latent)
        assert args[2] is global_positions and args[8] is global_slots
        assert options['USE_FP4'] and options['COMPRESS_RATIO'] == ratio
        assert events == ['compress', 'gather', 'query', 'main_store', 'attention']


@pytest.mark.parametrize('disable', ['stock', 'kill_switch'])
def test_pcp_fp4_honors_adapter_admission(chain, monkeypatch, disable):
    cfg = pcp_config(chain.cfg)
    if disable == 'stock':
        monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'stock')
    else:
        monkeypatch.setenv('HCU_DISABLE_OPS', 'vllm_pcp')
    with pytest.raises(ValueError, match='HCU_VLLM_PCP_IMPL=native'):
        validate_config(cfg)


def test_noncanonical_profile_reuses_frozen_decode_pool(
    chain, monkeypatch, lazy_profile_query,
):
    chain.cfg.model_config.hf_config.compress_ratios = [2, 0]
    layer = make_attention(chain).indexer.indexer_op
    plan = dict(layer.fp4_staging_plan)
    assert plan['page_records'] == 32 and plan['requests'] == 4
    chain.cfg.scheduler_config.max_num_seqs = 99999
    chain.context.attn_metadata = None
    reserved = torch.empty(plan['shape'], dtype=torch.uint8)
    hidden = torch.empty(16, 128)
    profile_query = lazy_profile_query.make(16)
    calls, transient = [], []
    original_empty = torch.empty

    def pool(selected, device):
        calls.append(selected)
        return reserved

    def allocate(*args, **kwargs):
        result = original_empty(*args, **kwargs)
        transient.append(weakref.ref(result))
        return result

    monkeypatch.setattr(reader, '_reserved_pools', {})
    monkeypatch.setattr(reader, '_staging_pool', pool)
    monkeypatch.setattr(torch, 'empty', allocate)
    reader.execute(layer, hidden, profile_query, None)
    assert calls == [plan]
    assert reader._reserved_pools[32] is reserved
    assert len(transient) == 2 and all(ref() is None for ref in transient)
    assert len(lazy_profile_query.rotations) == 1
    assert lazy_profile_query.rotations[0]() is None
    assert profile_query._bf16 is None
    assert not torch.cuda.is_initialized()


def test_fp4_gather_reuses_only_core_continuation_slices(chain):
    from copy import copy

    layer = make_attention(chain).indexer.indexer_op
    bind_cache(layer.k_cache)
    meta = metadata(chain, layer.k_cache, prefill=True)
    chunk = meta.prefill.chunks[0]
    for continuation in (True, False):
        other = copy(chunk)
        other.token_start = meta.prefill.chunks[-1].token_end
        other.token_end = other.token_start + 2
        other.skip_kv_gather = continuation
        meta.prefill.chunks.append(other)
    meta.num_prefill_tokens = 6
    reader.execute(layer, torch.empty(6, 128), query(6), torch.ones(6, 32))
    gathers = [call for call in chain.calls if call[0] == 'gather']
    inputs = [call[2] for call in chain.calls if call[0] == 'prefill']
    assert len(gathers) == 2
    assert len(inputs) == 3 and inputs[0] is inputs[1] and inputs[2] is not inputs[1]
