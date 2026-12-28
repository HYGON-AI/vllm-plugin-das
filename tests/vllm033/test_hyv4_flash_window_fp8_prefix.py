"""Actual leaf/constructor with explicit control doubles, never GPU numerics."""
import ast
import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest


class Device:
    def __init__(self, kind='cuda', index=2):
        self.type, self.index = kind, index

    def __eq__(self, other):
        return isinstance(other, Device) and (self.type, self.index) == (other.type, other.index)


class Tensor:
    """Shape/ownership recording only; no attention math is simulated."""
    def __init__(self, shape, dtype='bfloat16', device=None, parent=None):
        self.shape, self.dtype = tuple(shape), dtype
        self.device = device or Device()
        self.parent = parent
        self.identity = object()

    @property
    def ndim(self):
        return len(self.shape)

    def stride(self, axis):
        assert axis == -1
        return 1

    def is_contiguous(self):
        return True

    def contiguous(self):
        return self

    def clone(self):
        return Tensor(self.shape, self.dtype, self.device, self)

    def view(self, dtype):
        assert dtype == 'uint8'
        return Tensor(self.shape, dtype, self.device, self)

    def unsqueeze(self, axis):
        dimensions = list(self.shape)
        if axis < 0:
            axis += self.ndim + 1
        dimensions.insert(axis, 1)
        return Tensor(dimensions, self.dtype, self.device, self)

    def __getitem__(self, indices):
        if not isinstance(indices, tuple):
            indices = (indices,)
        if Ellipsis in indices:
            position = indices.index(Ellipsis)
            indices = (*indices[:position], *([slice(None)] * (self.ndim-len(indices)+1)), *indices[position+1:])
        dimensions = []
        for length, selected in zip(self.shape, (*indices, *([slice(None)] * (self.ndim-len(indices))))):
            if isinstance(selected, slice):
                dimensions.append(len(range(*selected.indices(length))))
        return Tensor(dimensions, self.dtype, self.device, self)

    def __bool__(self):
        raise AssertionError('Device values cannot drive the dispatch predicate')

    def __eq__(self, other):
        raise AssertionError('No GPU value comparison is allowed')

    def item(self):
        raise AssertionError('No GPU value read or synchronization is allowed')


class WindowProducer:
    def __init__(self, window=512, device=None):
        self.window = window
        self.topk_indices_buffer = Tensor((8192, 2048), 'int32', device)


class Scheduler:
    def __init__(self, width=None):
        self.config = NS(topk=width)
        self.have_initialized = width is not None


class Provider:
    def __init__(self):
        self.fresh, self.calls = [], []

    def get_metadata(self):
        value = Scheduler()
        self.fresh.append(value)
        return value, None

    def with_kvcache(self, **kwargs):
        self.calls.append(kwargs)
        q, indices = kwargs['q'], kwargs['indices']
        scheduler = kwargs['tile_scheduler_metadata']
        scheduler.config.topk = indices.shape[-1]
        scheduler.have_initialized = True
        return Tensor((*q.shape[:3], 512), device=q.device), Tensor((q.shape[0], q.shape[2], q.shape[1]), device=q.device)


@pytest.fixture
def setup(monkeypatch):
    source = Path(__file__).resolve().parents[2] / 'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/sparse_backend.py'
    tree = ast.parse(source.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FlashSparseImpl')
    provider = Provider()
    cuda = NS(available=True, current=2, architectures={0:'gfx936', 2:'gfx938:sramecc+:xnack-'}, property_reads=[])
    cuda.is_available = lambda: cuda.available
    cuda.current_device = lambda: cuda.current

    def properties(index):
        cuda.property_reads.append(index)
        return NS(gcnArchName=cuda.architectures[index],
                  multi_processor_count={0: 80, 2: 64}[index])
    cuda.get_device_properties = properties

    class Core:
        def __init__(self, *args, **kwargs):
            self._indexer = kwargs.get('indexer')
            self._topk_indices_buffer = kwargs.get('topk_indices_buffer')
            self.kv_cache_dtype = 'fp8_ds_mla'
            self.num_heads = kwargs.get('num_heads', 16)
            self.fp8_decode_padded_heads = 64 if self.num_heads <= 64 else 128
            self.softmax_scale = .25

        @property
        def topk_indices_buffer(self):
            return self._indexer.topk_indices_buffer if self._indexer is not None else self._topk_indices_buffer

        @topk_indices_buffer.setter
        def topk_indices_buffer(self, value):
            self._indexer, self._topk_indices_buffer = None, value

        def _fp8_flash_mla_kernel(self, *args):
            return 'core-output', 'core-lse'

        def _sinks_for_query(self, q, axis, padded):
            return Tensor((padded,), 'float32', q.device)

    package = '_hy4_window_prefix_contract'
    parent = ModuleType(package); parent.__path__ = []
    swa = ModuleType(package+'.swa'); swa.FlashWindowIndexer = WindowProducer
    monkeypatch.setitem(sys.modules, package, parent)
    monkeypatch.setitem(sys.modules, package+'.swa', swa)
    # The optional gfx936 query-concat provider probes real hardware on
    # import. Exercise its normal absence in this window-dispatch double.
    monkeypatch.setitem(sys.modules, 'lightop.kvcache', None)
    # Use the actual PCP admission check in the isolated control package.
    # The TP4 configuration below has no PCP opt-in.
    for dependency in ('fullgraph_runner', 'pcp_runtime', 'indexpool_dynamic_gate'):
        name = package + '.' + dependency
        spec = spec_from_file_location(name, source.with_name(dependency + '.py'))
        module = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)

    def pad(t, values):
        assert values[:3] == (0,0,0)
        return Tensor((*t.shape[:-2], t.shape[-2]+values[3], t.shape[-1]), t.dtype, t.device, t)
    # Keep these original H64/window-width contracts on the rollback path.
    parallel = NS(tensor_parallel_size=4, prefill_context_parallel_size=1,
                  decode_context_parallel_size=1)
    attention = NS(hisparse_config=None)
    namespace = {'fp8_fusions_enabled':lambda:False, '__package__':package, 'CoreSinkImpl':Core, 'torch':NS(cuda=cuda,device=Device,bfloat16='bfloat16',uint8='uint8',int32='int32'), 'F':NS(pad=pad), 'get_current_vllm_config':lambda:NS(parallel_config=parallel,attention_config=attention), 'get_flashmla_ops':lambda:provider, 'is_hcu_platform':lambda:True}
    namespace['small_producer'] = sys.modules[package + '.indexpool_dynamic_gate'].small_producer
    namespace['os'] = os
    module = ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),str(source)+'::<actual-class-control-test>','exec'),namespace)
    cls = namespace['FlashSparseImpl']
    # HiSparse ownership has independent tests; this double does not simulate it.
    monkeypatch.setattr(cls, '_install_hisparse_hook', lambda self:None)

    def make(owner=None, heads=16):
        if owner is None:
            owner = WindowProducer()
        obj = cls(indexer=owner, num_heads=heads)
        q = Tensor((1,384,heads,576))
        cache = Tensor((64,64,656),'uint8')
        indices = Tensor((1,384,2048),'int32')
        metadata = NS(scheduler_metadata=Scheduler(2048),dummy_block_table=object(),cache_lens=object())
        return obj,q,cache,indices,metadata
    return NS(make=make,provider=provider,cuda=cuda,cls=cls,namespace=namespace,attention=attention)


def invoke(values):
    obj,q,cache,indices,metadata = values
    return obj._fp8_flash_mla_kernel(q,cache,indices,metadata)


def test_only_window_metadata_forces_fp8_mixed_on_hisparse():
    source = (Path(__file__).resolve().parents[2] /
              'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/swa.py')
    names = {'FlashSparseMetadataBuilder', 'FlashSWAMetadataBuilder'}
    tree = ast.parse(source.read_text())
    builders = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]

    class CoreBuilder:
        def __init__(self, _spec, _layers, config, _device):
            self.use_hisparse = config.hisparse
            self._hcu_pcp_bf16_prefill = False
            self.fp8_use_mixed_batch = False

    import os
    ns = {'os':os, 'CompactPrefillMetadataBuilder':CoreBuilder, 'is_hcu_platform':lambda:False,
          'AttentionCGSupport':NS(UNIFORM_BATCH=object())}
    exec(compile(ast.Module(body=builders,type_ignores=[]),str(source),'exec'),ns)
    sparse, window = (ns[name] for name in ('FlashSparseMetadataBuilder','FlashSWAMetadataBuilder'))
    hisparse = NS(hisparse=True, speculative_config=None)
    resident = NS(hisparse=False, speculative_config=None)
    assert not sparse(None, [], hisparse, None).fp8_use_mixed_batch
    assert sparse(None, [], resident, None).fp8_use_mixed_batch
    assert window(None, [], hisparse, None).fp8_use_mixed_batch


def test_window_uses_private512_clone_and_fresh_scheduler(setup):
    values = setup.make(); obj,q,cache,indices,metadata = values
    original = (indices.identity,obj.topk_indices_buffer.identity)
    output,lse = invoke(values)
    call = setup.provider.calls[-1]
    assert call['indices'].shape == (1,384,512)
    assert call['indices'].parent.shape == (1,384,512)
    assert call['indices'] is not indices
    assert call['tile_scheduler_metadata'] is not metadata.scheduler_metadata
    assert metadata.scheduler_metadata.config.topk == 2048
    assert call['block_table'] is metadata.dummy_block_table
    assert call['cache_seqlens'] is metadata.cache_lens
    assert call['attn_sink'].shape == (64,)
    assert output.shape == (1,384,16,512) and lse.shape == (1,16,384)
    assert (indices.identity,obj.topk_indices_buffer.identity) == original
    first = call['tile_scheduler_metadata']; reads = list(setup.cuda.property_reads)
    invoke(values)
    assert setup.provider.calls[-1]['tile_scheduler_metadata'] is not first
    assert setup.cuda.property_reads == reads, 'No per-leaf device query'


def test_constructor_qualifies_current_device_not_zero(setup):
    values = setup.make()
    assert values[0]._hcu_window_device == Device('cuda',2)
    assert setup.cuda.property_reads == [2]
    setup.cuda.current = 0
    values = setup.make()
    assert values[0]._hcu_window_device == Device('cuda',0)
    assert setup.cuda.property_reads == [2,0]
    invoke(values)
    assert setup.provider.calls[-1]['indices'].shape[-1] == 2048


@pytest.mark.parametrize('shared_pages', [False, True])
def test_gfx936_hisparse_draft_uses_real_heads_and_window_prefix(setup,shared_pages):
    setup.cuda.current = 0
    setup.attention.hisparse_config = NS()
    setup.namespace['fp8_fusions_enabled'] = lambda: True
    device = Device('cuda',0)
    obj, _, _, _, metadata = setup.make(owner=WindowProducer(device=device))
    q = Tensor((4,6,16,576),device=device)
    cache = Tensor((64,64,656),'uint8',device)
    if shared_pages:
        cache.is_contiguous = lambda: False
        cache.stride = lambda axis: (1385472,656,1)[axis]
        cache.storage_offset = lambda: 4096
    indices = Tensor((4,6,2048),'int32',device)
    result, lse = invoke((obj,q,cache,indices,metadata))
    call = setup.provider.calls[-1]
    assert call['q'].shape == (4,6,16,576)
    assert call['indices'].shape == (4,6,512)
    assert call['tile_scheduler_metadata'] is not metadata.scheduler_metadata
    assert call['cache_seqlens'] is None
    assert result.shape == (4,6,16,512) and lse.shape == (4,16,6)


def test_hidden_gpu_does_not_add_an_architecture_query(setup):
    setup.cuda.available = False
    invoke(setup.make())
    assert not setup.cuda.property_reads
    assert setup.provider.calls[-1]['indices'].shape[-1] == 2048


def test_shared_metadata_interleaves_window_and_compressed(setup):
    window = setup.make(); compressed = setup.make(NS(topk_indices_buffer=Tensor((8192,2048),'int32')))
    metadata = window[-1]; compressed = (*compressed[:-1],metadata)
    invoke(compressed); shared = setup.provider.calls[-1]['tile_scheduler_metadata']
    invoke(window)
    assert setup.provider.calls[-1]['tile_scheduler_metadata'] is not shared
    invoke(compressed)
    assert setup.provider.calls[-1]['tile_scheduler_metadata'] is shared
    assert shared.config.topk == 2048
    assert [x['indices'].shape[-1] for x in setup.provider.calls] == [2048,512,2048]


def test_metadata_none_creates_one_fresh_scheduler_per_call(setup):
    values = setup.make(); values=(*values[:-1],None)
    invoke(values)
    assert len(setup.provider.fresh)==1
    assert setup.provider.calls[-1]['indices'].shape[-1]==512
    assert setup.provider.calls[-1]['block_table'] is None


@pytest.mark.parametrize('mutation', ['owner-none','foreign-subclass','wrong-window','tensor-window','rebound-width','explicit-buffer','owner-device','q-device','cache-device','index-device','fp16','cache-dtype','cache-record','index-dtype','physical-width','q-batch','q-rank','q-heads','q-dim','index-rank','index-rows'])
def test_unqualified_owners_and_layouts_keep_original_call(setup,mutation):
    values=list(setup.make()); obj,q,cache,indices,metadata=values
    if mutation=='owner-none':obj._indexer=None
    elif mutation=='foreign-subclass':
        class Foreign(WindowProducer):pass
        obj._indexer=Foreign()
    elif mutation=='wrong-window':obj._indexer.window=1024
    elif mutation=='tensor-window':obj._indexer.window=Tensor((),'int32')
    elif mutation=='rebound-width':obj._indexer.topk_indices_buffer=Tensor((8192,4096),'int32')
    elif mutation=='explicit-buffer':obj.topk_indices_buffer=Tensor((8192,2048),'int32')
    elif mutation=='owner-device':obj._indexer.topk_indices_buffer.device=Device('cuda',1)
    elif mutation=='q-device':q.device=Device('cuda',1)
    elif mutation=='cache-device':cache.device=Device('cuda',1)
    elif mutation=='index-device':indices.device=Device('cuda',1)
    elif mutation=='fp16':q.dtype='float16'
    elif mutation=='cache-dtype':cache.dtype='float16'
    elif mutation=='cache-record':cache.shape=(64,64,352)
    elif mutation=='index-dtype':indices.dtype='int64'
    elif mutation=='physical-width':indices.shape=(1,384,4096)
    elif mutation=='q-batch':q.shape=(2,384,16,576)
    elif mutation=='q-rank':q.shape=(384,16,576)
    elif mutation=='q-heads':q.shape=(1,384,32,576)
    elif mutation=='q-dim':q.shape=(1,384,16,512)
    elif mutation=='index-rank':indices.shape=(384,2048)
    elif mutation=='index-rows':indices.shape=(1,383,2048)
    # Bad q rank is outside even the existing API, so inspect eligibility only.
    if mutation in ['q-rank','index-rank']:
        assert not obj._use_window_fp8_prefix(q,cache,indices)
        return
    invoke(values)
    call=setup.provider.calls[-1]
    assert call['indices'].shape[-1] == indices.shape[-1]
    assert call['tile_scheduler_metadata'] is metadata.scheduler_metadata
    assert not setup.provider.fresh


def test_owner_buffer_is_resolved_after_draft_rebinding(setup):
    values=setup.make(); obj=values[0]
    invoke(values)
    before=obj._indexer.topk_indices_buffer
    obj._indexer.topk_indices_buffer=Tensor((8192,2048),'int32')
    invoke(values)
    assert obj.topk_indices_buffer is not before
    assert setup.provider.calls[-1]['indices'].shape[-1]==512
    obj.topk_indices_buffer=Tensor((8192,2048),'int32')
    invoke(values)
    assert setup.provider.calls[-1]['indices'].shape[-1]==2048


def test_non_hcu_keeps_inherited_leaf(setup):
    values=setup.make(); values[0]._hcu_ops=None
    assert invoke(values)==('core-output','core-lse')
    assert not setup.provider.calls


@pytest.fixture
def pcp64(setup, monkeypatch):
    """Exercise the actual constructor after the independently tested PCP checks."""
    config = NS(
        additional_config={"hyv4_flash_swa_k512": True, "hy4_flash_supernode16": True},
        parallel_config=NS(tensor_parallel_size=1, prefill_context_parallel_size=16,
                           enable_expert_parallel=True, data_parallel_size=1,
                           pipeline_parallel_size=1, decode_context_parallel_size=1),
        kv_transfer_config=NS(kv_role="kv_producer"),
        attention_config=setup.attention,
        speculative_config=None,
    )
    pcp = sys.modules[setup.namespace["__package__"] + ".pcp_runtime"]
    monkeypatch.setattr(pcp, "enabled", lambda cfg: cfg is config)
    monkeypatch.setattr(pcp, "require_worker", lambda device: None)
    monkeypatch.setattr(pcp, "require_core_contract", lambda: None)
    setup.namespace["get_current_vllm_config"] = lambda: config
    setup.namespace["fp8_fusions_enabled"] = lambda: True
    setup.provider.source = "flash_mla.flash_mla_interface"
    setup.config = config
    return setup


def test_real64_default_preserves_full_width(setup):
    values = setup.make(heads=64)
    assert not values[0]._hcu_pcp_swa_k512
    invoke(values)
    call = setup.provider.calls[-1]
    assert call["indices"].shape[-1] == 2048
    assert call["tile_scheduler_metadata"] is values[-1].scheduler_metadata


def test_real64_pcp_admission(pcp64, monkeypatch):
    impl = pcp64.make(heads=64)[0]
    cfg = pcp64.config
    assert impl._hcu_pcp_swa_k512
    assert impl._hcu_small_head_counts == (8, 16)
    assert not pcp64.make(heads=32)[0]._hcu_pcp_swa_k512
    for key, value in (("hyv4_flash_swa_k512", False), ("hyv4_flash_swa_k512", 1),
                       ("hy4_flash_supernode16", False)):
        with monkeypatch.context() as patch:
            patch.setitem(cfg.additional_config, key, value)
            assert not impl._allow_pcp_swa_k512(cfg)
    for obj, key, value in (
        (cfg.kv_transfer_config, "kv_role", "kv_consumer"),
        (cfg.parallel_config, "tensor_parallel_size", 2),
        (cfg.parallel_config, "prefill_context_parallel_size", 8),
        (cfg.parallel_config, "data_parallel_size", 16),
        (cfg.parallel_config, "pipeline_parallel_size", 2),
        (cfg.parallel_config, "decode_context_parallel_size", 2),
        (cfg.parallel_config, "enable_expert_parallel", False),
        (cfg, "speculative_config", NS(method="dfly")),
        (cfg.attention_config, "hisparse_config", NS()),
        (impl, "kv_cache_dtype", "fp8"),
        (pcp64.provider, "source", "other-provider"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            assert not impl._allow_pcp_swa_k512(cfg)
    pcp64.cuda.current = 0  # gfx936
    assert not pcp64.make(heads=64)[0]._hcu_pcp_swa_k512
    pcp64.cuda.current = 2
    pcp64.namespace["is_hcu_platform"] = lambda: False
    assert not pcp64.make(heads=64)[0]._hcu_pcp_swa_k512


@pytest.mark.parametrize("rows", [1, 7])
def test_real64_pcp_private_dense_indices_and_scheduler(pcp64, rows):
    # Use actual CPU storage and a vendor double that mutates the indices.
    import torch

    impl, _, _, _, meta = pcp64.make(heads=64)
    reads = list(pcp64.cuda.property_reads)
    pcp64.namespace["torch"] = torch
    impl._hcu_window_device = impl._hcu_small_head_device = torch.device("cpu")
    q = torch.zeros((1, rows, 64, 576), dtype=torch.bfloat16)
    cache = torch.empty((5, 64, 656), dtype=torch.uint8)[1::2]
    logical = torch.full((rows + 1, 2048), -1, dtype=torch.int32)
    physical = torch.full((1, rows, 2048), -1, dtype=torch.int32)
    values = torch.arange(512, dtype=torch.int32)
    logical[:rows, :512] = values + 79050
    physical[..., :512] = values
    owner = impl._indexer
    owner.topk_indices_buffer = logical
    before_logical, before_physical = logical.clone(), physical.clone()
    original = pcp64.provider.with_kvcache

    def vendor(**kwargs):
        out = original(**kwargs)
        indices = kwargs["indices"]
        assert indices.untyped_storage().data_ptr() != physical.untyped_storage().data_ptr()
        assert indices.untyped_storage().data_ptr() != logical.untyped_storage().data_ptr()
        assert torch.equal(indices, before_physical[..., :indices.shape[-1]])
        if indices.shape[-1] == 512:
            assert indices.stride() == (rows * 512, 512, 1)
        indices.fill_(73)
        return out

    pcp64.provider.with_kvcache = vendor
    for metadata in (meta, None, meta):
        assert not impl._use_fp8_small_heads(q, cache, physical)
        invoke((impl, q, cache, physical, metadata))
        call = pcp64.provider.calls[-1]
        assert call["q"] is q and call["attn_sink"].shape == (64,)
        assert call["indices"].shape == (1, rows, 512)
        assert call["tile_scheduler_metadata"] is not meta.scheduler_metadata
        assert call["tile_scheduler_metadata"] is pcp64.provider.fresh[-1]
        assert call["block_table"] is (None if metadata is None else meta.dummy_block_table)
        assert call["cache_seqlens"] is (None if metadata is None else meta.cache_lens)
    assert len({id(x) for x in pcp64.provider.fresh}) == 3
    assert meta.scheduler_metadata.config.topk == 2048
    assert torch.equal(logical, before_logical) and torch.equal(physical, before_physical)
    assert reads == pcp64.cuda.property_reads

    # Reject malformed or non-page-aligned layouts and a replaced producer.
    assert not impl._use_window_fp8_prefix(q, cache[:, :32], physical)
    assert not impl._use_window_fp8_prefix(q, cache[:0], physical)
    misaligned = torch.empty(64*656+1, dtype=torch.uint8)[1:].view(1, 64, 656)
    assert not impl._use_window_fp8_prefix(q, misaligned, physical)
    unaligned_q = torch.empty(q.numel()+1, dtype=q.dtype)[1:].view(q.shape)
    assert not impl._use_window_fp8_prefix(unaligned_q, cache, physical)
    assert not impl._use_window_fp8_prefix(q.expand(2, -1, -1, -1), cache, physical)
    assert not impl._use_window_fp8_prefix(q[:, :, :32], cache, physical)
    assert not impl._use_window_fp8_prefix(q[:, :, :16], cache, physical)
    assert not impl._use_window_fp8_prefix(q, cache, physical[..., :512])
    owner.topk_indices_buffer = logical[:rows-1]
    assert not impl._use_window_fp8_prefix(q, cache, physical)
    owner.topk_indices_buffer = logical
    impl._indexer = NS(topk_indices_buffer=logical)
    invoke((impl, q, cache, physical, meta))
    assert pcp64.provider.calls[-1]["indices"].shape == (1, rows, 2048)
    assert pcp64.provider.calls[-1]["tile_scheduler_metadata"] is meta.scheduler_metadata
    assert torch.equal(physical, before_physical)
