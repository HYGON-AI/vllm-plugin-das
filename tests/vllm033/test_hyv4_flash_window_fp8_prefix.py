"""Actual leaf/constructor with explicit control doubles, never GPU numerics."""
import ast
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


class CompressedProducer(NS):
    pass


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
    # Keep the optional KV writer from probing for hardware in this CPU fixture.
    monkeypatch.setitem(sys.modules, 'lightop', None)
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
    compressed = ModuleType(package + '.compressed_indexer')
    compressed.FlashCompressedIndexer = CompressedProducer
    monkeypatch.setitem(sys.modules, compressed.__name__, compressed)
    pcp = ModuleType(package + '.pcp_runtime')
    pcp.enabled = lambda config: config.parallel_config.prefill_context_parallel_size > 1
    pcp.require_core_contract = lambda: None
    pcp.require_worker = lambda device: None
    monkeypatch.setitem(sys.modules, pcp.__name__, pcp)
    runner_name = package + '.fullgraph_runner'
    spec = spec_from_file_location(runner_name, source.with_name('fullgraph_runner.py'))
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setitem(sys.modules, runner_name, runner)

    def pad(t, values):
        assert values[:3] == (0,0,0)
        return Tensor((*t.shape[:-2], t.shape[-2]+values[3], t.shape[-1]), t.dtype, t.device, t)
    # Keep these original H64/window-width contracts on the rollback path.
    parallel = NS(tensor_parallel_size=4, prefill_context_parallel_size=1,
                  decode_context_parallel_size=1)
    attention = NS(hisparse_config=None)
    namespace = {'fp8_fusions_enabled':lambda:False, '__package__':package, 'CoreSinkImpl':Core, 'torch':NS(cuda=cuda,device=Device,bfloat16='bfloat16',uint8='uint8',int32='int32'), 'F':NS(pad=pad), 'get_current_vllm_config':lambda:NS(parallel_config=parallel,attention_config=attention), 'get_flashmla_ops':lambda:provider, 'is_hcu_platform':lambda:True}
    module = ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),str(source)+'::<actual-class-control-test>','exec'),namespace)
    namespace["logger"] = NS(info_once=lambda *_: None)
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
    return NS(make=make,provider=provider,cuda=cuda,cls=cls,namespace=namespace,attention=attention,parallel=parallel)


def invoke(values):
    obj,q,cache,indices,metadata = values
    return obj._fp8_flash_mla_kernel(q,cache,indices,metadata)


def test_only_window_metadata_forces_fp8_mixed_on_hisparse(monkeypatch):
    source = (Path(__file__).resolve().parents[2] /
              'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/swa.py')
    names = {'FlashSparseMetadataBuilder', 'FlashSWAMetadataBuilder'}
    tree = ast.parse(source.read_text())
    builders = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]

    class CoreBuilder:
        def __init__(self, _spec, _layers, config, _device):
            self.use_hisparse = config.hisparse
            self.fp8_use_mixed_batch = False

    package = '_hy4_window_metadata'
    monkeypatch.setitem(sys.modules, package, ModuleType(package))
    monkeypatch.setitem(sys.modules, package+'.dfly_adaptive', NS(requested=lambda spec: False))
    ns = {'__package__':package, '__name__':package+'.swa',
          'CompactPrefillMetadataBuilder':CoreBuilder, 'is_hcu_platform':lambda:False,
          'AttentionCGSupport':NS(UNIFORM_BATCH=object())}
    exec(compile(ast.Module(body=builders,type_ignores=[]),str(source),'exec'),ns)
    sparse, window = (ns[name] for name in ('FlashSparseMetadataBuilder','FlashSWAMetadataBuilder'))
    assert not sparse(None,[],NS(hisparse=True, speculative_config=None),None).fp8_use_mixed_batch
    assert sparse(None,[],NS(hisparse=False, speculative_config=None),None).fp8_use_mixed_batch
    assert window(None,[],NS(hisparse=True, speculative_config=None),None).fp8_use_mixed_batch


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
    # On gfx936 the H16 fallback still owns the concat copy. With
    # fusions off it must not opt into the H4/H8 window implementation.
    assert values[0]._hcu_query_concat_device == Device('cuda',0)
    assert values[0]._hcu_window_device is None
    assert setup.cuda.property_reads == [2,0]
    invoke(values)
    assert setup.provider.calls[-1]['indices'].shape[-1] == 2048
    assert setup.make(heads=8)[0]._hcu_window_device == Device('cuda',0)
    assert setup.cuda.property_reads == [2,0,0]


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
        assert obj._window_fp8_width(q,cache,indices) is None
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


@pytest.mark.parametrize('case', ['valid', 'small', 'rollback', 'master_off', 'd_model', 'invariant',
                                  'hisparse', 'ep_off', 'pcp4', 'compressed',
                                  'padded', 'too_many_rows', 'different_owner',
                                   'few', 'boundary', 'irregular'])
def test_pcp_h64_swa_has_own_scheduler(setup, case):
    parallel = setup.parallel
    parallel.tensor_parallel_size = 1
    parallel.prefill_context_parallel_size = {'pcp4': 4, 'd_model': 1}.get(case, 8)
    parallel.enable_expert_parallel = case != 'ep_off'
    setup.cuda.current = 0
    cfg = NS(parallel_config=parallel,
             kv_transfer_config=None if case == 'ep_off' else NS(
                 kv_role='kv_consumer' if case == 'd_model' else 'kv_producer'),
             attention_config=NS(hisparse_config={} if case == 'hisparse' else None))
    setup.namespace.update(
        get_current_vllm_config=lambda: cfg,
        fp8_fusions_enabled=lambda: case != 'master_off',
        envs=NS(VLLM_BATCH_INVARIANT=case == 'invariant'),
        _flag=lambda name, default: default and case != 'rollback',
    )
    dev = Device('cuda', 0)
    owner = WindowProducer(window=511 if case == 'different_owner' else 512, device=dev)
    heads = 32 if case == 'compressed' else 64
    t = {'too_many_rows': 1025, 'small': 128, 'few': 63,
         'boundary': 64, 'irregular': 513}.get(case, 1024)
    obj, _, _, _, meta = setup.make(owner, heads)
    if case == 'compressed':
        obj._indexer = CompressedProducer(topk_indices_buffer=owner.topk_indices_buffer)
    q = Tensor((1, t, heads, 576), device=dev)
    cache = Tensor((4096, 64, 656), 'uint8', dev)
    if case == 'padded':
        cache.is_contiguous = lambda: False
    indices = Tensor((1, t, 2048), 'int32', dev)
    narrow = case in ('valid', 'small', 'ep_off', 'pcp4', 'boundary', 'irregular', 'd_model')
    assert not obj._use_fp8_small_heads(q, cache, indices)
    invoke((obj, q, cache, indices, meta))
    call = setup.provider.calls[-1]
    assert call['indices'].shape[-1] == (512 if narrow else 2048)
    # The compressed 32-head path also owns a scheduler, with the full K2048.
    assert (call['tile_scheduler_metadata'] is not meta.scheduler_metadata) == (
        narrow or case == 'compressed'
    )
    assert call['q'].shape[2] == heads
    assert meta.scheduler_metadata.config.topk == 2048
    assert indices.shape[-1] == 2048


@pytest.mark.parametrize('case', ['on', 'off', 'rollback', 'non_contiguous', 'd', 'short_index',
                                   'invariant', 'pcp4', 'ep_off', 'hisparse'])
def test_h32_reuses_only_real_head_leaf(setup, case):
    p = setup.parallel
    p.tensor_parallel_size, p.prefill_context_parallel_size, p.enable_expert_parallel = 1, 8, True
    if case == 'pcp4':
        p.tensor_parallel_size, p.prefill_context_parallel_size = 2, 4
    if case == 'ep_off':
        p.enable_expert_parallel = False
    if case == 'd':
        p.prefill_context_parallel_size = 1
    if case == 'hisparse':
        setup.attention.hisparse_config = {}
    setup.cuda.current = 0
    cfg = NS(parallel_config=p, attention_config=setup.attention, kv_transfer_config=None)
    setup.namespace.update(
        get_current_vllm_config=lambda: cfg,
        fp8_fusions_enabled=lambda: case != 'off',
        envs=NS(VLLM_BATCH_INVARIANT=case == 'invariant'),
        _flag=lambda name, default: default and case != 'rollback',
    )
    dev = Device('cuda', 0)
    owner = CompressedProducer(topk_indices_buffer=Tensor((8192, 2048), 'int32', dev))
    impl, _, _, _, meta = setup.make(owner, 32)
    q = Tensor((1, 1024, 32, 576), device=dev)
    cache = Tensor((512, 64, 656), 'uint8', dev)
    if case == 'non_contiguous':
        cache.is_contiguous = lambda: False
    width = 512 if case == 'short_index' else 2048
    ids = Tensor((1, 1024, width), 'int32', dev)
    assert not impl._use_fp8_small_heads(q, cache, ids)
    out, lse = invoke((impl, q, cache, ids, meta))
    call = setup.provider.calls[-1]
    real_heads = case in ('on', 'pcp4', 'ep_off', 'd')
    assert call['q'].shape[2] == (32 if real_heads else 64)
    assert (call['tile_scheduler_metadata'] is not meta.scheduler_metadata) == real_heads
    assert call['indices'].shape[-1] == width
    assert out.shape == (1, 1024, 32, 512) and lse.shape == (1, 32, 1024)


def d4_window(setup, monkeypatch, *, flag=None, small=None, consumer=True, dfly=True,
              adaptive=False, invariant=False, master=True, hisparse=False, heads=32,
              tp=2, pcp=1):
    setup.cuda.current = 0
    setup.cuda.is_current_stream_capturing = lambda: True
    device = Device('cuda', 0)
    ns = setup.namespace
    for name, fn in [
        ('tp_dp_graph', {'native_pd_consumer_requested': lambda cfg: consumer}),
        ('tp_dp_dfly_graph', {'enabled': lambda cfg: dfly}),
    ]:
        monkeypatch.setitem(sys.modules, ns['__package__']+'.'+name, NS(**fn))
    config = ns['get_current_vllm_config']()
    parallel = config.parallel_config
    parallel.tensor_parallel_size = tp
    parallel.prefill_context_parallel_size = pcp
    parallel.data_parallel_size = 2
    parallel.pipeline_parallel_size = 1
    parallel.enable_expert_parallel = False
    config.speculative_config = NS(enable_adaptive_verification=adaptive)
    ns['get_current_vllm_config'] = lambda: config
    flags = {
        'HCU_HY4_FLASH_D4_SWA_H32': flag,
        'HCU_HY4_FLASH_D4_SWA_SMALL_H32': small,
    }
    ns['_flag'] = lambda key, default: default if flags.get(key) is None else flags[key]
    config.attention_config.hisparse_config = {} if hisparse else None
    ns['fp8_fusions_enabled'] = lambda: master
    ns['envs'] = NS(VLLM_BATCH_INVARIANT=invariant)
    obj, _, _, _, metadata = setup.make(WindowProducer(device=device), heads)
    cache = Tensor((256, 64, 656), 'uint8', device)
    return obj, cache, metadata, device


@pytest.mark.parametrize('t', [6, 24, 36, 42, 48, 54, 96, 1024])
def test_d4_window_shape_and_ownership(setup, monkeypatch, t):
    obj, cache, metadata, device = d4_window(setup, monkeypatch, small=False)
    q = Tensor((1, t, 32, 576), device=device)
    indices = Tensor((1, t, 2048), 'int32', device)
    out, lse = invoke((obj, q, cache, indices, metadata))
    assert out.shape == (1, t, 32, 512) and lse.shape == (1, 32, t)
    call = setup.provider.calls[-1]
    use = 40 < t <= 512
    assert obj._hcu_d4_capture_rows == ({t} if use else set())
    assert call['q'].shape[2] == (32 if use else 64)
    assert call['indices'].shape[2] == (512 if use else 2048)
    assert (call['tile_scheduler_metadata'] is metadata.scheduler_metadata) == (not use)
    assert metadata.scheduler_metadata.config.topk == 2048
    assert indices.shape[-1] == 2048
    obj.topk_indices_buffer = obj.topk_indices_buffer
    invoke((obj, q, cache, indices, metadata))
    assert setup.provider.calls[-1]['q'].shape[2] == 64
    assert setup.provider.calls[-1]['indices'].shape[2] == 2048


@pytest.mark.parametrize('kwargs', [
    {'flag': False}, {'master': False}, {'hisparse': True}, {'invariant': True},
])
def test_d4_respects_rollback_and_incompatible_layout(setup, monkeypatch, kwargs):
    obj, cache, metadata, device = d4_window(setup, monkeypatch, **kwargs)
    assert not obj._hcu_d4_window
    q = Tensor((1, 48, 32, 576), device=device)
    indices = Tensor((1, 48, 2048), 'int32', device)
    invoke((obj, q, cache, indices, metadata))
    call = setup.provider.calls[-1]
    assert call['q'].shape[2] == 64 and call['indices'].shape[2] == 2048


@pytest.mark.parametrize('heads,width', [(16, 2048), (16, 2176), (32, 2176)])
def test_d4_preserves_compressed_and_draft(setup, monkeypatch, heads, width):
    obj, cache, _, device = d4_window(setup, monkeypatch)
    q = Tensor((1, 48, heads, 576), device=device)
    indices = Tensor((1, 48, width), 'int32', device)
    invoke((obj, q, cache, indices, None))
    call = setup.provider.calls[-1]
    assert call['q'].shape[2] == 64 and call['indices'].shape[2] == width
    assert not obj._hcu_d4_capture_rows


@pytest.mark.parametrize('t', [1, 3, 4, 6, 8, 12, 18, 24, 32, 40, 41, 42, 48, 64, 96, 192, 512, 513])
def test_d4_small_preserves_split_k_and_scheduler(setup, monkeypatch, t):
    obj, cache, metadata, device = d4_window(setup, monkeypatch, consumer=False, dfly=False)
    q = Tensor((1, t, 32, 576), device=device)
    indices = Tensor((1, t, 2048), 'int32', device)
    small = 4 <= t <= 40
    cropped = 40 < t <= 512
    for meta in (metadata, None):
        out, lse = invoke((obj, q, cache, indices, meta))
        call = setup.provider.calls[-1]
        assert out.shape == (1, t, 32, 512) and lse.shape == (1, 32, t)
        assert call['q'].shape[2] == (32 if small or cropped else 64)
        assert call['indices'] is not indices
        assert call['indices'].shape[-1] == (512 if cropped else 2048)
        reused = call['tile_scheduler_metadata'] is metadata.scheduler_metadata
        assert reused == (meta is not None and not (small or cropped))
        assert metadata.scheduler_metadata.config.topk == 2048
    assert obj._hcu_d4_capture_rows == ({t} if cropped else set())
    assert obj._hcu_d4_full_width_rows == ({t} if small else set())
    obj.topk_indices_buffer = obj.topk_indices_buffer
    invoke((obj, q, cache, indices, metadata))
    assert setup.provider.calls[-1]['q'].shape[2] == 64


@pytest.mark.parametrize('kwargs', [
    {'flag': False}, {'master': False}, {'hisparse': True}, {'invariant': True},
])
def test_small_respects_rollback_and_incompatible_layout(setup, monkeypatch, kwargs):
    obj, cache, metadata, device = d4_window(setup, monkeypatch, small=True, **kwargs)
    q = Tensor((1, 6, 32, 576), device=device)
    ids = Tensor((1, 6, 2048), 'int32', device)
    invoke((obj, q, cache, ids, metadata))
    assert setup.provider.calls[-1]['q'].shape[2] == 64


@pytest.mark.parametrize('heads,width', [(16, 2048), (16, 2176), (32, 2176)])
def test_small_keeps_draft_and_compressed_layout(setup, monkeypatch, heads, width):
    obj, cache, metadata, device = d4_window(setup, monkeypatch, small=True)
    q = Tensor((1, 12, heads, 576), device=device)
    ids = Tensor((1, 12, width), 'int32', device)
    invoke((obj, q, cache, ids, metadata))
    call = setup.provider.calls[-1]
    assert call['q'].shape[2] == 64 and call['indices'].shape[-1] == width
    assert not obj._hcu_d4_full_width_rows


@pytest.mark.parametrize("t,pad", [(1, 64), (3, 64), (4, 32), (6, 32), (24, 32),
                                   (80, 32), (81, 16), (96, 16), (512, 16), (513, 64)])
@pytest.mark.parametrize("width", [2048, 2176])
def test_local_h16_uses_private_scheduler_and_keeps_all_indices(setup, monkeypatch, t, pad, width):
    obj, cache, metadata, device = d4_window(setup, monkeypatch, heads=16)
    metadata.scheduler_metadata.config.topk = width
    q = Tensor((1, t, 16, 576), device=device)
    ids = Tensor((1, t, width), "int32", device)
    for meta in (metadata, None):
        out, lse = invoke((obj, q, cache, ids, meta))
        call = setup.provider.calls[-1]
        assert out.shape == (1, t, 16, 512) and lse.shape == (1, 16, t)
        assert call["q"].shape[2] == call["attn_sink"].shape[0] == pad
        assert call["indices"].shape == ids.shape and call["indices"] is not ids
        reused = call["tile_scheduler_metadata"] is metadata.scheduler_metadata
        assert reused == (meta is not None and pad == 64)
        assert metadata.scheduler_metadata.config.topk == width


@pytest.mark.parametrize("case", ["master", "invariant", "hisparse", "cache", "width", "batch", "dtype"])
def test_local_h16_fallback(setup, monkeypatch, case):
    obj, cache, metadata, dev = d4_window(
        setup, monkeypatch, heads=16, master=case != "master",
        invariant=case == "invariant", hisparse=case == "hisparse",
    )
    batch = 2 if case == "batch" else 1
    q = Tensor((batch, 96, 16, 576), device=dev)
    if case == "cache":
        cache.is_contiguous = lambda: False
    ids = Tensor((batch, 96, 512 if case == "width" else 2048),
                 "int64" if case == "dtype" else "int32", dev)
    invoke((obj, q, cache, ids, metadata))
    assert setup.provider.calls[-1]["q"].shape[2] == 64


@pytest.mark.parametrize("tp,pcp", [(1, 1), (1, 4), (2, 2), (2, 4), (4, 1)])
@pytest.mark.parametrize("rows,heads,expected,k", [
    (48, 32, 32, 512), (24, 32, 32, 2048), (63, 64, 64, 2048), (64, 64, 64, 512),
])
def test_window_uses_local_layout_for_both_roles(
    setup, monkeypatch, tp, pcp, rows, heads, expected, k,
):
    obj, cache, meta, device = d4_window(setup, monkeypatch, tp=tp, pcp=pcp, heads=heads)
    q = Tensor((1, rows, heads, 576), device=device)
    ids = Tensor((1, rows, 2048), "int32", device)
    invoke((obj, q, cache, ids, meta))
    call = setup.provider.calls[-1]
    assert (call["q"].shape[2], call["indices"].shape[-1]) == (expected, k)


@pytest.mark.parametrize("pcp", [1, 2, 4])
@pytest.mark.parametrize("window_flag", [True, False])
def test_compressed_h32_never_bypasses_short_or_disabled_window(
    setup, monkeypatch, pcp, window_flag,
):
    obj, cache, meta, device = d4_window(
        setup, monkeypatch, pcp=pcp, flag=window_flag, small=False,
    )
    q = Tensor((1, 24, 32, 576), device=device)
    ids = Tensor((1, 24, 2048), "int32", device)
    source = obj.topk_indices_buffer
    for owner in (obj._indexer, None, NS(topk_indices_buffer=source),
                  CompressedProducer(topk_indices_buffer=source)):
        obj._indexer = owner
        invoke((obj, q, cache, ids, meta))
        call = setup.provider.calls[-1]
        assert call["q"].shape[2] == (32 if type(owner) is CompressedProducer else 64)
        assert call["indices"].shape[2] == 2048
        assert meta.scheduler_metadata.config.topk == 2048


@pytest.mark.parametrize("pcp", [1, 2, 4])
@pytest.mark.parametrize("rows,expected", [(3, 64), (24, 32), (96, 16)])
def test_h16_uses_local_reduction_under_pcp(setup, monkeypatch, pcp, rows, expected):
    obj, cache, meta, device = d4_window(setup, monkeypatch, heads=16, pcp=pcp)
    q = Tensor((1, rows, 16, 576), device=device)
    ids = Tensor((1, rows, 2048), "int32", device)
    invoke((obj, q, cache, ids, meta))
    call = setup.provider.calls[-1]
    assert call["q"].shape[2] == expected
    assert call["indices"].shape[2] == 2048
