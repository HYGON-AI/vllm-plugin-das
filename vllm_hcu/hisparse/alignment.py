# SPDX-License-Identifier: Apache-2.0
"""Explicit bridge from the deployed wheel to the pinned upstream HiSparse ABI.

Installation is lazy. The upstream implementation is selected per config; the
ordinary wheel path keeps its original objects and signatures.
"""
from contextvars import ContextVar
from dataclasses import fields, replace
from types import SimpleNamespace
import functools
import inspect
import os
import hashlib
import torch

RUNNER = ContextVar('hcu_hisparse_runner', default=None)
DUMMY_RUN = ContextVar('hcu_hisparse_dummy_run', default=False)
ENGINE_CONFIG = ContextVar('hcu_hisparse_engine_config', default=None)
_CONFIG_KEY = 'hcu_hisparse_alignment'


def get_hisparse_config(config):
    """Read native options or the serializable sidecar without adding fields."""
    native = getattr(getattr(config, 'attention_config', None), 'hisparse_config', None)
    if native is not None:
        return native
    options = (getattr(config, 'additional_config', None) or {}).get(_CONFIG_KEY, {})
    attention = options.get('hisparse_config')
    return SimpleNamespace(**attention) if attention is not None else None


def get_num_reprefillable_tokens(config):
    options = (getattr(config, 'additional_config', None) or {}).get(_CONFIG_KEY, {})
    return options.get('num_reprefillable_tokens', getattr(config, 'num_reprefillable_tokens', 0))


def get_num_hash_lookahead_tokens(config):
    options = (getattr(config, 'additional_config', None) or {}).get(_CONFIG_KEY, {})
    return options.get('num_hash_lookahead_tokens', getattr(config, 'num_hash_lookahead_tokens', 0))


def connector_extra(config):
    """Resolve one HiSparse child, including the deployed MultiConnector form."""
    transfer = config.kv_transfer_config
    extra = transfer.kv_connector_extra_config or {}
    if transfer.kv_connector == 'MultiConnector':
        children = extra.get('connectors', ())
        hisparse = [c for c in children if c.get('kv_connector') == 'HiSparseConnector']
        bench = [c for c in children if c.get('kv_connector') == 'DecodeBenchConnector']
        if len(hisparse) != 1 or len(bench) > 1 or len(hisparse) + len(bench) != len(children):
            raise ValueError('aligned HiSparse requires a single HiSparse MultiConnector child and at most one DecodeBench sibling')
        return hisparse[0].get('kv_connector_extra_config', {})
    if transfer.kv_connector != 'HiSparseConnector':
        raise ValueError('aligned HiSparse requires HiSparseConnector')
    return extra


def enabled(config=None):
    if os.environ.get('VLLM_HCU_HISPARSE_ALIGNMENT') == '1':
        return True
    transfer = getattr(config, 'kv_transfer_config', None)
    extra = getattr(transfer, 'kv_connector_extra_config', None) or {}
    return extra.get('implementation') == 'upstream'


def prepare_config(config):
    if os.environ.get('VLLM_HCU_HISPARSE_ALIGNMENT') != '1':
        raise ValueError('set VLLM_HCU_HISPARSE_ALIGNMENT=1 before vLLM imports to arm the aligned service hooks')
    if os.environ.get('VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK') == '1':
        raise ValueError('upstream HiSparse cannot use SKIP_MAXLEN_CHECK')
    extra = connector_extra(config)
    attention = get_hisparse_config(config)
    spec = config.speculative_config
    policy = getattr(spec, 'speculator_config', None)
    lookahead = (policy.num_prefill_lookahead_tokens if policy is not None else
                 (config.num_speculative_tokens if spec.use_multi_module_mtp() else 1)
                 if spec is not None and spec.use_eagle() else 0)
    reprefillable = getattr(config, 'num_reprefillable_tokens', max(lookahead - 1, 0))
    hash_lookahead = getattr(config, 'num_hash_lookahead_tokens',
        policy.num_hash_lookahead_tokens if policy is not None else lookahead
        if spec is not None and spec.method in ('eagle', 'eagle3', 'mtp') else 0)
    parallel = config.parallel_config
    if getattr(parallel, 'prefill_context_parallel_size', 1) != 1 or getattr(parallel, 'decode_context_parallel_size', 1) != 1:
        raise ValueError('upstream HiSparse requires PCP=1 and DCP=1; DP, TP and EP are independent')
    # vLLM's replace() enumerates __dict__ and requires every key to be a
    # dataclass field. Keep all bridge state in the existing, serialized and
    # hashed additional_config field, including the attention geometry.
    config.additional_config = {
        **(getattr(config, 'additional_config', None) or {}),
        _CONFIG_KEY: {
            'hisparse_config': {
                'device_buffer_size': getattr(attention, 'device_buffer_size', extra.get('device_buffer_size')),
                'eager_host_mirror': getattr(attention, 'eager_host_mirror', extra.get('eager_host_mirror', False)),
            },
            'num_reprefillable_tokens': reprefillable,
            'num_hash_lookahead_tokens': hash_lookahead,
        },
    }
    return config


def aligned_connector(connector):
    from .upstream.conn_connector import HiSparseConnector
    if isinstance(connector, HiSparseConnector):
        return connector
    children = getattr(connector, '_connectors', ())
    matches = [child for child in children if isinstance(child, HiSparseConnector)]
    if len(matches) == 1:
        return matches[0]
    raise ValueError('aligned runtime requires exactly one HiSparse connector')


def configure_packed_hybrid(config, backend):
    """Use the PR's KDA+DSA row sizing before model cache specs are created."""
    text = config.model_config.hf_text_config
    if getattr(text, 'dsa_config', None) is None or getattr(text, 'linear_attn_config', None) is None:
        return False
    from math import lcm
    from vllm.model_executor.models import ModelRegistry
    from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
    from .upstream import interface as api
    from .upstream.compat import supported_kernel_sizes, get_mamba_prefill_checkpoint_alignment
    from .upstream.dsa_cache import packed_dsa_block_size
    model = config.model_config
    cache = config.cache_config
    model_cls, _ = ModelRegistry.resolve_model_cls(model.architecture, model_config=model)
    state = api.MambaSpec(block_size=1,
        shapes=model_cls.get_mamba_state_shape_from_config(config),
        dtypes=model_cls.get_mamba_state_dtype_from_config(config))
    row = api.MLAAttentionSpec(block_size=1, num_kv_heads=1,
        head_size=model.get_head_size(), dtype=kv_cache_dtype_str_to_dtype(cache.cache_dtype, model),
        cache_dtype_str=cache.cache_dtype, kv_quant_mode=api.get_kv_quant_mode(cache.cache_dtype),
        state_content_bytes=api.DS_MLA_STATE_CONTENT_BYTES.get(cache.cache_dtype))
    sizes = supported_kernel_sizes(backend, row)
    alignment = lcm(min(size if isinstance(size, int) else size.base for size in sizes),
                    get_mamba_prefill_checkpoint_alignment(config) or 1)
    packed = packed_dsa_block_size(config, row.page_size_bytes, state.page_size_bytes, alignment)
    if packed is None:
        return False
    cache.block_size = max(cache.block_size, packed)
    if cache.enable_prefix_caching:
        cache.mamba_block_size = cache.block_size
    cache.mamba_page_size_padded = None
    return True


def layer_config(spec, layer=None, name='', config=None):
    from .upstream import interface as api
    from .upstream import single_type_kv_cache_manager as managers
    if isinstance(spec, api.KVCacheLayerConfig):
        return spec
    if isinstance(spec, api.KVCacheSpec):
        cls = type(spec)
        converted = spec
    else:
        kind = type(spec).__name__
        cls = api.MambaSpec if kind == 'MambaSpec' else (
            api.MLAAttentionSpec if 'MLA' in kind else api.AttentionSpec)
        values = {f.name: getattr(spec, f.name) for f in fields(cls)
                  if f.init and hasattr(spec, f.name)}
        if 'kv_quant_mode' in values:
            values['kv_quant_mode'] = api.KVQuantMode(int(values['kv_quant_mode']))
        converted = cls(**values)
    if isinstance(converted, api.MambaSpec):
        # Kimi KDA uses native 'align' snapshots; all Mamba parameters remain
        # explicit in the manager policy instead of being inferred from dtype.
        params = {f.name: getattr(spec, f.name) for f in fields(managers.MambaManager.Params)
                  if hasattr(spec, f.name)}
        if config is not None:
            params['enable_prefix_caching'] = config.cache_config.enable_prefix_caching
        return managers.MambaManager.layer_config(converted, **params)
    backend = layer.get_attn_backend() if layer is not None else None
    is_sparse = bool(backend is not None and getattr(backend, 'is_sparse', lambda: False)())
    is_indexer = 'indexer' in name or (layer is not None and 'Indexer' in type(layer).__name__)
    role = api.SparseCacheRole.INDEXER if is_indexer else api.SparseCacheRole.SPARSE if is_sparse else None
    if role is not None:
        topk = getattr(getattr(layer, 'impl', None), 'topk_indices_buffer', None)
        group_index = getattr(getattr(layer, 'impl', None), 'index_group_index', 0)
        converted = replace(converted, cache_role=role,
            is_index_group_leader=not is_indexer and group_index == 0,
            topk_buffer_width=topk.shape[-1] if topk is not None else None)
    return managers.FullAttentionManager.layer_config(converted)


class LegacyGroupSpec:
    """Only the runner's table-sizing ABI; allocation uses the upstream group."""
    def __init__(self, group):
        self.group = group
        self.block_size = group.block_size

    def __getattr__(self, name):
        return getattr(self.group.distinct_specs[0], name)

    def max_num_blocks_per_req(self, config, max_len):
        return self.group.max_num_blocks_per_req(config, max_len)

    @property
    def prefix_cacheable(self):
        return self.group.prefix_cacheable


def install_legacy_group_access():
    from .upstream.interface import KVCacheGroup
    if not hasattr(KVCacheGroup, 'kv_cache_spec'):
        from .legacy_spec import group_spec
        KVCacheGroup.kv_cache_spec = property(group_spec)
        KVCacheGroup.is_eagle_group = property(lambda self: False)


def metadata_spec(spec, config, builder_cls, group=None):
    """Native metadata builders retain their wheel spec type checks."""
    from .upstream import interface as api
    from vllm.v1 import kv_cache_interface as native
    if not (builder_cls.__module__.startswith('vllm.')
            or builder_cls.__module__.endswith('.dsa_cache')):
        return spec
    if isinstance(spec, api.MambaSpec):
        cls = native.MambaSpec
        extra = dict(mamba_cache_mode=config.cache_config.mamba_cache_mode,
                     num_speculative_blocks=config.num_speculative_tokens)
        if group is not None:
            params = group.manager_config.params
            for name in ('num_speculative_blocks', 'num_prefill_checkpoint_blocks',
                         'prefill_checkpoint_alignment'):
                extra[name] = getattr(params, name)
    elif isinstance(spec, api.MLAAttentionSpec):
        cls, extra = native.MLAAttentionSpec, {}
    else:
        # Attention-only dense draft groups use the legacy FullAttentionSpec.
        cls, extra = native.FullAttentionSpec, {}
    values = {f.name: getattr(spec, f.name) for f in fields(cls)
              if f.init and hasattr(spec, f.name)}
    values.update(extra)
    if 'kv_quant_mode' in values:
        values['kv_quant_mode'] = native.KVQuantMode(int(values['kv_quant_mode']))
    return cls(**values)


def install_planning(module):
    for name in ('get_kv_cache_configs', 'get_kv_cache_groups', 'check_enough_kv_cache_memory'):
        original = getattr(module, name, None)
        if original is None or getattr(original, '_hcu_alignment', False):
            continue
        def wrap(original, name):
            signature = inspect.signature(original)
            @functools.wraps(original)
            def dispatch(*args, **kwargs):
                bound = signature.bind(*args, **kwargs)
                config = bound.arguments['vllm_config']
                if not enabled(config):
                    return original(*args, **kwargs)
                from .upstream import kv_cache_planning as planner
                prepare_config(config)
                # EngineCore consumes the legacy group API before it creates
                # Scheduler/KVCacheManager, including in a fresh worker process.
                install_legacy_group_access()
                if name == 'get_kv_cache_configs':
                    layers = bound.arguments['kv_cache_specs']
                    groups = planner.get_global_kv_cache_groups(config, layers)
                    return planner.get_kv_cache_configs(config, layers,
                        bound.arguments['available_memory'], groups)
                layers = bound.arguments['kv_cache_spec']
                groups = planner.get_kv_cache_groups(config, layers)
                if name == 'get_kv_cache_groups':
                    return groups
                if groups:
                    builder = planner.get_kv_cache_config_builder(config)
                    budget = bound.arguments['available_memory'] - planner._pool_bytes_per_block_from_builder(builder, config, groups)
                    return planner._check_enough_kv_cache_memory(builder, config, groups, budget)
            dispatch._hcu_alignment = True
            return dispatch
        setattr(module, name, wrap(original, name))
    for name in ('generate_scheduler_kv_cache_config', 'get_max_concurrency_for_kv_cache_config',
                 'get_kv_cache_capacity', 'update_kv_cache_capacity'):
        original = getattr(module, name, None)
        if original is None or getattr(original, '_hcu_alignment', False):
            continue
        def wrap(original, name):
            signature = inspect.signature(original)
            @functools.wraps(original)
            def dispatch(*args, **kwargs):
                from .upstream.interface import KVCacheConfig
                bound = signature.bind(*args, **kwargs)
                configs = bound.arguments['kv_cache_configs' if name.startswith('generate') else 'kv_cache_config']
                if isinstance(configs, KVCacheConfig) or (
                        isinstance(configs, list) and configs and isinstance(configs[0], KVCacheConfig)):
                    from .upstream import kv_cache_utils
                    return getattr(kv_cache_utils, name)(*args, **kwargs)
                return original(*args, **kwargs)
            dispatch._hcu_alignment = True
            return dispatch
        setattr(module, name, wrap(original, name))


def install_managers(module):
    from .upstream import single_type_kv_cache_manager as managers
    for name in ('HiSparseSourceManager', 'HiSparseHotManager', 'HiSparseResidentManager'):
        setattr(module, name, getattr(managers, name))


def install_manager_factory(module):
    original = module.KVCacheManager
    if getattr(original, '_hcu_alignment', False):
        return
    native_new = original.__new__
    def construct(cls, kv_cache_config, *args, **kwargs):
        from .upstream.interface import KVCacheConfig
        if not isinstance(kv_cache_config, KVCacheConfig):
            return native_new(cls)
        from .wheel_manager import WheelKVCacheManager
        install_legacy_group_access()
        options = dict(kwargs)
        options['collect_stats'] = options.pop('log_stats', False)
        options['enable_mamba_shared_prefix_checkpoint'] = options.pop('enable_mamba_fine_grained_prefix_cache', False)
        if options.pop('pcp_world_size', 1) != 1:
            raise ValueError('upstream HiSparse does not support Kimi PCP')
        # Replace wheel block-drop with upstream hashes that include the
        # drafter's lookahead tokens. EngineCore uses the same hash policy.
        use_eagle = options.pop('use_eagle', False)
        lookahead = options.pop('num_prefill_lookahead', 0)
        config = ENGINE_CONFIG.get()
        options['num_hash_lookahead_tokens'] = (get_num_hash_lookahead_tokens(config)
            if config is not None else lookahead if use_eagle else 0)
        if lookahead and not use_eagle and config is None:
            raise ValueError('speculative prefix policy requires the aligned EngineCore config context')
        result = WheelKVCacheManager(kv_cache_config, *args, **options)
        result.mamba_fine_grained_prefix_cache = result.mamba_shared_prefix_checkpoint
        return result
    original.__new__ = staticmethod(construct)
    original._hcu_alignment = True


def install_scheduler(module):
    cls = module.Scheduler
    if getattr(cls, '_hcu_alignment', False):
        return
    original = cls.__init__
    signature = inspect.signature(original)
    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        config = signature.bind(self, *args, **kwargs).arguments['vllm_config']
        active = enabled(config)
        token = ENGINE_CONFIG.set(prepare_config(config)) if active else None
        try:
            original(self, *args, **kwargs)
        finally:
            if token is not None:
                ENGINE_CONFIG.reset(token)
        if enabled(self.vllm_config):
            connector = aligned_connector(self.connector)
            from .upstream.interface import MambaSpec
            sizes = [g.block_size for g in self.kv_cache_manager.kv_cache_config.kv_cache_groups
                     if any(isinstance(s, MambaSpec) for s in g.kv_cache_specs.values())]
            if sizes:
                self._vllm_hcu_mamba_block_size = min(sizes)
            self.num_hash_lookahead_tokens = get_num_hash_lookahead_tokens(config)
            self.mamba_shared_prefix_checkpoint = self.mamba_fine_grained_prefix_cache
            if connector.connector_scheduler.coordinator is None:
                connector.bind_kv_cache_manager(self.kv_cache_manager)
    cls.__init__ = initialize
    original_split = cls._mamba_block_aligned_split
    @functools.wraps(original_split)
    def split(self, *args, **kwargs):
        if not enabled(self.vllm_config):
            return original_split(self, *args, **kwargs)
        from .upstream.scheduler_policy import mamba_block_aligned_split
        return mamba_block_aligned_split(self, *args, **kwargs)
    cls._mamba_block_aligned_split = split
    cls._hcu_alignment = True


def install_attention_layer(module):
    cls = module.AttentionLayerBase
    if not hasattr(cls, 'is_draft_layer'):
        cls.is_draft_layer = False
    if not hasattr(cls, 'kv_sharing_target_layer_name'):
        cls.kv_sharing_target_layer_name = None
    if not hasattr(cls, 'get_kv_cache_config'):
        def config(self, vllm_config):
            spec = self.get_kv_cache_spec(vllm_config)
            return layer_config(spec, self, getattr(self, 'layer_name', getattr(self, 'prefix', '')), vllm_config) if spec is not None else None
        cls.get_kv_cache_config = config


def install_attn_utils(module):
    original_spec = module.get_kv_cache_spec
    if getattr(original_spec, '_hcu_alignment', False):
        return
    @functools.wraps(original_spec)
    def get_specs(config):
        if not enabled(config):
            return original_spec(config)
        from .upstream.attn_utils import get_kv_cache_layer_configs
        prepare_config(config)
        return get_kv_cache_layer_configs(config)
    get_specs._hcu_alignment = True
    module.get_kv_cache_spec = get_specs
    for name in ('init_attn_backend', 'build_slot_mappings_by_layer', 'build_attn_metadata'):
        original = getattr(module, name)
        def wrap(original, name):
            signature = inspect.signature(original)
            @functools.wraps(original)
            def dispatch(*args, **kwargs):
                bound = signature.bind(*args, **kwargs)
                from .upstream.interface import KVCacheConfig
                if isinstance(bound.arguments.get('kv_cache_config'), KVCacheConfig):
                    from .upstream import attn_utils
                    # New optional fields occur in the middle of this ABI.
                    result = getattr(attn_utils, name)(**bound.arguments)
                    runner = RUNNER.get()
                    if name == 'build_attn_metadata' and runner is not None:
                        runner._hcu_hisparse_metadata = result
                    return result
                return original(*args, **kwargs)
            return dispatch
        setattr(module, name, wrap(original, name))
    original_cache = module.init_kv_cache
    @functools.wraps(original_cache)
    def initialize(runner_caches, context, config, device, block_sizes, vllm_config, kv_cache_allocation_context=None):
        from .upstream.interface import KVCacheConfig
        if not isinstance(config, KVCacheConfig):
            return original_cache(runner_caches, context, config, device, block_sizes, vllm_config, kv_cache_allocation_context)
        from .upstream.attn_utils import init_kv_cache
        runner = RUNNER.get()
        if runner is None:
            raise RuntimeError('HiSparse KV allocation requires the runner ownership context')
        caches = init_kv_cache(context, config, device, block_sizes, vllm_config,
            kv_cache_allocation_context, block_tables=runner.block_tables,
            attn_groups=[g for groups in runner.attn_groups for g in groups])
        runner_caches.extend(value for key, value in caches.items()
                             if key in context and isinstance(value, torch.Tensor))
        return caches
    module.init_kv_cache = initialize


def install_runner(module):
    cls = module.GPUModelRunner
    if getattr(cls, '_hcu_alignment', False):
        return
    from .upstream.worker_utils import KVBlockZeroer
    module.KVBlockZeroer = KVBlockZeroer
    original = cls.initialize_kv_cache
    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        # Engine and workers import independently; install the runner-facing
        # group bridge here before the native initializer reads its config.
        install_legacy_group_access()
        token = RUNNER.set(self)
        try:
            return original(self, *args, **kwargs)
        finally:
            RUNNER.reset(token)
    cls.initialize_kv_cache = initialize
    original_prepare = cls.prepare_inputs
    @functools.wraps(original_prepare)
    def prepare(self, *args, **kwargs):
        batch = original_prepare(self, *args, **kwargs)
        self._hcu_hisparse_batch = batch
        return batch
    cls.prepare_inputs = prepare
    original_execute = cls.execute_model
    execute_signature = inspect.signature(original_execute)
    @functools.wraps(original_execute)
    def execute(self, *args, **kwargs):
        self._hcu_hisparse_batch = None
        self._hcu_hisparse_metadata = None
        token = RUNNER.set(self)
        dummy = execute_signature.bind(self, *args, **kwargs).arguments.get('dummy_run', False)
        dummy_token = DUMMY_RUN.set(dummy)
        try:
            return original_execute(self, *args, **kwargs)
        finally:
            DUMMY_RUN.reset(dummy_token)
            RUNNER.reset(token)
    cls.execute_model = execute
    cls._hcu_alignment = True


def install_connector_metadata(module):
    cls = module.HiSparseConnector
    if getattr(cls, '_hcu_alignment', False):
        return
    native_stats = cls.build_kv_connector_stats
    native_prom_metrics = cls.build_prom_metrics

    @classmethod
    def build_stats(owner, data=None):
        if enabled():
            from .upstream.conn_connector import HiSparseConnector
            return HiSparseConnector.build_kv_connector_stats(data)
        return native_stats(data)

    @classmethod
    def build_prom_metrics(owner, vllm_config, metric_types, labelnames,
                           per_engine_labelvalues):
        # API loggers use the registered facade class, not the instance
        # returned by __new__. Keep the class-level metrics ABI aligned too.
        if enabled(vllm_config):
            from .upstream.conn_connector import HiSparseConnector
            return HiSparseConnector.build_prom_metrics(
                vllm_config, metric_types, labelnames, per_engine_labelvalues)
        return native_prom_metrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues)

    def construct(owner, vllm_config, role, kv_cache_config):
        if enabled(vllm_config):
            from .upstream.conn_connector import HiSparseConnector
            connector = HiSparseConnector(prepare_config(vllm_config), role, kv_cache_config)
            audit_dir = connector_extra(vllm_config).get('capacity_audit_dir')
            if audit_dir:
                from .capacity_audit import install_connector_audit
                install_connector_audit(connector, audit_dir)
            return connector
        return object.__new__(owner)
    cls.__new__ = staticmethod(construct)
    cls.build_kv_connector_stats = build_stats
    cls.build_prom_metrics = build_prom_metrics
    cls._hcu_alignment = True


def install_worker_connector(module):
    cls = module.ActiveKVConnector
    if getattr(cls, '_hcu_alignment', False):
        return
    def active(self):
        from .upstream.conn_connector import HiSparseConnector
        return isinstance(self.kv_connector, HiSparseConnector) or any(
            isinstance(child, HiSparseConnector) for child in getattr(self.kv_connector, '_connectors', ()))
    original_pre = cls.pre_forward
    @functools.wraps(original_pre)
    def pre(self, *args, **kwargs):
        original_pre(self, *args, **kwargs)
        if active(self) and not self._disabled and self._pending_load_start:
            # Residency publication and writer invalidation precede attention,
            # even when the wheel labels this step as having no sync KV loads.
            self._start_load_kv()
    cls.pre_forward = pre
    original = cls._start_load_kv
    @functools.wraps(original)
    def start(self):
        if not active(self):
            return original(self)
        from vllm.forward_context import get_forward_context, is_forward_context_available, set_forward_context
        runner = RUNNER.get()
        batch = getattr(runner, '_hcu_hisparse_batch', None)
        self._pending_load_start = False
        def load(context):
            self.kv_connector.start_load_kv(context,
                request_state_indices=batch.idx_mapping if batch is not None else None,
                request_ids=batch.req_ids if batch is not None else None,
                num_tokens=batch.num_tokens if batch is not None else 0,
                attn_metadata=context.attn_metadata)
        if is_forward_context_available():
            load(get_forward_context())
        else:
            # FULL graph replay and no-forward transfer-only steps run outside
            # the model's forward context. Use the metadata just built by MRV2.
            metadata = getattr(runner, '_hcu_hisparse_metadata', None)
            with set_forward_context(metadata, self.vllm_config):
                load(get_forward_context())
    cls._start_load_kv = start
    original_post = cls.post_forward
    @functools.wraps(original_post)
    def post(self, *args, **kwargs):
        if not self._disabled and active(self):
            aligned_connector(self.kv_connector).finish_forward()
        return original_post(self, *args, **kwargs)
    cls.post_forward = post
    cls._hcu_alignment = True


def install_sparse_backend(module):
    from .upstream import flashmla_sparse
    # Keep the HCU backend's capability selection while replacing the code
    # implementing metadata, physical indices, hot-cache kernels and prefill.
    for name in ('FlashMLASparseImpl', 'FlashMLASparseMetadataBuilder', 'FlashMLASparseMetadata'):
        setattr(module, name, getattr(flashmla_sparse, name))


def install_dsa_cache(module):
    from .upstream import dsa_cache
    for name in ('KimiK3IndexerCache', 'KimiK3IndexerBackend', 'KimiK3IndexerMetadataBuilder',
                 'SelfAddressedMLASpec', 'packed_dsa_block_size'):
        setattr(module, name, getattr(dsa_cache, name))


def install_mla_layer(module):
    cls = module.MLAAttention
    if getattr(cls, '_hcu_alignment', False):
        return
    original = cls.__init__
    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        from vllm.config import get_current_vllm_config
        config = get_current_vllm_config()
        if enabled(config):
            prepare_config(config)
        original(self, *args, **kwargs)
        group = getattr(self.impl, 'index_group', None)
        from .upstream.index_group import HiSparseMLAIndexGroup
        self.hisparse_cache = group.cache(self.impl.index_group_index) if isinstance(group, HiSparseMLAIndexGroup) else None
        if self.hisparse_cache is not None:
            bind_mla_cache_writer(self)
    cls.__init__ = initialize
    original_forward = cls.forward_impl
    forward_signature = inspect.signature(original_forward)
    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if self.hisparse_cache is not None:
            bound = forward_signature.bind(self, *args, **kwargs)
            if DUMMY_RUN.get():
                # Idle DP ranks still run the model's EP collectives, but have
                # no request-owned resident slots. Use the wheel's zero-output
                # attention path instead of consuming the NULL block table.
                self.impl.prepare_for_batch(None)
                self._hcu_hisparse_writer_prepared = False
                bound.arguments['attn_metadata'] = None
                return original_forward(*bound.args, **bound.kwargs)
            metadata = bound.arguments['attn_metadata']
            self.impl.record_logical_topk_ready()
            if getattr(self, '_hcu_hisparse_writer_prepared', False):
                self._hcu_hisparse_writer_prepared = False
            else:
                self.impl.prepare_for_batch(metadata)
        return original_forward(self, *args, **kwargs)
    cls.forward_impl = forward
    cls._hcu_alignment = True


def bind_mla_cache_writer(layer):
    """Route both wheel MLA update entry points to allocator-owned GPU slots."""
    original = layer.impl.do_kv_cache_update
    if getattr(original, '_hcu_hisparse_writer', False):
        return

    @functools.wraps(original)
    def update(kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale):
        from vllm.forward_context import get_forward_context
        raw = get_forward_context().attn_metadata
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        metadata = raw[layer.layer_name] if isinstance(raw, dict) else raw
        if DUMMY_RUN.get():
            metadata = None
        layer._hcu_hisparse_writer_prepared = False
        layer.impl.prepare_for_batch(metadata)
        # Profiling runs before the resident cache is bound and has no real
        # token slots. It must not send the host source cache to the writer.
        if metadata is None or slot_mapping is None:
            return
        handle = layer.hisparse_cache
        target, slots, rows = handle.write_target(kv_c_normed.shape[0], slot_mapping.numel())
        if rows:
            # Block zero is the pool's NULL block. Valid token rows must use
            # the resident slot mapping, never source slots or padding rows.
            torch._assert_async((slots >= handle.view.block_size).all(),
                                'HiSparse KV writer received a NULL or invalid resident slot')
            original(kv_c_normed[:rows], k_pe[:rows], target, slots, kv_cache_dtype, k_scale)
            handle.finish_kv_update()
        layer._hcu_hisparse_writer_prepared = True

    update._hcu_hisparse_writer = True
    layer.impl.do_kv_cache_update = update


def install_request(module):
    cls = module.Request
    if not hasattr(cls, 'prefix_cache_hit_limit'):
        cls.prefix_cache_hit_limit = property(lambda self: 0 if self.skip_reading_prefix_cache else None)
    if not hasattr(cls, 'get_max_cache_hit_length'):
        def maximum(self, upper=None):
            limit = self.num_tokens - 1
            cap = self.prefix_cache_hit_limit
            if cap is not None:
                limit = min(limit, cap)
            return min(limit, upper) if upper is not None else limit
        cls.get_max_cache_hit_length = maximum


def install_draft_marking(module):
    cls = module.DraftModelSpeculator
    if getattr(cls, '_hcu_alignment', False):
        return
    original = cls.load_model
    @functools.wraps(original)
    def load(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        for name in self.draft_attn_layer_names:
            self.vllm_config.compilation_config.static_forward_context[name].is_draft_layer = True
        return result
    cls.load_model = load
    cls._hcu_alignment = True


def install_attention_config(module):
    cls = module.AttentionConfig
    if getattr(cls, '_hcu_alignment', False):
        return
    original = cls.compute_hash
    @functools.wraps(original)
    def compute(self):
        result = original(self)
        config = getattr(self, 'hisparse_config', None)
        if config is None and not enabled():
            return result
        factors = (result, 'hisparse-pr67262-88fb108c',
                   getattr(config, 'device_buffer_size', None), getattr(config, 'eager_host_mirror', False))
        return hashlib.sha256(repr(factors).encode()).hexdigest()
    cls.compute_hash = compute
    cls._hcu_alignment = True


def install_engine(module):
    """Give allocator and request hashers one upstream speculative policy."""
    cls = module.EngineCore
    if getattr(cls, '_hcu_alignment', False):
        return
    original_layout = getattr(module, 'resolve_kv_cache_layout', None)
    if original_layout is not None:
        @functools.wraps(original_layout)
        def resolve_layout(vllm_config, supported_layouts, kv_cache_specs=None):
            from .upstream.interface import KVCacheLayerConfig
            specs = None if kv_cache_specs is None else [
                item.spec if isinstance(item, KVCacheLayerConfig) else item
                for item in kv_cache_specs]
            # Raw HiSparse pages lay out themselves and have no generic HNC
            # shape. Only generic layer views constrain the native layout.
            if specs is not None:
                specs = [spec for spec in specs if getattr(spec, 'has_layer_views', True)]
            return original_layout(vllm_config, supported_layouts, specs)
        module.resolve_kv_cache_layout = resolve_layout
    original_init = cls.__init__
    signature = inspect.signature(original_init)
    @functools.wraps(original_init)
    def initialize(self, *args, **kwargs):
        arguments = signature.bind(self, *args, **kwargs).arguments
        config = arguments['vllm_config']
        if not enabled(config):
            return original_init(self, *args, **kwargs)
        prepare_config(config)
        token = ENGINE_CONFIG.set(config)
        try:
            return original_init(self, *args, **kwargs)
        finally:
            ENGINE_CONFIG.reset(token)
    cls.__init__ = initialize
    original_none = module.init_none_hash
    def initialize_hash(hash_fn):
        original_none(hash_fn)
        if ENGINE_CONFIG.get() is not None:
            from .upstream.kv_cache_utils import init_none_hash
            init_none_hash(hash_fn)
    module.init_none_hash = initialize_hash
    original_hasher = module.get_request_block_hasher
    def hasher(block_size, hash_fn):
        config = ENGINE_CONFIG.get()
        if config is None:
            return original_hasher(block_size, hash_fn)
        from .upstream.kv_cache_utils import get_request_block_hasher
        return get_request_block_hasher(block_size, hash_fn, get_num_hash_lookahead_tokens(config))
    module.get_request_block_hasher = hasher
    cls._hcu_alignment = True
