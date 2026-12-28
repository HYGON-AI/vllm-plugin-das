"""Experimental, explicitly called Core-init seam; never patches Core globals.

Only use in a private HY4 source after measuring real arena allocations.
This module neither imports torch nor activates itself on import.
"""
import os
import copy
import hashlib
import inspect
import types


def initialize_sink(sink_type, expected_source_sha256, instance, *args, **kwargs):
    """Retain the pinned HY4 sink contract around the private Core-init seam."""
    original = sink_type.__init__
    digest = hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
    if digest != expected_source_sha256 or not isinstance(instance, sink_type):
        raise ValueError('HY4 sink constructor changed; candidate must be reviewed')
    parent = sink_type.__bases__
    if len(parent) != 1 or parent[0].__name__ != 'FlashMLASparseImpl':
        raise ValueError('HY4 sink inheritance changed')
    supplied = inspect.signature(original).bind(instance, *args, **kwargs)
    supplied.apply_defaults()
    sinks = kwargs.pop('sinks', None)
    initialize(parent[0].__init__.__get__(instance, type(instance)), *args, **kwargs)
    instance._validate_sinks(sinks, supplied.arguments['num_heads'])
    instance.sinks = sinks


def initialize(bound_initializer, *args, **kwargs):
    function = bound_initializer.__func__
    instance = bound_initializer.__self__
    namespace = function.__globals__
    getter = namespace['get_current_vllm_config']
    config = getter()
    p, s = config.parallel_config, config.scheduler_config
    actual = inspect.signature(function).bind(instance, *args, **kwargs)
    actual.apply_defaults()
    if (p.prefill_context_parallel_size != 4
            or p.decode_context_parallel_size != 1
            or p.tensor_parallel_size != 1 or p.data_parallel_size != 1
            or p.pipeline_parallel_size != 1
            or s.max_num_seqs != 20 or s.async_scheduling is not True or os.getenv("HY4_ASYNC37") != "1"
            or s.max_num_batched_tokens != 40800
            or s.max_num_scheduled_tokens != s.max_num_batched_tokens
            or config.model_config.quantization != 'compressed-tensors'
            or config.additional_config.get('hy4_flash_pcp') is not True
            or actual.arguments.get('kv_cache_dtype') != 'fp8_ds_mla'):
        raise ValueError('Local Query workspace candidate requires pinned PCP4 W4A8 P configuration')
    if not {'get_current_vllm_config','max_num_batched_tokens','workspace_specs'} <= set(function.__code__.co_names):
        raise ValueError('Core initializer workspace ABI changed')
    global_rows = s.max_num_batched_tokens
    local_rows = min(global_rows, (global_rows+3)//4+2*s.max_num_seqs)
    local_config = copy.copy(config)
    local_config.scheduler_config = copy.copy(s)
    local_config.scheduler_config.max_num_batched_tokens = local_rows
    # FunctionType retains the original __class__ closure, so zero-argument
    # super() still executes the original parent initializer. Its globals and
    # get_current_vllm_config remain untouched and see the global scheduler.
    private_namespace = dict(namespace)
    private_namespace['get_current_vllm_config'] = lambda: local_config
    private = types.FunctionType(function.__code__, private_namespace,
                                 function.__name__, function.__defaults__, function.__closure__)
    private.__kwdefaults__ = function.__kwdefaults__
    result = private(instance, *args, **kwargs)
    specs = instance.workspace_specs
    if len(specs) != 5 or any(specs[i][0][0] != local_rows for i in (0,2,3,4)):
        raise ValueError('Core Query workspace layout changed; do not launch candidate')
    assert getter() is config and s.max_num_batched_tokens == global_rows
    instance._hcu_local_query_workspace_plan = dict(global_rows=global_rows,
        local_rows=local_rows,scope='Query/output rows only; global KV layout unchanged',
        physical_memory_saving_verified=False)
    return result
