# SPDX-License-Identifier: Apache-2.0
"""HT producer graphs with dynamic MoE dispatch outside capture."""

import ast
import hashlib
import inspect
import os
import textwrap
from threading import RLock
import weakref


_MOE_OPS = ('vllm::moe_forward', 'vllm::moe_forward_shared')
_SPLIT_ABI = 'ce47b90b5809a867b91223d14277c770f4c96779e8de9e15e695173386e6100a'
_lock = RLock()
_bindings = {}


def requested(config):
    if getattr(config.model_config, 'enforce_eager', True) is not False:
        return False
    if getattr(config.model_config.hf_text_config, 'flash_deepep_ht', False) is True:
        return True
    from .pcp_ep_ht_runtime import requested as pcp_requested

    return pcp_requested(config)


def validate_config(config, *, require_splitting=False, breakable=False):
    from .deepep_ht_runtime import validate_token_budgets
    from .pcp_ep_ht_runtime import requested as pcp_requested, validate_topology
    from .megamoe_runtime import requested as mega_requested, selected_backend

    compilation = getattr(config, "compilation_config", None)
    if compilation is None:
        raise ValueError("Flash HT graphs require a compilation configuration")
    model, p = config.model_config, config.parallel_config
    transfer, priority = config.kv_transfer_config, config.kernel_config.ir_op_priority
    additional = getattr(config, 'additional_config', None) or {}
    pcp = pcp_requested(config)
    if pcp:
        validate_topology(config)
    connector_module = 'hcu_vllm_das.hy4_pcp_mooncake' if pcp else None
    from .parallel_layout import ep_layout
    if not pcp and not ep_layout(model.hf_text_config, p.tensor_parallel_size, p.data_parallel_size):
        raise ValueError("Flash HT requires even expert sharding across TP and DP")
    if (not requested(config)
            or transfer is None or getattr(transfer, "kv_connector", None) != 'MooncakeConnector'
            or getattr(transfer, "kv_connector_module_path", None) != connector_module or getattr(transfer, "kv_role", None) != 'kv_producer'
            or type(getattr(p, 'data_parallel_size_local', None)) is not int
            or p.data_parallel_size_local != p.data_parallel_size
            or type(getattr(p, 'data_parallel_rank', None)) is not int or not 0 <= p.data_parallel_rank < p.data_parallel_size
            or p.enable_expert_parallel is not True or p.all2all_backend != 'deepep_high_throughput'
            or any(type(getattr(p, name)) is not int or getattr(p, name) != value
                   for name, value in (('pipeline_parallel_size', 1),
                                       ('decode_context_parallel_size', 1)))
            or (not pcp and (type(p.prefill_context_parallel_size) is not int
                             or p.prefill_context_parallel_size != 1))
            or any(getattr(p, name, False) for name in (
                'enable_dbo', 'enable_eplb', 'enable_elastic_ep', 'enable_fault_tolerance',
                'use_ubatching'))
            or p.eplb_config.num_redundant_experts != 0
            or getattr(model.hf_text_config, 'flash_deepep_native1536', False)
            or additional.get('hy4_flash_pp', False)
            or model.enforce_eager is not False or not config.use_v2_model_runner
            or model.hf_text_config.model_type != 'hy_v4_flash' or model.quantization != 'compressed-tensors'
            or model.multimodal_config is None or model.multimodal_config.language_model_only is not True
            or config.kernel_config.moe_backend != selected_backend(config)
            or config.cache_config.cache_dtype != 'fp8_ds_mla' or config.cache_config.enable_prefix_caching is not True
            or config.speculative_config is not None or config.lora_config is not None
            or config.attention_config.hisparse_config is not None
            or breakable or compilation.mode.name != 'VLLM_COMPILE'
            or compilation.cudagraph_mode.name != 'PIECEWISE' or compilation.cudagraph_mm_encoder
            or compilation.use_inductor_graph_partition or compilation.pass_config.fuse_attn_quant
            or getattr(compilation.pass_config, 'enable_sp', False)
            or (priority.rms_norm and priority.rms_norm[0] != 'native')
            or (priority.fused_add_rms_norm and priority.fused_add_rms_norm[0] != 'native')):
        raise ValueError('Flash HT Graph requires an explicit target-only native Mooncake '
                         'EP producer with DP or PCP token ownership '
                         'with PIECEWISE, APC, native norms and bounded W4A8, '
                         'without DFly/HiSparse/PP/SP/DBO')
    validate_token_budgets(
        config.scheduler_config,
        megamoe_pcp_size=p.prefill_context_parallel_size if pcp and mega_requested(config) else 1,
    )
    splitting = compilation.splitting_ops
    if splitting is not None and (not isinstance(splitting, list) or not splitting):
        raise ValueError('Flash HT Graph requires native nonempty attention splitting')
    if require_splitting and (splitting is None or not set(_MOE_OPS).issubset(splitting)):
        raise ValueError('Flash HT dynamic MoE dispatch must remain outside captured graphs')


def bind_config(config, *, deepep_auto=False):
    if not requested(config):
        return False
    if deepep_auto:
        raise ValueError('Flash HT Graph does not admit DeepEP auto dispatch')
    validate_config(config)
    compilation = config.compilation_config
    key = id(compilation)

    def remove(reference):
        with _lock:
            entry = _bindings.get(key)
            if entry is not None and entry[0] is reference:
                _bindings.pop(key)

    reference = weakref.ref(compilation, remove)
    with _lock:
        _bindings[key] = reference, os.getpid(), config.parallel_config.data_parallel_size
    return True


def _check_split_abi(function):
    original = inspect.unwrap(function)
    source = textwrap.dedent(inspect.getsource(original))
    node = ast.parse(source).body[0]
    digest = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
    if original.__module__ != 'vllm.config.compilation' or digest != _SPLIT_ABI:
        raise RuntimeError('Flash HT Graph reviewed Core splitting callback changed')


def prepare_splitting(compilation, backend, dp_size, original):
    if backend != 'deepep_high_throughput':
        return False
    with _lock:
        entry = _bindings.get(id(compilation))
        if entry is None:
            return False
        if (entry[0]() is not compilation or entry[1] != os.getpid()
                or type(dp_size) is not int or entry[2] != dp_size):
            raise RuntimeError('Flash HT Graph requires a current process-local config binding')
    if (compilation.mode.name != 'VLLM_COMPILE' or compilation.cudagraph_mode.name != 'PIECEWISE'
            or compilation.use_inductor_graph_partition):
        raise ValueError('Flash HT Graph compilation mode changed after admission')
    _check_split_abi(original)
    return True


def finish_splitting(compilation, piecewise):
    with _lock:
        entry = _bindings.get(id(compilation))
        if entry is None or entry[0]() is not compilation or entry[1] != os.getpid():
            raise RuntimeError('Flash HT Graph splitting requires its admitted config binding')
        # Core disables HT capture only for DP > 1; the PCP producer has DP = 1.
        expected_mode = 'PIECEWISE' if entry[2] == 1 else 'NONE'
    if (compilation.cudagraph_mode.name != expected_mode
            or not isinstance(compilation.splitting_ops, list) or not compilation.splitting_ops):
        raise RuntimeError('Flash HT Graph expected native attention splits and Core graph mode '
                           + expected_mode)
    for name in _MOE_OPS:
        if name not in compilation.splitting_ops:
            compilation.splitting_ops.append(name)
    compilation.cudagraph_mode = piecewise
