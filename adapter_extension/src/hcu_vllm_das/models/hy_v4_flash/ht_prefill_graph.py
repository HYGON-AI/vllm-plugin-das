# SPDX-License-Identifier: Apache-2.0
"""Opt-in HT producer graphs with dynamic MoE dispatch outside capture."""

import ast
import hashlib
import inspect
import os
import textwrap
from threading import RLock
import weakref


FLAG = 'HCU_HY4_FLASH_EXPERIMENTAL_HT_PREFILL_GRAPH'
_FLAGS = ('HCU_HY4_FLASH_EXPERIMENTAL_PD',
          'HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD', FLAG)
_MOE_OPS = ('vllm::moe_forward', 'vllm::moe_forward_shared')
_SPLIT_ABI = 'ce47b90b5809a867b91223d14277c770f4c96779e8de9e15e695173386e6100a'
_lock = RLock()
_bindings = {}


def requested(config):
    return (os.environ.get(FLAG) == '1'
            and getattr(config.model_config.hf_text_config, 'flash_deepep_ht', False) is True)


def validate_config(config, *, require_splitting=False, breakable=False):
    from .pcp_ep_ht_runtime import requested as pcp_requested, validate_topology
    from .megamoe_runtime import BACKEND as MEGAMOE_BACKEND, selected_backend
    from .supernode16 import enabled as supernode_enabled

    model, p, compilation = config.model_config, config.parallel_config, config.compilation_config
    transfer, priority = config.kv_transfer_config, config.kernel_config.ir_op_priority
    additional = getattr(config, 'additional_config', None) or {}
    pcp = pcp_requested(config)
    if pcp:
        validate_topology(config)
    large_budget = additional.get('hy4_flash_pcp_large_budget', False)
    supernode = supernode_enabled(config)
    max_requests = 1024 if supernode else 16
    if type(large_budget) is not bool:
        raise ValueError('hy4_flash_pcp_large_budget must be a boolean')
    if large_budget and (not pcp or os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_PCP_LARGE_BUDGET') != '1'):
        raise ValueError('Flash large budget requires the explicit PCP producer opt-in')
    if large_budget and (type(config.scheduler_config.max_num_seqs) is not int
                         or not 1 <= config.scheduler_config.max_num_seqs <= max_requests):
        raise ValueError(f'Flash large PCP budget requires at most {max_requests} producer requests')
    backend = selected_backend(config)
    token_limit = 32768 if large_budget else 8192
    # validate_topology above pins the opted-in supernode to TP1/DP1/PCP16/EP16.
    # 40960 tokens plus rounding for 1024 requests need at most 4608 rows/rank.
    if large_budget and supernode and backend == MEGAMOE_BACKEND:
        token_limit = 40960
    if os.environ.get('HCU_HY4_FLASH_PCP4_MAX_LOCAL_BUDGET') == '1':
        from ...dsv41.profile_worker import local_token_bound
        from .indexpool_dynamic_gate import ep4_producer

        schedule = config.scheduler_config
        # The qualified EP4 baseline admits 10240 rows, INCLUDING
        # PCP's two mirrored chunks and per-request rounding. A raw40960
        # budget with16 requests would require10272 rows and is unsafe.
        if (not (large_budget and pcp and backend == MEGAMOE_BACKEND
                 and ep4_producer(config))
                or schedule.max_num_seqs != 16
                or schedule.max_num_batched_tokens != 40832
                or schedule.max_num_scheduled_tokens != 40832
                or schedule.async_scheduling is not False
                or max(compilation.cudagraph_capture_sizes or (0,)) > 10240
                or local_token_bound(40832, 16, 4) != 10240):
            raise ValueError('Flash PCP4 maximum-local-budget experiment requires '
                             'synchronous EP4 MegaMoE, 40832/40832 tokens, '
                             '16 sequences and at most10240 local rows')
        token_limit = 40832
    if os.environ.get('HCU_HY4_FLASH_PCP4_64K_BUDGET') == '1':
        from ...dsv41.profile_worker import local_token_bound
        from .indexpool_dynamic_gate import ep4_producer

        schedule = config.scheduler_config
        # Subtract the worst-case mirrored-chunk padding before selecting a
        # power-of-two per-rank workspace. Provider MLS g00880b supports this
        # capacity; GPU memory fit and throughput still need qualification.
        if (not (large_budget and pcp and backend == MEGAMOE_BACKEND and ep4_producer(config))
                or os.environ.get('HCU_HY4_FLASH_PCP4_MAX_LOCAL_BUDGET') == '1'
                or schedule.max_num_seqs != 16 or schedule.async_scheduling is not False
                or schedule.max_num_batched_tokens != 65408
                or schedule.max_num_scheduled_tokens != 65408
                or max(compilation.cudagraph_capture_sizes or (0,)) > 16384
                or local_token_bound(65408, 16, 4) != 16384):
            raise ValueError('Flash PCP4 64K experiment requires synchronous MegaMoE, '
                             '65408/65408 tokens,16 sequences and<=16384 local rows')
        token_limit = 65408
    # P-only experiment. Protect the existing IPC/Engram ceiling even at
    # worst-case two-chunk PCP rounding. Do not expand admission on DP or D.
    if os.environ.get('HCU_HY4_FLASH_PCP16_65K') == '1':
        from ...dsv41.profile_worker import local_token_bound

        schedule = config.scheduler_config
        if (not (large_budget and supernode and pcp and backend == MEGAMOE_BACKEND)
                or schedule.max_num_seqs != 256
                or schedule.max_num_batched_tokens != 65536
                or schedule.max_num_scheduled_tokens != 65536
                or schedule.async_scheduling is not False
                or additional.get('hyv4_flash_engram_ep16') is not True
                or max(compilation.cudagraph_capture_sizes or (0,)) > 4608
                or local_token_bound(65536, 256, p.prefill_context_parallel_size) != 4608):
            raise ValueError('Flash PCP16 65K requires synchronous MegaMoE P16, '
                             'Engram EP16, 65536/65536 tokens and 256 sequences')
        token_limit = 65536
    eager_diagnostic = (
        os.environ.get("HCU_FLASH_PCP_EAGER_DIAGNOSTIC") == "1"
        and pcp and model.enforce_eager is True
        and compilation.mode.name == "NONE"
        and compilation.cudagraph_mode.name == "NONE"
    )
    connector_module = 'hcu_vllm_das.hy4_pcp_mooncake' if pcp else None
    topologies = ((1, 1, 1),) if pcp else ((2, 2, 2), (2, 4, 4))
    dimensions = (p.tensor_parallel_size, p.data_parallel_size, p.data_parallel_size_local)
    if (not requested(config) or any(os.environ.get(name) != '1' for name in _FLAGS)
            or transfer is None or transfer.kv_connector != 'MooncakeConnector'
            or transfer.kv_connector_module_path != connector_module or transfer.kv_role != 'kv_producer'
            or any(type(value) is not int for value in dimensions)
            or dimensions not in topologies
            or type(p.data_parallel_rank) is not int or not 0 <= p.data_parallel_rank < p.data_parallel_size
            or p.enable_expert_parallel is not True or p.all2all_backend != 'deepep_high_throughput'
            or any(type(getattr(p, name)) is not int or getattr(p, name) != value
                   for name, value in (('pipeline_parallel_size', 1),
                                       ('prefill_context_parallel_size', p.prefill_context_parallel_size if pcp else 1),
                                       ('decode_context_parallel_size', 1)))
            or any(getattr(p, name, False) for name in (
                'enable_dbo', 'enable_eplb', 'enable_elastic_ep', 'enable_fault_tolerance',
                'use_ubatching'))
            or p.eplb_config.num_redundant_experts != 0
            or getattr(model.hf_text_config, 'flash_deepep_native1536', False)
            or any(additional.get(name, False) for name in ('hy4_flash_tp_dp', 'hy4_flash_pp'))
            or (not eager_diagnostic and model.enforce_eager is not False) or not config.use_v2_model_runner
            or model.hf_text_config.model_type != 'hy_v4_flash' or model.quantization != 'compressed-tensors'
            or model.multimodal_config is None or model.multimodal_config.language_model_only is not True
            or config.kernel_config.moe_backend != backend
            or config.cache_config.cache_dtype != 'fp8_ds_mla' or config.cache_config.enable_prefix_caching is not True
            or config.speculative_config is not None or config.lora_config is not None
            or config.attention_config.hisparse_config is not None
            or any(type(getattr(config.scheduler_config, name)) is not int
                   or not 1 <= getattr(config.scheduler_config, name) <= token_limit for name in (
                       'max_num_batched_tokens', 'max_num_scheduled_tokens'))
            or breakable or (not eager_diagnostic and compilation.mode.name != 'VLLM_COMPILE')
            or (not eager_diagnostic and compilation.cudagraph_mode.name != 'PIECEWISE') or compilation.cudagraph_mm_encoder
            or compilation.use_inductor_graph_partition or compilation.pass_config.fuse_attn_quant
            or getattr(compilation.pass_config, 'enable_sp', False)
            or not priority.rms_norm or priority.rms_norm[0] != 'native'
            or not priority.fused_add_rms_norm or priority.fused_add_rms_norm[0] != 'native'):
        raise ValueError('Flash HT Graph requires an explicit target-only native Mooncake '
                         'TP2DP2EP4/TP2DP4EP8 or separately opted-in PCP8EP8/PCP16EP16 producer '
                         'with PIECEWISE, APC, native norms and bounded W4A8, '
                         'without DFly/HiSparse/PP/SP/DBO')
    if eager_diagnostic:
        return
    splitting = compilation.splitting_ops
    if splitting is not None and (not isinstance(splitting, list) or not splitting):
        raise ValueError('Flash HT Graph requires native nonempty attention splitting')
    if require_splitting and (splitting is None or not set(_MOE_OPS).issubset(splitting)):
        raise ValueError('Flash HT dynamic MoE dispatch must remain outside captured graphs')


def bind_config(config, *, deepep_auto=False):
    if os.environ.get(FLAG) != '1':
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
    if (os.environ.get('HCU_FLASH_PCP_EAGER_DIAGNOSTIC') == '1'
            and compilation.mode.name == compilation.cudagraph_mode.name == 'NONE'):
        return False
    if os.environ.get(FLAG) != '1' or backend != 'deepep_high_throughput':
        return False
    with _lock:
        entry = _bindings.get(id(compilation))
        if (entry is None or entry[0]() is not compilation or entry[1] != os.getpid()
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
        # Core disables HT capture only for DP > 1; PCP8/EP8 has DP = 1.
        expected_mode = 'PIECEWISE' if entry[2] == 1 else 'NONE'
    if (compilation.cudagraph_mode.name != expected_mode
            or not isinstance(compilation.splitting_ops, list) or not compilation.splitting_ops):
        raise RuntimeError('Flash HT Graph expected native attention splits and Core graph mode '
                           + expected_mode)
    for name in _MOE_OPS:
        if name not in compilation.splitting_ops:
            compilation.splitting_ops.append(name)
    compilation.cudagraph_mode = piecewise
