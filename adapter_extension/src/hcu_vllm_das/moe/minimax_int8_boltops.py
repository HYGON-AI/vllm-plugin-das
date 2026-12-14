"""Scoped v0.28 BoltOps whole-call fallback for MiniMax M2.5 INT8 EP8."""

from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
import inspect
import logging
import os
from pathlib import Path
import sys
from types import CodeType

import torch


_MODULE = 'boltops.fused_moe.triton.fused_moe'
_ARGUMENTS = frozenset((
    'hidden_states', 'w1', 'w2', 'topk_weights', 'topk_ids', 'activation',
    'apply_router_weight_on_input', 'use_fp8_w8a8', 'use_int8_w8a8',
    'use_int8_w8a16', 'use_int4_w4a16', 'per_channel_quant',
    'global_num_experts', 'expert_map', 'w1_scale', 'w2_scale',
    'w1_zp', 'w2_zp', 'a1_scale', 'a2_scale', 'block_shape',
))
_OPTIONAL_ARGUMENTS = frozenset((
    'output_dtype', 'inplace', 'is_gated', 'b1', 'b2', 'use_int4_w4a8',
    'no_combine', 'routed_scaling_factor', 'gemm1_alpha', 'gemm1_limit',
    'activation_situ_beta', 'activation_situ_linear_beta',
    'use_mxfp4_w4a8', 'use_ue8m0', 'use_mxfp8', 'gemm1_beta',
))


def identity_files():
    """Bind installed optional provider inputs without importing its kernels."""
    specification = find_spec('boltops')
    if specification is None:
        return {}
    locations = specification.submodule_search_locations
    if locations is None or len(locations) != 1:
        raise RuntimeError('BoltOps must have one concrete package directory')
    root = Path(next(iter(locations)))
    return {
        'boltops/' + str(path.relative_to(root)): path
        for path in root.rglob('*')
        if path.is_file() and path.suffix in (
            '.py', '.so', '.co', '.hsaco', '.csv', '.json',
            '.c', '.cpp', '.cu', '.hip', '.h', '.hpp', '.cuh', '.S',
        )
    }


def target_geometry(config, architecture):
    parallel = config.moe_parallel_config
    geometry = (config.num_experts, config.num_logical_experts,
                config.num_local_experts, config.hidden_dim,
                config.intermediate_size_per_partition, config.experts_per_token)
    return (
        architecture == 'gfx936' and config.in_dtype == torch.bfloat16
        and geometry == (256, 256, 32, 3072, 1536, 8)
        and parallel.use_ep and parallel.ep_size == 8 and parallel.tp_size == 1
        and parallel.dp_size == 1 and parallel.pcp_size == 1
        and not parallel.is_sequence_parallel and not parallel.enable_eplb
        and not parallel.use_passthrough_all2all
    )


def enabled_for_model(hf_config):
    if getattr(hf_config, 'model_type', None) != 'minimax_m2':
        return False
    enabled = getattr(hf_config, 'minimax_int8_boltops_fallback', True)
    if not isinstance(enabled, bool):
        raise ValueError('minimax_int8_boltops_fallback must be a boolean')
    return enabled


def _guard_signature(function):
    if getattr(function, '__module__', None) != 'boltops.utility.torch_guard':
        raise RuntimeError('BoltOps fused_experts_impl has an unsupported ABI wrapper')
    guard = import_module('boltops.utility.torch_guard')

    def nested_codes(code):
        for constant in code.co_consts:
            if isinstance(constant, CodeType):
                yield constant
                yield from nested_codes(constant)

    codes = [code for code in nested_codes(guard.torch_compile_guard.__code__)
             if code.co_name == 'wrapper_custom']
    if (len(codes) != 1 or getattr(function, '__code__', None) is not codes[0]
            or function.__globals__ is not guard.__dict__):
        raise RuntimeError('BoltOps fused_experts_impl has an unsupported ABI wrapper')
    closure = inspect.getclosurevars(function).nonlocals
    if (closure.get('loadName') != 'fused_experts_impl'
            or closure.get('input_is_tensor') is not True
            or closure.get('return_non_tensor') is not False
            or closure.get('torch') is not torch):
        raise RuntimeError('BoltOps fused_experts_impl has an unsupported dispatch wrapper')
    schema = torch.ops.boltops.fused_experts_impl.default._schema
    if schema.name != 'boltops::fused_experts_impl':
        raise RuntimeError('BoltOps fused_experts_impl has an unsupported dispatcher schema')
    return inspect.Signature([
        inspect.Parameter(argument.name,
            inspect.Parameter.KEYWORD_ONLY if argument.kwarg_only
            else inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=argument.default_value if argument.has_default_value()
            else inspect.Parameter.empty)
        for argument in schema.arguments
    ])


def validate_abi(function):
    if not callable(function):
        raise RuntimeError('BoltOps fused_experts_impl is not callable')
    signature = inspect.signature(function)
    if any(parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
           for parameter in signature.parameters.values()):
        signature = _guard_signature(function)
    parameters = signature.parameters
    if not _ARGUMENTS.issubset(parameters) or not set(parameters).issubset(
        _ARGUMENTS | _OPTIONAL_ARGUMENTS
    ) or any(parameter.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
             for parameter in parameters.values()):
        raise RuntimeError('BoltOps fused_experts_impl has an unsupported ABI')
    try:
        signature.bind(**dict.fromkeys(_ARGUMENTS))
    except TypeError as error:
        raise RuntimeError('BoltOps fused_experts_impl requires unsupported arguments') from error


@dataclass(frozen=True)
class PreparedFallback:
    module: object
    function: object
    pid: int

    def __call__(self, **arguments):
        if (self.pid != os.getpid() or sys.modules.get(_MODULE) is not self.module
                or self.module.fused_experts_impl is not self.function):
            raise RuntimeError('MiniMax BoltOps fallback owner changed; restart the process')
        return self.function(**arguments)


def prepare():
    try:
        module = import_module(_MODULE)
    except ImportError as error:
        raise RuntimeError('MiniMax INT8 EP8 requires the v0.28-compatible BoltOps fallback') from error
    function = getattr(module, 'fused_experts_impl', None)
    validate_abi(function)
    from vllm.logger import init_logger

    init_logger('vllm.' + __name__).log(
        logging.INFO,
        'MiniMax INT8 EP8 fallback prepared: provider=BoltOps entry=%s file=%s '
        'scope=minimax_m2,gfx936,E256/local32,H3072,I1536,top8',
        _MODULE + '.fused_experts_impl', module.__file__,
    )
    return PreparedFallback(module, function, os.getpid())
