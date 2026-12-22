"""FP32 TP reductions for qualified MiniMax M2 INT8 EP8 checkpoints."""

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.linear import RowParallelLinear

from .moe.minimax_int8_boltops import target_geometry

logger = init_logger(__name__)


def enabled():
    config = get_current_vllm_config_or_none()
    model = getattr(config, 'model_config', None)
    parallel = getattr(config, 'parallel_config', None)
    hf_config = getattr(model, 'hf_config', None)
    if (getattr(hf_config, 'model_type', None) != 'minimax_m2'
            or getattr(getattr(config, 'kernel_config', None), 'moe_backend', None) != 'aiter'):
        return False
    opt_in = getattr(hf_config, 'minimax_int8_fp32_reduce', False)
    if not isinstance(opt_in, bool):
        raise ValueError('minimax_int8_fp32_reduce must be a boolean')
    if (
        not opt_in or getattr(model, 'quantization', None) != 'compressed-tensors'
        or getattr(model, 'dtype', None) != torch.bfloat16
        or tuple(getattr(hf_config, name, None) for name in (
            'hidden_size', 'intermediate_size', 'num_local_experts',
            'num_experts_per_tok',
        )) != (3072, 1536, 256, 8)
        or tuple(getattr(parallel, name, None) for name in (
            'tensor_parallel_size', 'data_parallel_size', 'pipeline_parallel_size',
            'prefill_context_parallel_size', 'decode_context_parallel_size',
        )) != (8, 1, 1, 1, 1)
        or not getattr(parallel, 'enable_expert_parallel', False)
        or getattr(parallel, 'expert_placement_strategy', None) != 'linear'
        or getattr(parallel, 'enable_eplb', False)
        or getattr(parallel, 'enable_dbo', False)
        or getattr(parallel, 'ubatch_size', 0) > 1
        or getattr(config, 'speculative_config', None) is not None
    ):
        return False
    # Core normalizes both quantization_config and compression_config.
    # Prefer the same resolved scheme that admitted the checkpoint.
    arch = getattr(model, 'model_arch_config', None)
    quantization = getattr(arch if arch is not None else hf_config, 'quantization_config', None)
    if not isinstance(quantization, dict):
        return False
    groups = quantization.get('config_groups', {})
    if not isinstance(groups, dict) or not groups:
        return False
    for group in groups.values():
        if not isinstance(group, dict):
            return False
        for name, strategy, dynamic in (
            ('weights', 'channel', False), ('input_activations', 'token', True),
        ):
            scheme = group.get(name)
            if not isinstance(scheme, dict) or any((
                scheme.get('num_bits') != 8, scheme.get('type') != 'int',
                scheme.get('strategy') != strategy,
                scheme.get('dynamic') is not dynamic,
                scheme.get('symmetric') is not True,
            )):
                return False
    from .int8_activation import require_published

    return require_published() == 'gfx936'


class HcuMiniMaxRowParallelLinear(RowParallelLinear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._minimax_fp32_reduce = (
            enabled() and self.tp_size == 8 and self.reduce_results
            and self.input_is_parallel and self.bias is None
            and self.input_size == 6144 and self.output_size == 3072
            and self.prefix.endswith('.self_attn.o_proj')
        )
        if self._minimax_fp32_reduce:
            logger.info_once('MiniMax INT8 EP8 FP32 all-reduce enabled: attention output')

    def forward(self, input_):
        if not self._minimax_fp32_reduce:
            return super().forward(input_)
        partial = self.quant_method.apply(self, input_, None)
        output = tensor_model_parallel_all_reduce(partial.float()).to(partial.dtype)
        return (output, None) if self.return_bias else output


class HcuMiniMaxMoERunner(MoERunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._minimax_fp32_reduce = (
            enabled() and target_geometry(self.moe_config, 'gfx936')
            and self.shared_experts is None
            and self.routed_input_transform is None
            and self.routed_output_transform is None
        )
        if self._minimax_fp32_reduce:
            logger.info_once('MiniMax INT8 EP8 FP32 all-reduce enabled: routed experts')

    def _maybe_reduce_final_output(self, states, trunc_size, output_is_reduced=None):
        reduced = (self._fused_output_is_reduced if output_is_reduced is None
                   else output_is_reduced)
        promote = (
            self._minimax_fp32_reduce and states.dtype == torch.bfloat16
            and not self.moe_config.is_sequence_parallel
            and not self.moe_config.skip_final_all_reduce and not reduced
        )
        result = super()._maybe_reduce_final_output(
            states.float() if promote else states, trunc_size, output_is_reduced,
        )
        return result.to(states.dtype) if promote else result


_LAYERS = (
    (RowParallelLinear, HcuMiniMaxRowParallelLinear),
    (MoERunner, HcuMiniMaxMoERunner),
)


def conflicting_layer() -> str | None:
    from vllm.model_executor.custom_op import op_registry_oot

    for original, replacement in _LAYERS:
        owner = op_registry_oot.get(original.__name__)
        if owner is not None and owner is not replacement:
            return original.__name__
    return None


def install():
    from vllm.model_executor.custom_op import op_registry_oot

    conflict = conflicting_layer()
    if conflict is not None:
        raise RuntimeError(f'MiniMax reduction layer already owned: {conflict}')
    for original, replacement in _LAYERS:
        if original.__name__ not in op_registry_oot:
            original.register_oot(replacement)
    check_health()


def check_health():
    from vllm.model_executor.custom_op import op_registry_oot

    if any(op_registry_oot.get(original.__name__) is not replacement
           for original, replacement in _LAYERS):
        raise RuntimeError('MiniMax reduction layer owner changed; restart the process')
