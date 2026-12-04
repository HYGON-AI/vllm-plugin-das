# SPDX-License-Identifier: Apache-2.0
"""Serialized channelwise FP8 output and vocabulary projections for DSV4.1."""

import json
from functools import lru_cache
from pathlib import Path
from types import MethodType

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearMethodBase
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.model_executor.parameter import ChannelQuantScaleParameter, ModelWeightParameter
from vllm.utils.torch_utils import direct_register_custom_op

from .dsv41_channel_fp8 import HcuDSV41ChannelFP8Config

logger = init_logger(__name__)


@lru_cache(maxsize=8)
def _checkpoint_keys(model_path: str) -> frozenset[str]:
    index = Path(model_path) / "model.safetensors.index.json"
    if not index.is_file():
        return frozenset()
    with index.open() as stream:
        return frozenset(json.load(stream)["weight_map"])


def projection_keys(config) -> frozenset[str]:
    if not isinstance(config.quant_config, HcuDSV41ChannelFP8Config):
        return frozenset()
    return _checkpoint_keys(config.model_config.model)


def _fp8_projection_shape(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[-2]))


def _fp8_projection(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    import deepgemm
    from lightop.quant import per_token_quant_fp8

    output = _fp8_projection_shape(x, weight, scale)
    if x.numel() == 0:
        return output

    quantized, token_scale = per_token_quant_fp8(x.contiguous())
    # The full vocabulary is too wide for one efficient GEMM on HCU.
    width = weight.shape[-2]
    tiles = (width + 16383) // 16384
    if weight.ndim == 2 and tiles > 1 and width % tiles == 0:
        channels = width // tiles
        output = x.new_empty((tiles, x.shape[0], channels))
        deepgemm.fp8_gemm(
            (
                quantized.unsqueeze(0).expand(tiles, -1, -1).contiguous(),
                token_scale.unsqueeze(0).expand(tiles, -1, -1).contiguous(),
            ),
            (weight.view(tiles, channels, -1), scale.view(tiles, channels, 1)),
            output,
        )
        return output.transpose(0, 1).reshape(x.shape[0], width)

    deepgemm.fp8_gemm((quantized, token_scale), (weight, scale), output)
    return output


direct_register_custom_op(
    op_name="hcu_dsv41_fp8_projection",
    op_func=_fp8_projection,
    fake_impl=_fp8_projection_shape,
)


class ChannelFP8ProjectionMethod(LinearMethodBase):
    def create_weights(
        self, layer, input_size_per_partition, output_partition_sizes,
        input_size, output_size, params_dtype, **extra_weight_attrs
    ):
        rows = sum(output_partition_sizes)
        device = layer.weight.device

        def load_fp8(param, tensor, *args, **kwargs):
            if tensor.dtype != param.dtype:
                raise ValueError(
                    f"DSV4.1 FP8 projection expected {param.dtype}, got {tensor.dtype}"
                )
            return extra_weight_attrs["weight_loader"](param, tensor, *args, **kwargs)

        layer.register_parameter(
            "weight",
            ModelWeightParameter(
                data=torch.empty(
                    (rows, input_size_per_partition),
                    device=device,
                    dtype=torch.float8_e4m3fn,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=load_fp8,
            ),
        )
        layer.register_parameter(
            "weight_scale_inv",
            ChannelQuantScaleParameter(
                data=torch.empty((rows, 1), device=device, dtype=torch.float32),
                output_dim=0,
                weight_loader=load_fp8,
            ),
        )

    def apply(self, layer, x, bias=None):
        width = x.shape[-1]
        output = torch.ops.vllm.hcu_dsv41_fp8_projection(
            x.reshape(-1, width), layer.weight, layer.weight_scale_inv
        ).reshape(*x.shape[:-1], layer.weight.shape[0])
        return output if bias is None else output + bias


def _bind_projection(layer):
    method = ChannelFP8ProjectionMethod()
    method.create_weights(
        layer,
        layer.input_size_per_partition,
        layer.output_partition_sizes,
        layer.input_size,
        layer.output_size,
        layer.params_dtype,
        weight_loader=layer.weight_loader,
    )
    layer.quant_method = method
    if hasattr(layer, "update_param_tp_status"):
        layer.update_param_tp_status()


def bind_vocab_head(head, keys, checkpoint_prefix):
    if checkpoint_prefix + ".weight_scale_inv" not in keys:
        return False
    if isinstance(head, PPMissingLayer):
        return False
    if head.tp_size != 1 or head.num_embeddings_per_partition != head.org_vocab_size:
        raise ValueError("DSV4.1 FP8 vocabulary projection requires an unpadded TP1 head")
    _bind_projection(head)
    logger.info_once("DSV4.1 channel FP8 vocabulary projection: %s", checkpoint_prefix)
    return True


def _project_wo_a(attention, attn_out, positions):
    groups = attention.n_local_groups
    rank = attention.o_lora_rank
    width = attention.n_local_heads * attention.head_dim // groups
    rows = attn_out.shape[0]
    # The HCU attention backend has already applied inverse RoPE.
    inputs = attn_out[:, :attention.n_local_heads].reshape(rows, groups, width)
    weight = attention.wo_a.weight.view(groups, rank, width)
    scale = attention.wo_a.weight_scale_inv.view(groups, rank, 1)
    output = torch.ops.vllm.hcu_dsv41_fp8_projection(inputs.transpose(0, 1), weight, scale)
    return attention._wo_b_after_wo_a(output.transpose(0, 1).reshape(rows, groups * rank))


def bind_wo_a(layers, keys, checkpoint_prefix):
    for i, layer in enumerate(layers):
        name = f"{checkpoint_prefix}.{i}.attn.wo_a.weight_scale_inv"
        if name not in keys or not hasattr(layer, "attn"):
            continue
        attention = layer.attn
        _bind_projection(attention.wo_a)
        attention._o_proj = MethodType(_project_wo_a, attention)
        logger.info_once("DSV4.1 channel FP8 WO-A: %s", checkpoint_prefix)
