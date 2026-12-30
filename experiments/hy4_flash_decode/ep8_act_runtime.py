# SPDX-License-Identifier: Apache-2.0
"""Run in an isolated TP1 DP8 graph worker after the single-device comparison."""

import os
from collections import Counter

import torch

from .ep8_act_op import dispatch

_SEEN = set()


@torch.library.custom_op(
    "vllm::hy4_ep8_act_quant", mutates_args=(), device_types="cuda"
)
def activated(
    x: torch.Tensor, gate: torch.Tensor | None, precise: bool, waves: int
) -> tuple[torch.Tensor, torch.Tensor]:
    q, s = dispatch(x, gate, precise=precise, waves=waves)
    key = (x.shape[0], q.shape[1])
    if torch.cuda.is_current_stream_capturing() and key not in _SEEN:
        print("EP8_ACT_CAPTURE", os.getpid(), *key, int(precise), waves, flush=True)
        _SEEN.add(key)
    return q, s


@activated.register_fake
def _fake(x, gate, precise, waves):
    m, k = x.shape
    if gate is None:
        k = k // 2
    return x.new_empty((m, k), dtype=torch.int8), x.new_empty(
        (m, 1), dtype=torch.float32
    )


def projection(layer, x, gate):
    w, ws, ins, inz, azp = layer.scheme.kernel._get_layer_params(layer)
    k = x.shape[1] if gate is not None else x.shape[1] // 2
    if (
        w.dtype != torch.int8
        or w.shape != (k, 3072)
        or ws.dtype != torch.float32
        or ws.numel() != 3072
        or ins is not None
        or inz is not None
        or azp is not None
        or x.dtype != torch.bfloat16
        or (gate is None and k != 1536)
        or (gate is not None and k not in (8192, 16384))
    ):
        raise ValueError("Invalid EP8 INT8 projection")
    q, scale = torch.ops.vllm.hy4_ep8_act_quant(
        x, gate, layer._ep8_precise, layer._ep8_waves
    )
    return torch.ops.vllm.int8_scaled_mm_func(q, w, scale, ws, x.dtype, None)


def prepare(model):
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.kernels.linear.scaled_mm.triton import (
        TritonInt8ScaledMMLinearKernel,
    )
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.models.hy_v4.nvidia.moe import HYV4FeedForward

    from .ep8_act_config import selection

    cfg = get_current_vllm_config()
    parallel = cfg.parallel_config
    spec = cfg.speculative_config
    if not (
        len(model) == 42
        and parallel.tensor_parallel_size == 1
        and parallel.data_parallel_size == 8
        and parallel.enable_expert_parallel
        and parallel.pipeline_parallel_size == 1
        and cfg.lora_config is None
        and cfg.kv_transfer_config is None
        and spec is not None
        and spec.method == "dfly"
        and spec.num_speculative_tokens == 5
        and cfg.compilation_config.backend == "inductor"
        and cfg.compilation_config.cudagraph_mode.name == "FULL_AND_PIECEWISE"
    ):
        raise RuntimeError("Expected the DFly5 EP8 Inductor trial")
    choices = selection(os.environ["HY4_EP8_ACT"])
    counts = Counter()

    def enable(layer, width):
        method = getattr(getattr(layer, "scheme", None), "kernel", None)
        if not (
            type(layer) is RowParallelLinear
            and layer.tp_size == 1
            and layer.input_is_parallel
            and layer.bias is None
            and layer.return_bias
            and type(method) is TritonInt8ScaledMMLinearKernel
            and "apply_weights" not in method.__dict__
            and method.config.is_channelwise
            and not method.config.is_static_input_scheme
            and method.config.input_symmetric
            and layer.input_size_per_partition == width
            and layer.output_size == 3072
        ):
            raise RuntimeError("Unexpected EP8 projection owner")
        layer._ep8_precise, layer._ep8_waves = choices[width]
        counts[width] += 1

    for layer in model:
        if not 1 <= layer.layer_idx <= 41:
            continue
        attn = layer.self_attn
        w = attn.num_local_heads * attn.v_head_dim
        if w in choices:
            if attn._gate_quant:
                raise RuntimeError("Refuse a second activation quantizer")
            enable(attn.o_proj, w)
            attn._ep8_gate = True
        if 1536 in choices:
            if type(layer.mlp.shared_experts) is not HYV4FeedForward:
                raise RuntimeError("Unexpected shared expert")
            enable(layer.mlp.shared_experts.down_proj, 1536)
            layer.mlp._ep8_silu = True
    if counts != {w: {8192: 11, 16384: 30, 1536: 41}[w] for w in choices}:
        raise RuntimeError(f"Invalid EP8 projection counts {counts}")
    print("EP8_ACT_BOUND", os.getpid(), os.environ["HY4_EP8_ACT"], flush=True)
