"""Qualified SlimQuant checkpoint-scale ABI for the gfx936 R1 EP8 shard."""

import hashlib
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from .moe.aiter_plans import shared_plan


_VERSIONS = {
    "aiter": "0.1.8+dtk2610.torch2130.2611301717.g719082",
    "torch": "2.13.0+dtk2610.2611271203.ga917fe",
    "triton": "3.7.0+dtk2610.torch2130.2611251948.g0d7c9c",
}
_HOST_SOURCES = {
    "moe.py": "7a9ef4173b1ad3949293b659c27fa37f4292bc9ef4bf3ea71c0d991317796e50",
    "fused_moe_c.py": "3102aefa0501e85c71b0449039808a959a302989d5e0e71ee9af18d5afd8bee6",
    "ops/shuffle.py": "07ca42fabba7be48789805cc357a16963301d9ac48cf8796deb76592b2b61713",
}


@lru_cache(maxsize=1)
def qualified_host():
    try:
        if any(version(package) != expected for package, expected in _VERSIONS.items()):
            return False
    except PackageNotFoundError:
        return False
    import aiter

    root = Path(aiter.__file__).resolve().parent
    try:
        return all(
            hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
            for name, expected in _HOST_SOURCES.items()
        )
    except OSError:
        return False


def qualified_geometry(moe, layer):
    from .moe.aiter_plans import packed_activation

    parallel = moe.moe_parallel_config
    return (
        packed_activation(moe, allow_uninterleaved=True).plain_silu
        and layer._slimquant_geometry == (32, 7168, 2048)
        and moe.num_experts == 256
        and moe.experts_per_token == 8
        and moe.in_dtype == torch.bfloat16
        and 0 < moe.max_num_tokens <= 16384
        and parallel.use_ep
        and parallel.ep_size == 8
        and parallel.tp_size == 1
        and parallel.dp_size == 1
        and parallel.all2all_backend == "allgather_reducescatter"
    )


def _legacy_config(query, tokens, quant_type, solution_type):
    available, selected = query(
        M=tokens, E=32, N1=4096, N2=7168, K=7168, top_k=8,
        block_size=0, dtype=torch.bfloat16, quant_type=quant_type,
        activation="silu", use_shuffle=1, spec_sol_type="moe_c",
    )
    if not available or selected.solution_type != solution_type:
        raise RuntimeError("Qualified SlimQuant legacy MOE_C config is unavailable")
    return selected


class LegacyMoeC:
    def __init__(self, layer):
        from aiter.moe import (
            MoeQuantType,
            MoeSolutionType,
            aiter_moe,
            aiter_moe_shfl_weight,
            get_aiter_moe_config,
        )

        self._quant_type = MoeQuantType.W4A8
        self._solution_type = MoeSolutionType.MOE_C
        self._get_config = get_aiter_moe_config
        self._apply = aiter_moe
        self.weights = aiter_moe_shfl_weight(
            layer.w13_weight, layer.w2_weight, self.config(1)
        )
        self.scales = (layer.w13_weight_scale, layer.w2_weight_scale)

    def config(self, tokens):
        if not 1 <= tokens <= 16384:
            raise ValueError("SlimQuant legacy MOE_C qualifies 1..16384 tokens")
        return shared_plan(
            self._get_config, _legacy_config, tokens, self._quant_type, self._solution_type, family="w4a8",
        )

    def __call__(self, inputs, routes, ids):
        if inputs.shape[0] == 0:
            return torch.empty_like(inputs)
        return self._apply(
            inputs, *self.weights, routes, ids, self.config(inputs.shape[0]),
            activation="silu", w1_scale=self.scales[0], w2_scale=self.scales[1],
            global_num_experts=32, use_weight_shuffle=True,
            output_dtype=torch.bfloat16,
        )


def uses_legacy_moec(moe, layer):
    """Decide before Core checks IPC support, without shuffling any weights."""
    if not qualified_geometry(moe, layer):
        return False
    weight = layer.w13_weight
    if weight.is_cuda:
        device = weight.device
    elif weight.is_meta and torch.cuda.is_available():
        # The IPC consumer constructs a meta skeleton on the worker's rank.
        device = torch.device("cuda")
    else:
        return False
    architecture = torch.cuda.get_device_properties(device).gcnArchName
    return architecture.split(":")[0] == "gfx936" and qualified_host()


def prepare_legacy_moec(moe, layer):
    if not uses_legacy_moec(moe, layer):
        return None
    return LegacyMoeC(layer)
