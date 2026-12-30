"""Configuration shared by V4 quantization and graph selection."""

from threading import RLock
from typing import Literal, get_args, get_origin

_lock = RLock()
_annotation = None
PRO_TP16_SHARD = (384, 7168, 192)


def use_pro_tp16_graphs(config):
    """Admit only the packed Pro target that uses Core's C4 eager break."""
    from .dsv4_registration import channel_quant_kind

    if channel_quant_kind(getattr(config, "quant_config", None)) != "dsv4_slimquant":
        return False
    import torch
    from hcu_adapter.features.dsa import deepseek_v4_indexer
    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.config.utils import is_runtime_default

    cc = config.compilation_config
    # Core's DSpark loader calls replace(target, ...) with the same resolved
    # CompilationConfig. Rechecking only the unset fields would switch off
    # breakable capture on the target while creating the draft.
    automatic = is_runtime_default(cc.mode) and is_runtime_default(cc.cudagraph_mode)
    resolved = (
        cc.use_breakable_cudagraph is True and cc.mode == CompilationMode.NONE
        and cc.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE
    )
    if not (automatic or resolved):
        return False
    model = config.model_config
    hf = model.hf_config
    p = config.parallel_config
    experts, hidden, intermediate = PRO_TP16_SHARD
    # The C4 capability owns the HCU, KV, TP/DP and indexer constraints.
    return (
        not model.enforce_eager and model.dtype == torch.bfloat16
        and not p.enable_expert_parallel and p.pipeline_parallel_size == 1
        and not p.enable_dbo and not p.enable_eplb and not p.enable_elastic_ep
        and getattr(hf, "n_routed_experts", None) == experts
        and getattr(hf, "hidden_size", None) == hidden
        and getattr(hf, "moe_intermediate_size", None) == intermediate * p.tensor_parallel_size
        and getattr(hf, "swiglu_limit", None) == 10
        and deepseek_v4_indexer.matches(config)
    )


def publish_backend_choice():
    global _annotation
    from pydantic.dataclasses import rebuild_dataclass
    from vllm.config import ParallelConfig
    from vllm.engine.arg_utils import _compute_kwargs

    with _lock:
        field = ParallelConfig.__dataclass_fields__["all2all_backend"]
        annotation = field.type
        if _annotation is not None:
            if annotation != _annotation:
                raise RuntimeError("V4 all-to-all config schema ownership changed")
            return
        if get_origin(annotation) is not Literal:
            raise RuntimeError("V4 requires the v0.33 Literal all-to-all schema")
        choices = get_args(annotation)
        if "deepep_auto" in choices:
            raise RuntimeError("Core already owns deepep_auto; re-evaluate plugin dispatch")
        extended = Literal[(*choices, "deepep_auto")]
        field.type = extended
        ParallelConfig.__annotations__["all2all_backend"] = extended
        ParallelConfig.__pydantic_fields__["all2all_backend"].annotation = extended
        rebuild_dataclass(ParallelConfig, force=True)
        _compute_kwargs.cache_clear()
        _annotation = extended


def require_backend_choice():
    from vllm.config import ParallelConfig

    if (_annotation is None
            or ParallelConfig.__dataclass_fields__["all2all_backend"].type != _annotation
            or ParallelConfig.__pydantic_fields__["all2all_backend"].annotation != _annotation):
        raise RuntimeError("V4 all-to-all config schema is absent or changed")
