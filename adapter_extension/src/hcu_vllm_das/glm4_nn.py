# SPDX-License-Identifier: Apache-2.0
"""GLM4 BF16 NN layout, preserving Core parameter shapes and TP loaders."""
import logging
from hcu_adapter.extensions import ExtensionSpec

OWNER = "glm4-bf16-linear-nn"
_active = False
_log = logging.getLogger(__name__)


def nn_gemm(layer, x, weight, bias=None):
    # Core still presents [N,K]; its transpose is our contiguous [K,N].
    import torch
    if weight.ndim != 2 or weight.stride() != (1, weight.shape[0]):
        raise RuntimeError("GLM4 NN weight layout changed after loading")
    if x.shape[-1] != weight.shape[1]:
        raise RuntimeError("GLM4 NN activation/weight dimensions disagree")
    if bias is None:
        return torch.matmul(x, weight.t())
    if x.ndim == 2:
        return torch.addmm(bias, x, weight.t())
    return torch.matmul(x, weight.t()) + bias


def pack_linear(layer):
    """Keep parameter identity, logical shape and loader metadata unchanged."""
    import torch
    weight = layer.weight
    if weight.ndim != 2 or weight.dtype != torch.bfloat16:
        raise RuntimeError("GLM4 NN requires a BF16 matrix")
    method = layer.quant_method
    if getattr(method, "_gemm_impl", None) is nn_gemm:
        if weight.stride() != (1, weight.shape[0]):
            raise RuntimeError("GLM4 NN weight was replaced")
        return False
    with torch.no_grad():
        weight.data = weight.detach().t().contiguous().t()
    # Instance-owned dispatch: do not replace Core classes or global GEMM.
    method._gemm_impl = nn_gemm
    return True


def after_load(context):
    cfg = context.vllm_config
    mc = cfg.model_config
    if getattr(mc.hf_config, "model_type", None) != "glm4":
        return
    import torch
    from vllm import envs
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    if mc.quantization is not None or mc.dtype != torch.bfloat16:
        return
    if envs.VLLM_BATCH_INVARIANT:
        raise RuntimeError("GLM4 NN is not qualified for batch-invariant execution")
    if getattr(cfg.parallel_config, "pipeline_parallel_size", 1) != 1:
        raise RuntimeError("GLM4 NN is qualified only for PP1")
    from hcu_adapter.bridges.vllm import detect_hcu
    detected = detect_hcu()
    if not detected.detected or detected.architecture != "gfx936":
        return
    runner = context.worker.model_runner
    model = runner.model
    candidates = []
    for name, layer in model.named_modules():
        if not isinstance(layer, LinearBase):
            continue
        if type(layer.quant_method) is not UnquantizedLinearMethod:
            raise RuntimeError("GLM4 NN encountered a foreign Linear method: " + name)
        if not layer.weight.is_cuda or layer.weight.dtype != torch.bfloat16:
            raise RuntimeError("GLM4 NN requires device BF16 Linear weights: " + name)
        fn = getattr(layer.quant_method, "_gemm_impl", None)
        if fn is not nn_gemm and getattr(fn, "__module__", "") != "vllm.model_executor.layers.utils":
            raise RuntimeError("GLM4 NN refuses foreign GEMM dispatch: " + name)
        candidates.append((name, layer))
    if not candidates:
        raise RuntimeError("GLM4 NN found no Core Linear modules")
    count = sum(pack_linear(layer) for _, layer in candidates)
    _log.info("GLM4_NN_ACTIVE converted=%d total=%d; Core logical [N,K], physical [K,N], unchanged loaders", count, len(candidates))


def activate(context):
    global _active
    from hcu_adapter.infra.kill_switch import op_disabled
    if op_disabled("glm4_linear_nn"):
        _active = True
        return
    if not str(context.vllm_version).startswith("0.33."):
        raise RuntimeError("GLM4 NN requires Core0.33")
    from hcu_adapter.bridges.vllm_model_load import register_post_model_load
    register_post_model_load(OWNER, after_load)
    _active = True


def check_health():
    if not _active:
        raise RuntimeError("GLM4 NN lifecycle owner is not active")


def extension_spec():
    return ExtensionSpec(name=OWNER,api_version=1,priority=85,
        capabilities=frozenset({"glm4-bf16-linear-nn"}),
        activate=activate,check_health=check_health)
