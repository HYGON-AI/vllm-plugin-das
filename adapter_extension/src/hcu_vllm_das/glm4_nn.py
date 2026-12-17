# SPDX-License-Identifier: Apache-2.0
"""GLM4 BF16 NN layout, preserving Core parameter shapes and TP loaders."""
import logging
import weakref
from hcu_adapter.extensions import ExtensionSpec

OWNER = "glm4-bf16-linear-nn"
FACTOR = "VLLM_HCU_GLM4_NN_POLICY"
_active = False
_compile_publication = None
_layout_publications = {}
LAYOUT_CONFIG = "hcu_glm4_nn_layout"
_log = logging.getLogger(__name__)


def enabled():
    from .adapter_api import adapter_module
    from .environment import optional_custom_ops_allowed
    return optional_custom_ops_allowed() and not adapter_module("kill_switch").op_disabled("glm4_linear_nn")


def identity():
    from hashlib import sha256
    from pathlib import Path
    source = b"".join(Path(__file__).with_name(name).read_bytes() for name in (
        "glm4_nn.py", "nn_export.py",
    ))
    return "glm4-nn-v1:" + str(enabled()) + ":" + sha256(source).hexdigest()


def _register_compile_factor():
    global _compile_publication
    from vllm import envs
    if _compile_publication is not None:
        check_health()
        return
    if FACTOR in envs.environment_variables:
        raise RuntimeError("GLM4 NN found a foreign compile factor")
    policy = identity()
    envs.environment_variables[FACTOR] = identity
    _compile_publication = envs.environment_variables, policy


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
    if getattr(weight, "_vllm_is_uva_offloaded", False):
        return False
    if weight.ndim != 2 or weight.dtype != torch.bfloat16:
        raise RuntimeError("GLM4 NN requires a BF16 matrix")
    method = layer.quant_method
    if getattr(method, "_gemm_impl", None) is nn_gemm:
        if weight.stride() != (1, weight.shape[0]):
            raise RuntimeError("GLM4 NN weight was replaced")
        return False
    with torch.no_grad():
        packed = torch.empty_strided(
            weight.shape, (1, weight.shape[0]), dtype=weight.dtype, device=weight.device,
        )
        packed.copy_(weight)
        weight.data = packed
    weight._hcu_glm4_nn_layout = True
    # Instance-owned dispatch: do not replace Core classes or global GEMM.
    method._gemm_impl = nn_gemm
    return True


class _LogicalCheckpoint:
    def __init__(self, model):
        self.model = model

    def named_parameters(self, *args, **kwargs):
        return self.model.named_parameters(*args, **kwargs)

    def source_groups(self):
        state = self.model.state_dict()
        groups = {}
        for name, tensor in state.items():
            if not tensor.numel():
                continue
            storage = (tensor.device, tensor.untyped_storage().data_ptr())
            group = groups.setdefault(storage, {})
            previous = next(iter(group.values()), tensor)
            if not tensor.is_contiguous() or not previous.is_contiguous():
                if (tensor.dtype != previous.dtype
                        or tensor.storage_offset() != previous.storage_offset()
                        or tensor.shape != previous.shape
                        or tensor.stride() != previous.stride()):
                    raise RuntimeError(
                        "GLM4 NN cannot export distinct views of shared storage: " + name
                    )
            group[name] = tensor
        return state, groups

    def state_dict(self):
        import torch
        state, groups = self.source_groups()
        for group in groups.values():
            tensor = next(iter(group.values()))
            if not tensor.is_contiguous():
                copy = tensor.to(
                    device="cpu", copy=True, memory_format=torch.contiguous_format,
                )
                for name in group:
                    state[name] = copy
        return state


def _save_sharded_state(worker, path, pattern=None, max_size=None):
    import os
    import torch
    from safetensors.torch import save_file
    from vllm.model_executor.model_loader import ShardedStateLoader

    _, groups = _LogicalCheckpoint(worker.model_runner.model).source_groups()
    state = {}
    for group in groups.values():
        if all(tensor.is_contiguous() for tensor in group.values()):
            state.update(ShardedStateLoader._filter_subtensors(group))
        else:
            name = min(group)
            state[name] = group[name]
    part, part_index, total_size = {}, 0, 0
    for name, tensor in state.items():
        size = tensor.nelement() * tensor.element_size()
        if max_size is not None and total_size + size > max_size:
            filename = ShardedStateLoader._render_default_pattern(pattern, part=part_index)
            save_file(part, os.path.join(path, filename))
            part, total_size = {}, 0
            part_index += 1
        part[name] = tensor if tensor.is_contiguous() else tensor.to(
            device="cpu", copy=True, memory_format=torch.contiguous_format,
        )
        total_size += size
    if part:
        filename = ShardedStateLoader._render_default_pattern(pattern, part=part_index)
        save_file(part, os.path.join(path, filename))


def _install_sharded_state_export(worker):
    from types import MethodType
    from vllm.v1.worker.gpu_worker import Worker
    current = getattr(worker.save_sharded_state, "__func__", None)
    if current is not _save_sharded_state and current is not Worker.save_sharded_state:
        raise RuntimeError("GLM4 NN refuses a foreign sharded-state exporter")
    from .nn_export import install
    install()
    if current is _save_sharded_state:
        return
    worker.save_sharded_state = MethodType(_save_sharded_state, worker)


def applies_to(context):
    cfg = context.vllm_config
    mc = cfg.model_config
    if (getattr(mc.hf_config, "model_type", None) != "glm4"
            or getattr(mc, "runner_type", None) != "generate"
            or mc.quantization is not None or getattr(mc, "enable_sleep_mode", False)):
        return False
    offload = getattr(cfg, "offload_config", None)
    if (getattr(getattr(offload, "uva", None), "cpu_offload_gb", 0)
            or getattr(getattr(offload, "prefetch", None), "offload_group_size", 0)):
        return False
    load = getattr(cfg, "load_config", None)
    if (getattr(load, "load_format", None) == "ipc_cache"
            and (getattr(load, "model_loader_extra_config", None) or {}).get(
                "mode", "zero_copy") != "copy"):
        return False
    import torch
    if mc.dtype != torch.bfloat16:
        return False
    from hcu_adapter.bridges.vllm import detect_hcu
    detected = detect_hcu()
    if not detected.detected or detected.architecture != "gfx936":
        return False
    from vllm import envs
    return cfg.parallel_config.pipeline_parallel_size == 1 and not envs.VLLM_BATCH_INVARIANT


def _publish_layout(config, names):
    metadata = getattr(config, "additional_config", None)
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise RuntimeError("GLM4 NN requires dict additional_config for its compile policy")
    policy = dict(layout="nn-v1", worker=getattr(config.parallel_config, "worker_cls", None),
                  layers=sorted(names))
    key = id(config)
    previous = _layout_publications.get(key)
    if previous is not None:
        if (previous[0]() is not config or metadata.get(LAYOUT_CONFIG) != previous[1]
                or policy != previous[1]):
            raise RuntimeError("GLM4 NN layout compile policy changed owner; restart")
        return
    if LAYOUT_CONFIG in metadata:
        raise RuntimeError("GLM4 NN layout compile policy changed owner; restart")

    def discard(reference):
        record = _layout_publications.get(key)
        if record is not None and record[0] is reference:
            del _layout_publications[key]

    reference = weakref.ref(config, discard)
    config.additional_config = dict(metadata, **{LAYOUT_CONFIG: policy})
    _layout_publications[key] = reference, dict(policy, layers=list(policy["layers"]))


def after_load(context):
    if not applies_to(context):
        return
    cfg = context.vllm_config
    import torch
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    runner = context.worker.model_runner
    model = runner.model
    candidates = []
    offloaded = False
    for name, layer in model.named_modules():
        if not isinstance(layer, LinearBase):
            continue
        if getattr(layer.weight, "_vllm_is_uva_offloaded", False):
            offloaded = True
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
        if offloaded:
            return
        raise RuntimeError("GLM4 NN found no Core Linear modules")
    metadata = getattr(cfg, "additional_config", None)
    if metadata is not None and not isinstance(metadata, dict):
        raise RuntimeError("GLM4 NN requires dict additional_config for its compile policy")
    _install_sharded_state_export(context.worker)
    count = sum(pack_linear(layer) for _, layer in candidates)
    _publish_layout(cfg, [name for name, _ in candidates])
    _log.info("GLM4_NN_ACTIVE converted=%d total=%d; Core logical [N,K], physical [K,N], unchanged loaders", count, len(candidates))


def activate(context):
    global _active
    if _active:
        check_health()
        return
    _register_compile_factor()
    if not enabled():
        _active = True
        return
    if not str(context.vllm_version).startswith("0.33."):
        raise RuntimeError("GLM4 NN requires Core0.33")
    from hcu_adapter.bridges.vllm_model_load import register_post_model_load
    register_post_model_load(OWNER, after_load, applies_to=applies_to)
    _active = True


def check_health():
    if not _active:
        raise RuntimeError("GLM4 NN lifecycle owner is not active")
    from vllm import envs
    if _compile_publication is None:
        raise RuntimeError("GLM4 NN compile policy is not active")
    registry, policy = _compile_publication
    if (registry is not envs.environment_variables
            or registry.get(FACTOR) is not identity
            or identity() != policy):
        raise RuntimeError("GLM4 NN compile policy changed owner; restart")
    for reference, layout in tuple(_layout_publications.values()):
        config = reference()
        if config is None:
            continue
        metadata = getattr(config, "additional_config", None)
        if (not isinstance(metadata, dict) or metadata.get(LAYOUT_CONFIG) != layout
                or getattr(config.parallel_config, "worker_cls", None) != layout['worker']):
            raise RuntimeError("GLM4 NN effective layout policy changed; restart")
    from .nn_export import check_health as check_checkpoint_health
    check_checkpoint_health()


def extension_spec():
    # Even when disabled, publish and monitor the OFF compile policy.
    return ExtensionSpec(
        name=OWNER, api_version=1, priority=85,
        capabilities=frozenset({OWNER}) if enabled() else frozenset(),
        activate=activate, check_health=check_health,
    )
