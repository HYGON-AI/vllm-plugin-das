"""Run the unchanged native W8A8 GEMM with exact zero-padded K=4352."""

from threading import RLock
import weakref

import torch
import torch.nn.functional as F


def _version(weight):
    try:
        return weight._version
    except RuntimeError:
        return None


class _TrackedDefaultWeightLoader:
    """Parameter-local Core default loader, without an owner reference cycle."""

    def __init__(self, owner, original, attribute_was_missing):
        self.owner = weakref.ref(owner)
        self.original = original
        self.attribute_was_missing = attribute_was_missing

    def matches(self, weight):
        owner = self.owner()
        return (owner is not None and getattr(owner, "weight", None) is weight
                and getattr(weight, "weight_loader", None) is self
                and getattr(weight, "_vllm_hcu_vision_pad_loader_owner", lambda: None)() is owner
                and getattr(weight, "_vllm_hcu_vision_pad_loader_func", None) is self.original)

    def __call__(self, param, loaded_weight):
        with _weight_lock(param):
            self.original(param, loaded_weight)
            # A temporary proxy may delegate to us. Graphs still hold the
            # existing pad even while new consumers cannot qualify for it.
            _refresh_cached_weight_locked(param)


def _bind_tracked_default_loader(weight, owner, original):
    # The caller has qualified the exact process and the Core missing/default
    # semantics. Never replace None, foreign functions, or arbitrary wrappers.
    missing = not hasattr(weight, "weight_loader")
    if not missing and weight.weight_loader is not original:
        return
    weight.weight_loader = _TrackedDefaultWeightLoader(owner, original, missing)
    weight._vllm_hcu_vision_pad_loader_owner = weakref.ref(owner)
    weight._vllm_hcu_vision_pad_loader_func = original
    weight._vllm_hcu_vision_pad_loader_tracked = True
    _refresh_cached_weight(weight)


def loader_tracked(weight):
    if not getattr(weight, "_vllm_hcu_vision_pad_loader_tracked", False):
        return False
    loader = getattr(weight, "weight_loader", None)
    if type(loader) is _TrackedDefaultWeightLoader:
        return loader.matches(weight)
    owner = getattr(weight, "_vllm_hcu_vision_pad_loader_owner", lambda: None)()
    return (owner is not None and getattr(loader, "__self__", None) is owner
            and getattr(loader, "__func__", None) is getattr(weight, "_vllm_hcu_vision_pad_loader_func", None))


def _weight_lock(weight):
    return vars(weight).setdefault("_vllm_hcu_vision_pad_lock", RLock())


def _refresh_cached_weight(weight):
    with _weight_lock(weight):
        _refresh_cached_weight_locked(weight)


def _refresh_cached_weight_locked(weight):
    cache = getattr(weight, "_vllm_hcu_vision_padded_cache", None)
    if cache is None:
        return
    padded = cache["padded"]
    if padded.device != weight.device or padded.dtype != weight.dtype or padded.shape != (*weight.shape[:-1], weight.shape[-1] + 48):
        del weight._vllm_hcu_vision_padded_cache
        return
    # A cache first materialized by execute_model is an inference tensor even
    # when its canonical Parameter is ordinary. Reload callers need not already
    # be in inference mode. Keep the captured allocation and its zero tail.
    with torch.inference_mode():
        padded[..., :weight.shape[-1]].copy_(weight)
        padded[..., weight.shape[-1]:].zero_()
    cache.update(pointer=weight.data_ptr(), version=_version(weight))


def refresh_vision_padded_weight_caches(model):
    """Refresh existing pads after either model weight-reload format.

    Kernel-format reload writes canonical Parameters directly and bypasses
    their loaders. Only already allocated parameter-local caches are touched;
    feature flags cannot disable upkeep of a captured consumer's allocation.
    """
    if model is None:
        return
    for weight in model.parameters():
        if getattr(weight, "_vllm_hcu_vision_padded_cache", None) is not None:
            _refresh_cached_weight(weight)


def _padded_weight(weight, pointer, version):
    with _weight_lock(weight):
        return _padded_weight_locked(weight, pointer, version)


def _padded_weight_locked(weight, pointer, version):
    # Only the real RowParallel loader lifecycle qualifies persistent copies.
    # Untracked functional callers get a fresh exact pad, never a stale cache.
    if not loader_tracked(weight):
        return F.pad(weight, (0, 48)).contiguous()
    cache = getattr(weight, "_vllm_hcu_vision_padded_cache", None)
    if cache is not None and (cache["pointer"] != pointer or cache["version"] != version
                              or cache["padded"].device != weight.device or cache["padded"].dtype != weight.dtype):
        _refresh_cached_weight(weight)
        cache = getattr(weight, "_vllm_hcu_vision_padded_cache", None)
    if cache is None:
        cache = dict(padded=F.pad(weight, (0, 48)).contiguous(), pointer=pointer, version=version)
        weight._vllm_hcu_vision_padded_cache = cache
        weight._vllm_hcu_vision_pad_refresh = _refresh_cached_weight
    return cache["padded"]


@torch.library.custom_op("vllm_hcu::vision_padded_linear", mutates_args=())
def vision_padded_linear(
    q: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if not (
        q.ndim in (2, 3)
        and q.shape[-1] == 4352
        and q.dtype == torch.int8
        and q.is_cuda
        and q.is_contiguous()
        and weight.shape == (1152, 4304)
        and weight.dtype == torch.int8
        and weight.device == q.device
        and weight.is_contiguous()
        and scale.shape == (*q.shape[:-1], 1)
        and scale.dtype == torch.float32
        and scale.device == q.device
        and scale.is_contiguous()
        and weight_scale.dtype == torch.float32
        and weight_scale.numel() == 1152
        and weight_scale.device == q.device
        and weight_scale.is_contiguous()
    ):
        raise ValueError("unsupported qualified vision padded W8A8 operands")
    if bias is not None and not (
        bias.shape == (1152,)
        and bias.dtype == torch.bfloat16
        and bias.device == q.device
        and bias.is_contiguous()
    ):
        raise ValueError("unsupported qualified vision FC2 bias")
    from lightop.gemm_ops import hipblaslt_w8a8_gemm

    rows = q.numel() // 4352
    padded = _padded_weight(weight, weight.data_ptr(), _version(weight))
    status, output = hipblaslt_w8a8_gemm(
        q.reshape(rows, 4352),
        padded,
        scale.reshape(rows, 1),
        weight_scale.reshape(1152),
        rows,
        1152,
        4352,
        "NT",
        torch.bfloat16,
    )
    if status is not True or output.shape != (rows, 1152):
        raise RuntimeError("native padded vision W8A8 GEMM failed")
    if bias is not None:
        output = output + bias
    return output.reshape(*q.shape[:-1], 1152)


@vision_padded_linear.register_fake
def _fake(q, scale, weight, weight_scale, bias=None):
    return torch.empty((*q.shape[:-1], 1152), device=q.device, dtype=torch.bfloat16)
