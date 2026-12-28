# SPDX-License-Identifier: Apache-2.0
"""Native BF16 paged QSA reader for verified HCU prefill shapes."""

from functools import lru_cache, wraps
from importlib import import_module
from types import ModuleType

import torch

# The Core model initializes its QSA modules in this order.
from vllm.models.qwen4_exp.amd import model as _core_model  # noqa: F401
from vllm.models.qwen4_exp.amd.ops import qsa as ops

from hcu_adapter.bridges.vllm_capabilities import SUPPORTED_HCU_ARCHES
from hcu_vllm_das.environment import optional_custom_ops_allowed

_MIN_ROWS = 512


@lru_cache(maxsize=1)
def _load_native_reader():
    try:
        flash_attn = import_module("flash_attn")
        interface = import_module("flash_attn.flash_attn_interface")
    except ImportError:
        return None
    # Adapter stubs can manufacture callable attributes. Check exported symbols.
    reader = vars(flash_attn).get("sparse_gqa_paged_attn_func")
    native = vars(interface).get("flash_attn_cuda")
    if (
        callable(reader)
        and isinstance(native, ModuleType)
        and callable(vars(native).get("sparse_gqa_paged_attention"))
    ):
        return reader
    return None


@lru_cache(maxsize=None)
def _supports_reader(device):
    if device.type != "cuda":
        return False
    properties = torch.cuda.get_device_properties(device)
    return getattr(properties, "gcnArchName", "").split(":")[0] in SUPPORTED_HCU_ARCHES


def install():
    core_reader = ops.qsa_sparse_paged_attention
    if getattr(core_reader, "_hcu_bf16_qsa", False) is True:
        return

    @wraps(core_reader)
    def read(
        q, k_cache, v_cache, logical_indices, block_table, token_to_req, out=None,
    ):
        reader = core_reader
        if (
            q.ndim == 3
            and q.shape[0] >= _MIN_ROWS
            and q.shape[1:] in ((8, 256), (12, 256))
            and q.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
            and k_cache.ndim == 4
            and k_cache.shape[-2:] == (1, 256)
            and k_cache.shape == v_cache.shape
            and logical_indices.shape == (q.shape[0], 2051)
            and q.stride(-1) == k_cache.stride(-1) == v_cache.stride(-1) == 1
            and logical_indices.stride(-1) == block_table.stride(-1) == 1
            and token_to_req.stride(0) == 1
            and (out is None or (out.shape == q.shape and out.stride(-1) == 1))
            and optional_custom_ops_allowed()
            and _supports_reader(q.device)
        ):
            reader = _load_native_reader() or core_reader
        return reader(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out)

    read._hcu_bf16_qsa = True
    ops.qsa_sparse_paged_attention = read
