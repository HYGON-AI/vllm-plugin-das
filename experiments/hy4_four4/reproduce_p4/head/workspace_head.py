# SPDX-License-Identifier: Apache-2.0
"""Optional PCP4 producer FP32 output-head projection on the current lane."""
import hashlib
import os
from pathlib import Path

import torch

_SEEN = set()


def _buffer(manager, x, w):
    """Never grow the pool, change lanes or hand the view to a caller of the op."""
    if not manager.is_locked():
        return None
    pool = manager._current_workspaces[manager._get_workspace_id()]
    if (pool is None or pool.device != x.device or not pool.is_contiguous() or pool.data_ptr() % 16
            or pool.numel()*pool.element_size() < x.numel()*4
            or any(pool.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
                   for t in (x,w))):
        return None
    (buf,) = manager.get_simultaneous(((x.shape[0],12288), torch.float32))
    if (not buf.is_contiguous() or buf.device != x.device or buf.dtype != torch.float32
            or buf.shape != (x.shape[0],12288) or buf.data_ptr() % 16):
        return None
    return buf


def _run(x, w, manager, linear):
    buf = _buffer(manager, x, w) if manager is not None else None
    if buf is None:
        return linear(x.flatten(1).float(), w), False
    # Only the independent four-column projection escapes this operator.
    buf.copy_(x.flatten(1))
    return linear(buf, w), True


def project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    from vllm.v1.worker.workspace import current_workspace_manager
    from .query_workspace import _runtime_allowed
    admitted = (x.ndim == 3 and x.shape[1:] == (4,3072) and 1024 <= x.shape[0] <= 10240
                and weight.shape == (4,12288) and weight.dtype == torch.float32
                and x.is_cuda and x.device == weight.device and x.dtype == torch.bfloat16
                and x.is_contiguous() and weight.is_contiguous() and _runtime_allowed())
    manager = current_workspace_manager() if admitted else None
    out, active = _run(x, weight, manager, torch.ops.vllm.rocm_unquantized_gemm.default)
    if admitted and active not in _SEEN:
        _SEEN.add(active)
        print(f'HY4 iHC head workspace pid={os.getpid()} active={active} rows={x.shape[0]}',flush=True)
    return out


def _fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return weight.new_empty((x.shape[0],4))


def configure(owner, cfg):
    from .indexpool_dynamic_gate import ep4_producer
    from vllm.models.hy_v4.nvidia import hc
    from vllm.utils.torch_utils import direct_register_custom_op
    if os.getenv('HY4_P_HEAD_WORKSPACE','0') != '1':
        return False
    if hashlib.sha256(Path(hc.__file__).read_bytes()).hexdigest() != '742fb87af9d74a53de1b94238c58f7d96e8e11830691d8d9a5fbcad42033d1ca':
        raise ValueError('Unreviewed Core iHC head')
    head = owner.hc_head
    if (not ep4_producer(cfg) or torch.version.hip is None or cfg.speculative_config is not None
            or cfg.lora_config is not None or not isinstance(head,hc.HYV4HCHeadLayer)
            or head.hpc_op is not None or head.hidden_size != 3072 or head.hc_mult != 4
            or head.hc_head_fn.bias is not None or head.hc_head_fn.weight.shape != (4,12288)
            or head.hc_head_fn.weight.dtype != torch.float32
            or any(getattr(cfg.parallel_config,k,False) for k in ('use_ubatching','enable_dbo'))
            or os.getenv('HCU_HY4_FLASH_EXPERIMENTAL_QUERY_WORKSPACE') != '1'):
        raise ValueError('Unsupported iHC output head profile')
    if not hasattr(torch.ops.vllm,'hy4_p_head_linear'):
        direct_register_custom_op(op_name='hy4_p_head_linear',op_func=project,
                                  mutates_args=[],fake_impl=_fake)
    return True


def forward(head, x):
    # Keep the two reductions in the compiled region. Only the projection
    # needs a contiguous FP32 matrix, so its cast lives inside the custom op.
    mix = torch.ops.vllm.hy4_p_head_linear(x,head.hc_head_fn.weight)
    rsqrt = torch.rsqrt(x.flatten(1).float().square().mean(-1,keepdim=True)
                         + head.config.rms_norm_eps)
    pre = torch.sigmoid(mix*rsqrt*head.hc_head_scale.float()+head.hc_head_base.float()) + head.hc_eps
    return torch.sum(pre.unsqueeze(-1)*x.float(),dim=1).to(x.dtype)
