# SPDX-License-Identifier: Apache-2.0
"""Reuse the installed AMD iHC kernels with HY4-Flash-specific launch shapes."""
import torch

from vllm.models.hy_v4.amd import triton_ihc as core


def tuned_pre(x, weight, scale, base, magnitude, hc_eps, norm_eps):
    # Use the normal Core fallback for empty batches and unsupported shapes.
    if (x.ndim != 3 or x.shape[0] == 0 or x.shape[1:] != (4, 3072)
            or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous()
            or weight.shape != (8, 12288) or scale.shape != (2,) or base.shape != (8,)
            or any(t.dtype != torch.float32 or t.device != x.device
                   or not t.is_contiguous() for t in (weight, scale, base))
            or not hasattr(core, "_ihc_pre_stage1") or not hasattr(core, "_ihc_pre_stage2")):
        return core.triton_ihc_pre(x, weight, scale, base, magnitude, hc_eps, norm_eps)
    props = torch.cuda.get_device_properties(x.device)
    if props.gcnArchName.split(":")[0] != "gfx938" or props.multi_processor_count != 64:
        return core.triton_ihc_pre(x, weight, scale, base, magnitude, hc_eps, norm_eps)
    n = x.shape[0]
    # 3 K tiles for large prefill, 6 tiles for the short decode batches.
    # Keep the arithmetic and both reduction stages in the same Core version.
    block_k = 4096 if n >= 2048 else 2048
    parts = 12288 // block_k
    partial = x.new_empty((n, parts, 9), dtype=torch.float32)
    output = x.new_empty((n, 3072))
    post = x.new_empty((n, 4), dtype=torch.float32)
    core._ihc_pre_stage1[(n, parts)](
        x, weight, partial, K_TOTAL=12288, HC_MULT=4, HC_POW2=4, NUM_SPLITS=parts,
        BLOCK_K=block_k, PARTIAL_STRIDE=9, num_warps=4, enable_fp_fusion=False,
    )
    core._ihc_pre_stage2[(n, 3)](
        x, partial, scale, base, output, post, HIDDEN_SIZE=3072, K_TOTAL=12288,
        HC_MULT=4, HC_POW2=4, NUM_SPLITS=parts, PARTIAL_STRIDE=9, BLOCK_D=1024,
        MAGNITUDE=magnitude, NORM_EPS=norm_eps, HC_EPS=hc_eps,
        num_warps=4, enable_fp_fusion=False,
    )
    return output, post
