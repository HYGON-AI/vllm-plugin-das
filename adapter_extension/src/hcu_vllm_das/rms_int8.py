# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Owned decoder attention RMS and native CT input-quantization handoff."""
import logging
import math
from functools import cache

import torch
from hcu_adapter import rms_int8_scope as scope
from .adapter_api import adapter_module

HcuDSV41Int8LinearMethod = adapter_module('dsv41_int8_linear').HcuDSV41Int8LinearMethod
from vllm import envs, ir
from vllm.config import CompilationMode, get_current_vllm_config
from vllm.model_executor.kernels.linear.int8.triton import TritonInt8LinearKernel
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import CompressedTensorsW8A8Int8

from .environment import fp8_fusions_enabled, rms_norm_enabled
from .rms_norm import HcuRMSNorm

_LOG = logging.getLogger(__name__)
_op_disabled = adapter_module('kill_switch').op_disabled


class PairedAttentionRMSNorm(HcuRMSNorm):
    """Keep the registered weight name and all unsupported native behavior."""

    def __init__(self, original, fused):
        super().__init__(original.hidden_size, original.variance_epsilon,
                         var_hidden_size=original.variance_size_override,
                         has_weight=original.has_weight, dtype=original.weight.dtype)
        self.weight = original.weight
        self.pass_weight = original.pass_weight
        self.pass_weight_add = original.pass_weight_add
        self.train(original.training)
        self._fused = fused

    def forward(self, x, residual=None):
        if (residual is None and scope.active() and self.pass_weight
                and self.variance_size_override is None
                and not rms_norm_enabled() and not envs.VLLM_BATCH_INVARIANT
                and ir.ops.rms_norm.get_priority()[:1] == ['vllm_c']
                and scope.supported(x, self.weight, self.variance_epsilon)):
            y, codes, scales = self._fused(x, self.weight, self.variance_epsilon)
            scope.publish(y, codes, scales)
            return y
        return super().forward(x, residual)


@cache
def _load_fused():
    # Load once before graph capture, including caching an unavailable provider.
    try:
        from hcu_adapter.kernels.rms_int8_cpp import module

        fused = getattr(module(), 'apply', None)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError) as error:
        _LOG.warning('HCU RMS INT8 extension unavailable, using native RMS: %s', error)
        return None
    if not callable(fused):
        _LOG.warning('HCU RMS INT8 extension has no apply entrypoint, using native RMS')
        return None
    return fused


def _fuse_mhc_available(device):
    # Newer Adapter wheels expose `vllm_mhc.fuse_mhc_available()`, checking the
    # registered projection, TileLang, and split-K eligibility directly. Fall
    # back to the stage-2 LightOp check on older Adapter wheels.
    try:
        from hcu_adapter.bridges.vllm_mhc import fuse_mhc_available
    except ImportError:
        return _load_mhc_stage2(device) is not None
    try:
        return bool(fuse_mhc_available())
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError) as error:
        _LOG.warning('HCU fuse_mhc unavailable, keeping separate seam norm: %s', error)
        return False


def _load_mhc_stage2(device):
    if _op_disabled('vllm_mhc_stage2'):
        return None
    try:
        from hcu_adapter.kernels.mhc_boundary_triton import stage2_lightop_available
        return stage2_lightop_available(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError) as error:
        _LOG.warning('HCU mHC Stage-2 LightOp unavailable, keeping separate seam norm: %s', error)
        return None


def _eligible_rms_norm(norm, device):
    return (type(norm) is HcuRMSNorm
            and norm.weight.device == device
            and norm.weight.dtype == torch.bfloat16
            and norm.hidden_size == 5120
            and math.isfinite(norm.variance_epsilon) and norm.variance_epsilon >= 0
            and norm.has_weight and norm.pass_weight
            and norm.variance_size_override is None)


def install_owned_decoder(decoder):
    """Install paired RMS/INT8 and (when eligible) fused mHC seam norm + INT8."""
    original = decoder.attn_norm
    projection = decoder.attn.fused_wqa_wkv
    scheme = getattr(projection, 'scheme', None)
    if (torch.version.hip is None or type(original) is not HcuRMSNorm
            or original.weight.device.type != 'cuda'
            or original.hidden_size != 5120
            or not math.isfinite(original.variance_epsilon) or original.variance_epsilon < 0
            or not original.has_weight or not original.pass_weight
            or original.variance_size_override is not None
            or decoder.use_sequence_parallel or decoder.fuse_seam_norm
            or decoder.mono is not None or rms_norm_enabled()
            or envs.VLLM_BATCH_INVARIANT
            or ir.ops.rms_norm.get_priority()[:1] != ['vllm_c']
            or getattr(decoder.attn, '_wqa_wkv_scale', None) is not None
            or type(getattr(projection, 'quant_method', None)) is not HcuDSV41Int8LinearMethod
            or type(scheme) is not CompressedTensorsW8A8Int8
            or scheme.strategy != 'channel' or scheme.is_static_input_scheme
            or not scheme.input_symmetric
            or type(scheme.kernel) is not TritonInt8LinearKernel):
        return False
    # The scoped handoff is Python orchestration. It is captured normally by
    # whole-model CUDA graphs, but is not an Inductor graph rewrite.
    if get_current_vllm_config().compilation_config.mode != CompilationMode.NONE:
        return False
    props = torch.cuda.get_device_properties(original.weight.device)
    if props.gcnArchName.split(':')[0] != 'gfx938':
        return False
    fused = _load_fused()
    if fused is None:
        return False
    decoder.attn_norm = PairedAttentionRMSNorm(original, fused)
    if (fp8_fusions_enabled() and not _op_disabled('vllm_mhc')
            and not _op_disabled('vllm_mhc_seam_norm')
            and _eligible_rms_norm(getattr(decoder, 'ffn_norm', None), original.weight.device)
            and original.weight.dtype == torch.bfloat16
            and _fuse_mhc_available(original.weight.device)):
        decoder.fuse_seam_norm = True
        _LOG.info('HCU W4A8 fused mHC seam RMS/INT8 enabled: %s', decoder.attn.prefix)
    else:
        _LOG.info('HCU W4A8 paired native RMS/dynamic INT8 enabled: %s', decoder.attn.prefix)
    return True
