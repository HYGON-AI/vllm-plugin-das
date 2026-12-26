# SPDX-License-Identifier: Apache-2.0
"""Decode-only CUDA Graph for gfx938 TP8 with optional eager DFly5."""
from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

import torch
from hcu_vllm_das.models.hy_v4_flash.aiter_w4a8_moe import HYV4FlashAiterW4A8Method
from hcu_vllm_das.models.hy_v4_flash.quantization import validate_flash_quant_parallelism


def validate_graph_execution(config):
    validate_flash_quant_parallelism(config)
    spec = config.speculative_config
    if spec is not None and (
        spec.method != "dfly" or spec.enforce_eager is not True
        or spec.num_speculative_tokens != 5
    ):
        raise ValueError("TP8 Graph only supports an eager DFly5 draft")
    if (
        config.parallel_config.tensor_parallel_size != 8
        or not uses_gpu_model_runner(config)
        or config.model_config.enforce_eager
        or config.compilation_config.cudagraph_mode.name != "FULL_DECODE_ONLY"
        or config.compilation_config.mode.name != "NONE"
        or config.kernel_config.moe_backend != "aiter"
        or config.kv_transfer_config is not None
        or config.model_config.quantization != "hcu_hy4_tp8_w4a8"
    ):
        raise ValueError("Expected ordinary TP8 with V2, AITER and FULL_DECODE_ONLY")
    return True


class TP8GraphAiterMethod(HYV4FlashAiterW4A8Method):
    def _admit_graph(self, config):
        if self._raw_offload:
            raise ValueError("TP8 Graph requires resident expert weights")
        return validate_graph_execution(config)

    def _check_graph_worker(self, device):
        properties = torch.cuda.get_device_properties(device)
        arch = properties.gcnArchName.split(":")[0]
        if (self.moe.tp_size, arch, properties.multi_processor_count) != (8, "gfx938", 64):
            raise ValueError("Graph capture requires gfx938/64CU TP8")
