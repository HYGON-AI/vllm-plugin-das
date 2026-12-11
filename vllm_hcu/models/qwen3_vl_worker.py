# SPDX-License-Identifier: Apache-2.0
"""Worker entry point for the legacy Qwen3-VL FP8 linear kernel."""

import os

from vllm_hcu.v1.worker import HcuGPUWorker


class Qwen3VLWorker(HcuGPUWorker):
    def __init__(self, vllm_config, *args, **kwargs):
        model_type = getattr(vllm_config.model_config.hf_config, "model_type", None)
        if model_type == "qwen3_vl" and os.getenv("HCU_VLLM_QWEN3_VL_WIDE_FP8_TILES") == "1":
            from vllm_hcu.models.qwen3_vl_fp8_linear import register_qwen3_vl_fp8_kernel

            register_qwen3_vl_fp8_kernel()
        super().__init__(vllm_config, *args, **kwargs)

    def _start_weight_update(self, is_draft=False):
        if getattr(self.model_runner, "_qwen3_vl_ngram_v2", False):
            raise RuntimeError("Restart the Qwen3-VL n-gram worker to change weights")
        return super()._start_weight_update(is_draft=is_draft)

    def sleep(self, level: int = 1) -> None:
        if level == 2 and getattr(self.model_runner, "_qwen3_vl_ngram_v2", False):
            raise RuntimeError("Use a fresh Qwen3-VL n-gram worker after unloading weights")
        return super().sleep(level=level)
