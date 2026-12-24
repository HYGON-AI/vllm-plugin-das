# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
import os
import gc
import torch
import math
from contextlib import nullcontext
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple, Type, Union
from vllm.v1.worker.gpu_worker import Worker, init_worker_distributed_environment
from vllm.utils.torch_utils import set_random_seed
from vllm.utils.mem_utils import MemorySnapshot, format_gib
from vllm.config import VllmConfig, CacheConfig
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.utils import compute_iteration_details, report_usage_stats
from vllm.v1.worker.workspace import init_workspace_manager
from vllm.v1.worker.utils import request_memory

logger = init_logger(__name__)
# The plugin namespace inherits the root WARNING level; use vLLM's configured
# INFO logger for the runner identity needed in live startup diagnostics.
runner_logger = init_logger("vllm.hcu.runner")

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner


def _num_workspace_lanes(
    vllm_config: VllmConfig,
    use_v2_model_runner: bool,
) -> int:
    spec_config = vllm_config.speculative_config
    return (
        2
        if use_v2_model_runner
        and spec_config is not None
        and spec_config.use_dspark()
        else 1
    )


def _create_model_runner(
    vllm_config: VllmConfig,
    device: torch.device,
    *,
    use_v2_model_runner: bool,
):
    if not use_v2_model_runner:
        # Kimi reference-trace validation needs the same metadata ordering and
        # breakable graph execution as v0.25.1. The retained HCU MRV1 copy has
        # stale imports on v0.28; use upstream's maintained MRV1 with the HCU
        # worker/model/operator callbacks already installed above.
        model_config = getattr(vllm_config, "model_config", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        if (
            getattr(getattr(model_config, "hf_config", None), "model_type", None)
            == "kimi_k3"
            and getattr(parallel_config, "data_parallel_size", None) == 1
            and getattr(parallel_config, "prefill_context_parallel_size", None) == 1
        ):
            from vllm.v1.worker.gpu_model_runner import GPUModelRunner

            runner = GPUModelRunner(vllm_config, device)
            runner_logger.info("Kimi reference model runner constructed: %s", type(runner).__name__)
            return runner
        raise RuntimeError(
            "vllm-plugin-das for vLLM main supports only Model Runner V2"
        )
    from vllm_hcu.v1.hcu_model_runner_v2 import HcuGPUModelRunnerV2

    runner = HcuGPUModelRunnerV2(vllm_config, device)
    runner_logger.info("HCU model runner constructed: %s", type(runner).__name__)
    return runner


def _init_hcu_workspace_manager(
    vllm_config: VllmConfig,
    device: torch.device,
    *,
    use_v2_model_runner: bool,
) -> None:
    """Match MRV2's independent target/draft workspace ownership."""

    num_ubatches = 2 if vllm_config.parallel_config.enable_dbo else 1
    num_lanes = _num_workspace_lanes(vllm_config, use_v2_model_runner)
    init_workspace_manager(device, num_ubatches, num_lanes)


class HcuGPUWorker(Worker):
    """A worker class that executes (a partition of) the model on a HCU.
    Each worker is associated with a single HCU. In case of
    distributed inference, each worker is assigned a partition of the model.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ) -> None:
        # Worker callbacks must be armed against the deserialised config before
        # the parent constructor imports model runners or custom operators.
        from vllm_hcu.patch.runtime_state import set_process_role
        from vllm_hcu.patch.worker import apply_worker_patches

        set_process_role("Worker")
        apply_worker_patches(vllm_config)
        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )
        # After the parent picked the model runner: with DBO on, vLLM would
        # fall back to Model Runner V1 (DBO + spec decoding unsupported).
        from vllm_hcu.v1.hcu_dbo import enable_in_worker

        enable_in_worker(vllm_config)

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        """Load the model, then require every enabled patch chain to be live."""

        try:
            super().load_model(load_dummy_weights=load_dummy_weights)
            from vllm_hcu.patch.worker import validate_worker_patches
            model_runner = getattr(self, "model_runner", None)
            if not load_dummy_weights and os.getenv("VLLM_HCU_SHAOBO_QWEN35_FP8") == "1":
                from vllm_hcu.model_executor.layers.shaobo_qwen35.binding import bind_runner

                bind_runner(model_runner)
            from vllm_hcu.model_executor.layers.kimi_k3_mixed_precision import record_kimi_kda_offload_ownership
            record_kimi_kda_offload_ownership(getattr(model_runner, "model", None))
            get_draft_model = getattr(model_runner, "get_draft_model", None)
            if callable(get_draft_model):
                record_kimi_kda_offload_ownership(get_draft_model())
            if os.environ.get("VLLM_KIMI_KDA_PREFILL_BACKEND", "legacy").lower() == "boltops":
                from vllm_hcu.model_executor.layers.kimi_k3_kda import validate_loaded_kda_model

                validate_loaded_kda_model(getattr(model_runner, "model", None))
            num_compressor_weights = getattr(
                model_runner, "_vllm_hcu_num_compressor_weights", 0
            )
            if num_compressor_weights:
                runner_logger.info(
                    "DeepSeek V4 compressor NT weights bound: %d layers",
                    num_compressor_weights,
                )

            num_router_gates = getattr(
                model_runner, "_vllm_hcu_num_router_gates", 0
            )
            if num_router_gates:
                runner_logger.info(
                    "GLM5Next FP32 router GEMV bound to %d layers", num_router_gates
                )
            validate_worker_patches(require_applied=True)
        except BaseException:
            self._release_phase_tables()
            raise

    def _refresh_phase_projections(self, model) -> None:
        from vllm_hcu.patch.config import get_hcu_config

        if get_hcu_config(getattr(self, "vllm_config", None)).qwen3_vl_phase_gemm:
            from vllm_hcu.model_executor.layers.qwen3_vl_phase import refresh_projections

            refresh_projections(model)

    def reload_weights(self, *args, **kwargs) -> None:
        super().reload_weights(*args, **kwargs)
        self._refresh_phase_projections(self.model_runner.model)
        from vllm_hcu.patch.worker.core_fix.patch_deepseek_v4_attention import (
            refresh_compressor_nt_weights,
        )
        from vllm_hcu.model_executor.layers.fused_moe.glm53_router_gemv import (
            refresh_glm53_router_gates,
        )

        refresh_glm53_router_gates(self.model_runner.model)
        refresh_compressor_nt_weights(self.model_runner.model)
        from vllm_hcu.model_executor.layers.kimi_k3_mixed_precision import refresh_kimi_kda_fused_qkv
        refresh_kimi_kda_fused_qkv(self.model_runner.model)

    def _start_weight_update(self, is_draft: bool = False) -> None:
        from vllm_hcu.model_executor.layers.quantization.grouped_w4a16_moe_runtime import (
            snapshot_grouped_w4a16_scale_owners,
        )

        if is_draft:
            get_draft_model = getattr(self.model_runner, "get_draft_model", None)
            model = get_draft_model() if callable(get_draft_model) else None
        else:
            model = self.model_runner.model
        previous_owners = snapshot_grouped_w4a16_scale_owners(model)
        super()._start_weight_update(is_draft=is_draft)
        self._grouped_w4a16_scale_owners = previous_owners

    def finish_weight_update(self) -> None:
        from vllm_hcu.model_executor.layers.quantization.grouped_w4a16_moe_runtime import (
            snapshot_grouped_w4a16_scale_owners,
            refresh_grouped_w4a16_scale_caches,
        )

        if self._weight_update_is_draft:
            get_draft_model = getattr(self.model_runner, "get_draft_model", None)
            prior_model = get_draft_model() if callable(get_draft_model) else None
        else:
            prior_model = self.model_runner.model
        previous_grouped_owners = getattr(
            self, "_grouped_w4a16_scale_owners", None,
        )
        if previous_grouped_owners is None:
            previous_grouped_owners = snapshot_grouped_w4a16_scale_owners(prior_model)
        is_draft = self._weight_update_is_draft
        super().finish_weight_update()
        if not is_draft:
            self._refresh_phase_projections(self.model_runner.model)
        if self._weight_update_is_draft:
            get_draft_model = getattr(self.model_runner, "get_draft_model", None)
            model = get_draft_model() if callable(get_draft_model) else None
        else:
            model = self.model_runner.model
        from vllm_hcu.patch.worker.core_fix.patch_deepseek_v4_attention import (
            refresh_compressor_nt_weights,
        )

        refresh_compressor_nt_weights(model)
        from vllm_hcu.patch.worker.core_fix.patch_deepseek_v4_rocm_wo_a_layout import (
            refresh_wo_a_bf16_caches,
        )

        refresh_wo_a_bf16_caches(model)
        from vllm_hcu.model_executor.layers.quantization.compressed_tensors_w4a8_runtime import (
            refresh_hcu_w4a8_scale_caches,
        )

        refresh_hcu_w4a8_scale_caches(model)
        refresh_grouped_w4a16_scale_caches(model, previous_grouped_owners)
        self._grouped_w4a16_scale_owners = None
        from vllm_hcu.model_executor.layers.kimi_k3_mixed_precision import refresh_kimi_kda_fused_qkv
        refresh_kimi_kda_fused_qkv(model)
        if not self._weight_update_is_draft:
            from vllm_hcu.model_executor.layers.fused_moe.glm53_router_gemv import (
                refresh_glm53_router_gates,
            )

            refresh_glm53_router_gates(self.model_runner.model)

    def compile_or_warm_up_model(self):
        try:
            if self.use_v2_model_runner:
                from vllm_hcu.v1.hcu_model_runner_v2 import sampler_warmup_scope

                scope = sampler_warmup_scope()
            else:
                scope = nullcontext()
            with scope:
                return self._compile_or_warm_up_model()
        except BaseException:
            self._release_phase_tables()
            raise

    def _compile_or_warm_up_model(self):
        if (
            self.use_v2_model_runner
            and self.parallel_config.pipeline_parallel_size > 1
            and self.vllm_config.speculative_config is not None
        ):
            from vllm_hcu.v1.worker_framework_runtime import (
                suppress_pp_v2_warmup_sample_broadcast,
            )

            with suppress_pp_v2_warmup_sample_broadcast(self.model_runner):
                return super().compile_or_warm_up_model()
        return super().compile_or_warm_up_model()

    def _release_phase_tables(self) -> None:
        cleanup = getattr(self, "_phase_cleanup", None)
        if cleanup is not None:
            self._phase_cleanup = None
            cleanup()

    def shutdown(self):
        try:
            return super().shutdown()
        finally:
            self._release_phase_tables()

    def init_device(self):
        try:
            return self._init_hcu_device()
        except BaseException:
            # Failed construction may never reach Worker.shutdown().
            self._release_phase_tables()
            raise

    def _init_hcu_device(self):
        if self.device_config.device_type == "cuda":
            # This env var set by Ray causes exceptions with graph building.
            os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)
            parallel_config = self.parallel_config
            if (
                parallel_config.distributed_executor_backend
                not in ("ray", "external_launcher")
                and parallel_config.data_parallel_backend != "ray"
                and parallel_config.nnodes_within_dp == 1
            ):
                # Use local DP rank if available, otherwise use global DP rank.
                dp_local_rank = self.parallel_config.data_parallel_rank_local
                if dp_local_rank is None:
                    dp_local_rank = self.parallel_config.data_parallel_index

                tp_pp_world_size = (
                    self.parallel_config.pipeline_parallel_size
                    * self.parallel_config.tensor_parallel_size
                )

                # DP_LOCAL_RANK * TP_PP_WORLD_SIZE + TP_LOCAL_RANK
                self.local_rank += dp_local_rank * tp_pp_world_size
                assert self.local_rank < torch.accelerator.device_count(), (
                    f"DP adjusted local rank {self.local_rank} is out of bounds. "
                )
                visible_device_count = (
                    torch.accelerator.device_count() if torch.cuda.is_available() else 0
                )
                assert self.parallel_config.local_world_size <= visible_device_count, (
                    f"local_world_size ({self.parallel_config.local_world_size}) must "
                    f"be less than or equal to the number of visible devices "
                    f"({visible_device_count})."
                )

            self.device = torch.device(f"cuda:{self.local_rank}")
            torch.accelerator.set_device_index(self.device)

            current_platform.check_if_supports_dtype(self.model_config.dtype)
            from vllm_hcu.patch.config import get_hcu_config

            if get_hcu_config(self.vllm_config).qwen3_vl_phase_gemm:
                from vllm_hcu.gemm_tuning.launcher import prepare_qwen3_vl

                self._phase_cleanup = prepare_qwen3_vl(
                    self.vllm_config, self.device, owner=self
                )

            # Initialize the distributed environment BEFORE taking
            # memory snapshot
            # This ensures NCCL buffers are allocated before we measure
            # available memory
            from vllm import envs

            if envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP:
                from vllm_hcu.v1.worker_framework_runtime import (
                    install_split_group_backend_compat,
                )

                install_split_group_backend_compat(torch.distributed)
            init_worker_distributed_environment(
                self.vllm_config,
                self.rank,
                self.distributed_init_method,
                self.local_rank,
                current_platform.dist_backend,
            )

            if self.use_v2_model_runner:
                logger.info_once("Using V2 Model Runner", scope="local")

            # Set random seed.
            set_random_seed(self.model_config.seed)

            # Now take memory snapshot after NCCL is initialized
            gc.collect()
            torch.accelerator.empty_cache()

            # take current memory snapshot
            self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)
            self.requested_memory = request_memory(init_snapshot, self.cache_config)
            logger.debug("worker init memory snapshot: %r", self.init_snapshot)
            logger.debug(
                "worker requested memory: %sGiB", format_gib(self.requested_memory)
            )
        else:
            raise RuntimeError(f"Not support device type: {self.device_config.device}")

        _init_hcu_workspace_manager(
            self.vllm_config,
            self.device,
            use_v2_model_runner=self.use_v2_model_runner,
        )

        # Construct the model runner
        self.model_runner: GPUModelRunner = _create_model_runner(  # type: ignore
            self.vllm_config,
            self.device,
            use_v2_model_runner=self.use_v2_model_runner,
        )

        if self.rank == 0:
            # If usage stat is enabled, collect relevant info.
            report_usage_stats(self.vllm_config)
