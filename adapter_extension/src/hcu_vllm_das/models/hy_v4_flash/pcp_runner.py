# SPDX-License-Identifier: Apache-2.0
"""HY4 Flash PCP integration using the Adapter V2 model-runner factory.

Only the producer gets private child factories for attention and graph setup.
The original runner, module globals, worker classes and model files stay intact.
"""

from copy import copy
from dataclasses import dataclass, replace
from functools import partial

from vllm.v1.worker.gpu import model_runner as native
from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.utils import AttentionGroup

from ...hy4_constructor import bind_constructor
from .pcp_global_write import FlashPCPManager
from .pcp_runtime import global_request_capacity


@dataclass(eq=False)
class FlashPCPAttentionGroup(AttentionGroup):
    pcp_write_group: AttentionGroup | None = None

    def create_metadata_builders(
        self, vllm_config, device, kernel_block_size=None, num_metadata_builders=1
    ):
        # DualChunkSwap can emit two local query segments per global request.
        # Leave the scheduler, other runners and global write builder unchanged.
        config = copy(vllm_config)
        config.scheduler_config = copy(vllm_config.scheduler_config)
        capacity = config.scheduler_config.max_num_seqs
        config.scheduler_config.max_num_seqs = 2 * capacity
        token = global_request_capacity.set(capacity)
        try:
            super().create_metadata_builders(
                config, device, kernel_block_size, num_metadata_builders
            )
        finally:
            global_request_capacity.reset(token)
        builders = [
            b.pcp_write_metadata_builder for b in self.metadata_builders
            if getattr(b, "pcp_write_metadata_builder", None) is not None
        ]
        self.pcp_write_group = None
        if builders:
            if len(builders) != len(self.metadata_builders):
                raise RuntimeError("Inconsistent PCP write metadata builders")
            table = self.kernel_block_table
            self.pcp_write_group = replace(
                self,
                metadata_builders=builders,
                kernel_block_table=(
                    None if table is None else table.new_zeros(
                        (len(builders), capacity, table.shape[-1])
                    )
                ),
                pcp_write_group=None,
            )


class FlashPCPGraphManager(ModelCudaGraphManager):
    """Use the largest local request count for DP1 producer graph selection."""

    def __init__(self, manager, *args, **kwargs):
        self._producer = manager
        super().__init__(*args, **kwargs)

    def dispatch(self, num_reqs, num_tokens, *args, **kwargs):
        shape = self._producer.dispatch_shape
        if shape is not None:
            self._producer.dispatch_shape = None
            num_reqs, expected = shape
            if num_tokens != expected:
                raise RuntimeError("Stale PCP request layout at graph dispatch")
        return super().dispatch(num_reqs, num_tokens, *args, **kwargs)


# Same private factory binding used by the standard HY4 producer. These are
# functions with private namespaces, not assignments to imported Core objects.
_init_attn = bind_constructor(
    native.init_attn_backend, {"AttentionGroup": FlashPCPAttentionGroup}
)


class FlashPCPModelRunner(GPUModelRunner):
    @property
    def pcp_manager_cls(self):
        return FlashPCPManager

    def initialize_kv_cache(self, *args, **kwargs):
        from .model_state import HYV4FlashModelState

        manager = self.pcp_manager
        if not isinstance(manager, FlashPCPManager) or not isinstance(
            self.model_state, HYV4FlashModelState
        ):
            raise RuntimeError("HY4 PCP producer requires its own manager and model state")
        initialize = bind_constructor(
            GPUModelRunner.initialize_kv_cache,
            {
                "init_attn_backend": _init_attn,
                "ModelCudaGraphManager": partial(FlashPCPGraphManager, manager),
            },
        )
        result = initialize(self, *args, **kwargs)
        manager.init_cache_write(self.attn_groups)
        self.model_state.configure_pcp(manager)
        if manager._write_buffers is None:
            raise RuntimeError("Flash PCP producer has no IndexPool write group")
        return result

    def gather_batch_req_state(self, scheduler_output, dummy_run):
        # Eager/profile runs can skip graph dispatch entirely.
        self.pcp_manager.dispatch_shape = None
        return super().gather_batch_req_state(scheduler_output, dummy_run)

    def prepare_inputs(
        self, scheduler_output, batch_req_state, batch_desc, num_active_loras
    ):
        # The scheduler's batch remains global. Only partition_batch consumes
        # the local graph's padded row count. It must not leak into the next step.
        manager = self.pcp_manager
        manager.local_descriptor = batch_desc
        try:
            return super().prepare_inputs(
                scheduler_output,
                batch_req_state,
                replace(batch_desc, num_reqs=None),
                num_active_loras,
            )
        finally:
            manager.local_descriptor = None
