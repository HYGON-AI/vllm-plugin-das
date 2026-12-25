# SPDX-License-Identifier: Apache-2.0
from hcu_adapter.infra.native_namespace import bind_native
from vllm.logger import init_logger
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as native
from vllm.distributed.parallel_state import get_pcp_group
from .hy4_pcp_mooncake import _init_native

logger = init_logger(__name__)


class GlmPCPWorker(native.MooncakeConnectorWorker):
    def __init__(self, vllm_config, engine_id, kv_cache_config):
        from .glm_pd_profile import pd_role
        if pd_role(vllm_config) != "kv_producer":
            raise ValueError("Expected GLM5Next Channel FP8 PCP8 producer")
        pc=vllm_config.parallel_config
        if not (pc.prefill_context_parallel_size==8 and pc.tensor_parallel_size==1
                and pc.decode_context_parallel_size==1 and pc.pipeline_parallel_size==1
                and vllm_config.model_config.hf_text_config.model_type=="glm5_next_text"
                and vllm_config.kv_transfer_config.kv_role=="kv_producer"):
            raise ValueError("Expected GLM replicated PCP8 producer")
        self.owner=get_pcp_group().rank_in_group==0
        _init_native(self,vllm_config,engine_id,kv_cache_config)
        logger.debug("GLM PCP sender owner=%s", self.owner)

    async def register_worker_with_bootstrap(self):
        if self.owner:
            return await super().register_worker_with_bootstrap()

    async def record_send_reqs(self,metadata):
        if self.owner:
            return await super().record_send_reqs(metadata)
        for req,(transfer,blocks) in metadata.reqs_to_send.items():
            if blocks and transfer not in metadata.reqs_not_processed:
                self.finished_sending_reqs.add(req)

class MooncakeConnector(native.MooncakeConnector):
    __init__=bind_native(native.MooncakeConnector.__init__,{'MooncakeConnectorWorker':GlmPCPWorker})
